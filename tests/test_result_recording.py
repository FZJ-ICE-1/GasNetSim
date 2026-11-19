"""Array results, hydrogen fraction, chunked writing and configuration checks."""
import glob
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import GasNetSim as gns
from GasNetSim.simulation.results import (
    GERG_COMPONENTS,
    HYDROGEN_INDEX,
    ResultSizeWarning,
    check_result_configuration,
    estimate_result_size,
)
from GasNetSim.simulation.timeseries import run_time_series

IRISH13 = Path(__file__).resolve().parents[1] / "examples" / "Irish13"
KEYS = ["nodal_pressure", "pipeline_flowrate", "nodal_gas_composition", "nodal_hydrogen_fraction"]


@pytest.fixture(scope="module")
def network():
    return gns.create_network_from_folder(IRISH13)


def profiles(network, n=6):
    base = pd.Series({
        i: nd.volumetric_flow for i, nd in network.nodes.items()
        if i not in network.reference_nodes and nd.volumetric_flow is not None
    })
    return pd.DataFrame([base * (1 + 0.02 * k) for k in range(n)], index=range(n))


def run(network, tmp_path, **kw):
    kw.setdefault("save_to_file", False)
    return run_time_series(
        network, profiles(network), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="no_mixing", results_to_save=KEYS, log_errors=False,
        output_filename=str(tmp_path / "res"), **kw,
    )


def test_results_are_arrays_with_compact_compositions(network, tmp_path):
    r = run(network, tmp_path)
    n_nodes, n_pipes = len(network.nodes), len(network.pipelines)
    assert r["nodal_pressure"].shape == (6, n_nodes) and r["nodal_pressure"].dtype == np.float64
    assert r["pipeline_flowrate"].shape == (6, n_pipes)
    assert r["nodal_gas_composition"].shape == (6, n_nodes, len(GERG_COMPONENTS))
    assert r["nodal_gas_composition"].dtype == np.float32
    assert r["components"] == GERG_COMPONENTS
    np.testing.assert_array_equal(
        r["nodal_hydrogen_fraction"], r["nodal_gas_composition"][:, :, HYDROGEN_INDEX]
    )
    np.testing.assert_allclose(r["nodal_gas_composition"].sum(axis=2), 1.0, atol=1e-5)
    assert r["converged"] == [True] * 6


def test_chunked_npz_equals_unchunked(network, tmp_path):
    whole = run(network, tmp_path)
    parts = run(network, tmp_path, save_to_file=True, output_format="npz", chunk=4)
    files = sorted(parts["files"])
    assert len(files) == 2 and "nodal_pressure" not in parts
    loaded = [np.load(f, allow_pickle=True) for f in files]
    np.testing.assert_allclose(
        np.concatenate([d["nodal_pressure"] for d in loaded]), whole["nodal_pressure"]
    )
    np.testing.assert_array_equal(
        np.concatenate([d["nodal_gas_composition"] for d in loaded]), whole["nodal_gas_composition"]
    )
    assert list(np.concatenate([d["converged"] for d in loaded])) == [True] * 6


@pytest.mark.parametrize("fmt", ["excel", "csv", "parquet"])
def test_table_formats_flatten_compositions(network, tmp_path, fmt):
    r = run(network, tmp_path, save_to_file=True, output_format=fmt)
    assert r["files"]
    if fmt == "excel":
        df = pd.read_excel(r["files"][0], sheet_name="Nodal Gas Composition", index_col=0)
    elif fmt == "csv":
        df = pd.read_csv([f for f in r["files"] if "Composition" in f][0], index_col=0)
    else:
        df = pd.read_parquet([f for f in r["files"] if "Composition" in f][0])
    assert df.shape == (6, len(network.nodes) * len(GERG_COMPONENTS))
    assert df.columns[0] == f"node_1:{GERG_COMPONENTS[0]}"


def test_chunk_longer_than_run_warns(network, tmp_path):
    with pytest.warns(ResultSizeWarning, match="not shorter than the run"):
        run(network, tmp_path, save_to_file=True, output_format="npz", chunk="week")


def test_memory_warning(network):
    with pytest.warns(ResultSizeWarning, match="held in memory"):
        check_result_configuration(network, KEYS, 8760, "npz", True, None, memory_warning_gb=1e-3)


def test_excel_limits_and_size(network):
    with pytest.raises(ValueError, match="Excel sheets hold at most"):
        check_result_configuration(network, KEYS, 2_000_000, "excel", True, None, memory_warning_gb=1e9)
    with pytest.warns(ResultSizeWarning, match="Excel output"):
        check_result_configuration(network, KEYS, 100_000, "excel", True, None, memory_warning_gb=1e9)


def test_chunk_requires_files(network):
    with pytest.raises(ValueError, match="requires save_to_file"):
        check_result_configuration(network, KEYS, 100, "npz", False, 10)


def test_small_run_is_silent(network):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResultSizeWarning)
        check_result_configuration(network, KEYS, 24, "excel", True, None)


def test_estimate_matches_array_size(network, tmp_path):
    r = run(network, tmp_path)
    est = estimate_result_size(network, KEYS, 6)
    actual = sum(r[k].nbytes for k in KEYS)
    assert est["total_bytes"] == actual


def test_outflow_hydrogen_fraction_uses_composition_dtype(network, tmp_path):
    r = run_time_series(
        network, profiles(network, n=2), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="no_mixing", results_to_save=["pipeline_outflow_hydrogen_fraction"],
        log_errors=False, save_to_file=False, composition_dtype=np.float32,
    )
    assert r["pipeline_outflow_hydrogen_fraction"].dtype == np.float32


def test_npz_batch_results_are_step_by_pipe_in_every_part(network, tmp_path):
    # At the first step every pipe holds one batch, so a plain object-array
    # conversion would give step x pipe x batch there and step x pipe later.
    run_time_series(
        network, profiles(network, n=3), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="batch_tracking", results_to_save=["pipeline_batch_locations"],
        log_errors=False, save_to_file=True, output_format="npz", chunk=1,
        output_filename=str(tmp_path / "res"),
    )
    parts = sorted(glob.glob(str(tmp_path / "res_part*.npz")))
    assert len(parts) == 3
    for path in parts:
        arr = np.load(path, allow_pickle=True)["pipeline_batch_locations"]
        assert arr.shape == (1, len(network.pipelines))
        assert all(isinstance(cell, list) for cell in arr[0])
