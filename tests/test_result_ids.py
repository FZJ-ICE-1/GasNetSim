"""Time-series results carry the actual node and pipeline IDs, and every result
key can be recorded (nodal_WI_MJ_per_sm3 raised AttributeError).

Columns were labelled node_1, node_2, ... / pipeline_1, ... in iteration
order, so a network with sparse IDs (1, 3, 5, 10) wrote node 10's values as
"node_4".
"""
import glob
import importlib.util
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.constants import bar

import GasNetSim as gns
from GasNetSim import Network, Node, Pipeline
from GasNetSim.components.gas_mixture import calculate_gas_mixture
from GasNetSim.components.gas_mixture.gas_mixture import update_gas_mixture
from GasNetSim.components.gas_mixture.typical_mixture_composition import HYDROGEN, NATURAL_GAS_gri30
from GasNetSim.simulation.timeseries import VALID_RESULT_KEYS, run_time_series

IRISH13 = Path(__file__).resolve().parents[1] / "examples" / "Irish13"
NODE_IDS = [1, 3, 5, 10]
PIPE_IDS = [11, 12, 13]


def sparse_network():
    nodes = {
        10: Node(node_index=10, volumetric_flow=10.0, temperature=288.15,
                 gas_composition=NATURAL_GAS_gri30, node_type="demand"),
        3: Node(node_index=3, volumetric_flow=-2.0, temperature=288.15,
                gas_composition=HYDROGEN, node_type="demand"),
        5: Node(node_index=5, volumetric_flow=10.0, temperature=288.15,
                gas_composition=NATURAL_GAS_gri30, node_type="demand"),
        1: Node(node_index=1, pressure_pa=70 * bar, temperature=288.15,
                gas_composition=NATURAL_GAS_gri30, node_type="reference"),
    }
    ends = {13: (3, 5), 11: (1, 5), 12: (5, 10)}
    pipes = {pid: Pipeline(pipeline_index=pid, inlet=nodes[u], outlet=nodes[v], diameter=0.5,
                           length=20_000, efficiency=0.95, roughness=1e-4)
             for pid, (u, v) in ends.items()}
    return Network(nodes=OrderedDict(nodes), pipelines=pipes)


def profiles(network, n=2):
    base = pd.Series({i: nd.volumetric_flow for i, nd in network.nodes.items()
                      if i not in network.reference_nodes})
    return pd.DataFrame([base * (1 + 0.02 * k) for k in range(n)], index=range(n))


def test_wobbe_index():
    for composition, expected_mj in ((OrderedDict({"methane": 1.0}), 53.5), (HYDROGEN, 48.4)):
        gas = calculate_gas_mixture(50 * bar, 288.15, composition)
        assert gas.WI_J_per_sm3 == pytest.approx(gas.HHV_J_per_sm3 / math.sqrt(gas.specific_gravity))
        # Superior Wobbe index at 0 degC metering and 25 degC combustion.
        assert gas.WI_J_per_sm3 / 1e6 == pytest.approx(expected_mj, rel=0.01)
        before = gas.WI_J_per_sm3
        update_gas_mixture(gas)
        assert gas.WI_J_per_sm3 == before


def test_every_result_key_can_be_recorded():
    network = gns.create_network_from_folder(IRISH13)
    results = run_time_series(
        network, profiles(network), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="batch_tracking", results_to_save=list(VALID_RESULT_KEYS),
        save_to_file=False, log_errors=False,
    )
    assert all(results["converged"])
    assert np.all(np.isfinite(results["nodal_WI_MJ_per_sm3"]))


def test_in_memory_results_follow_the_ids():
    network = sparse_network()
    results = run_time_series(
        network, profiles(network), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="simple_mixing", results_to_save=["nodal_pressure", "pipeline_flowrate"],
        save_to_file=False, log_errors=False,
    )
    assert results["node_ids"] == NODE_IDS and results["pipeline_ids"] == PIPE_IDS
    pressure = dict(zip(results["node_ids"], results["nodal_pressure"][-1]))
    flow = dict(zip(results["pipeline_ids"], results["pipeline_flowrate"][-1]))
    assert pressure[1] == pytest.approx(70 * bar)
    assert pressure[10] < pressure[5] < pressure[1]
    assert flow[13] == pytest.approx(2.0 * 1.02, rel=1e-6)  # the hydrogen supply pipe
    assert flow[12] == pytest.approx(10.0 * 1.02, rel=1e-6)


FORMATS = ["csv", "json", "excel", "npz", "parquet"]
if importlib.util.find_spec("tables") is not None:
    FORMATS.append("hdf5")


@pytest.mark.parametrize("output_format", FORMATS)
@pytest.mark.parametrize("chunk", [None, 1])
def test_written_columns_carry_the_ids(tmp_path, output_format, chunk):
    network = sparse_network()
    name = tmp_path / "run"
    results = run_time_series(
        network, profiles(network), profile_type="volumetric", tolerance=1e-6, max_iter=50,
        tracking_method="simple_mixing",
        results_to_save=["nodal_pressure", "pipeline_flowrate", "nodal_gas_composition"],
        output_format=output_format, output_filename=str(name), chunk=chunk, log_errors=False,
    )
    files = results["files"]
    assert files
    last = sorted(files)[-1] if output_format in ("npz", "excel", "hdf5") else None
    if output_format == "npz":
        data = np.load(last)
        assert list(data["node_ids"]) == NODE_IDS and list(data["pipeline_ids"]) == PIPE_IDS
        pressure = dict(zip(data["node_ids"], data["nodal_pressure"][-1]))
    else:
        if output_format == "excel":
            sheets = pd.read_excel(last, sheet_name=None, index_col=0)
            pressure_df, flow_df, comp_df = (sheets["Nodal Pressure"], sheets["Pipeline Flowrate"],
                                             sheets["Nodal Gas Composition"])
        elif output_format == "hdf5":
            with pd.HDFStore(last) as store:
                pressure_df, flow_df, comp_df = (store["Nodal_Pressure"], store["Pipeline_Flowrate"],
                                                 store["Nodal_Gas_Composition"])
        else:
            def read(sheet):
                # One directory per (part) file; the last part holds the last step.
                path = sorted(glob.glob(str(tmp_path / "**" / f"{sheet}.{output_format}"),
                                        recursive=True))[-1]
                if output_format == "csv":
                    return pd.read_csv(path, index_col=0)
                if output_format == "json":
                    return pd.read_json(path, orient="split")
                return pd.read_parquet(path)
            pressure_df, flow_df, comp_df = read("Nodal Pressure"), read("Pipeline Flowrate"), read("Nodal Gas Composition")
        assert list(pressure_df.columns) == [f"node_{i}" for i in NODE_IDS]
        assert list(flow_df.columns) == [f"pipeline_{i}" for i in PIPE_IDS]
        assert comp_df.columns[0].startswith("node_1:") and comp_df.columns[-1].startswith("node_10:")
        pressure = {int(c.split("_")[1]): v for c, v in pressure_df.iloc[-1].items()}
    assert pressure[1] == pytest.approx(70 * bar)
    assert pressure[10] < pressure[5] < pressure[1]


def _manual_export(tmp_path, fail_first):
    network = sparse_network()
    keys = ["nodal_pressure", "pipeline_flowrate"]
    rows = {key: [] for key in keys}
    if fail_first:
        gns.save_failed_time_step(network, rows, keys)
    gns.save_time_series_results(network, rows, keys)
    gns.save_time_series_results_to_file(
        rows, list(range(1 + int(fail_first))), output_format="csv",
        output_filename=str(tmp_path))
    return rows


@pytest.mark.parametrize("fail_first", [False, True])
def test_manual_writer_preserves_sparse_ids(tmp_path, fail_first):
    _manual_export(tmp_path, fail_first)
    for name, prefix, ids in [("Nodal Pressure", "node", NODE_IDS),
                              ("Pipeline Flowrate", "pipeline", PIPE_IDS)]:
        df = pd.read_csv(tmp_path / f"{name}.csv", index_col=0)
        assert list(df.columns) == [f"{prefix}_{i}" for i in ids]


def test_manual_writer_marks_failures(tmp_path):
    _manual_export(tmp_path, True)
    flags = pd.read_csv(tmp_path / "Converged.csv", index_col=0)
    assert flags["converged"].tolist() == [False, True]


def test_manual_writer_rejects_changed_column_ids():
    network = sparse_network()
    rows = {"nodal_pressure": []}
    gns.save_time_series_results(network, rows, ["nodal_pressure"])
    network.nodes[17] = network.nodes.pop(10)
    with pytest.raises(ValueError, match="node_ids"):
        gns.save_time_series_results(network, rows, ["nodal_pressure"])
    assert len(rows["nodal_pressure"]) == 1


def test_manual_writer_can_reuse_keys_view():
    network = sparse_network()
    rows = {"nodal_pressure": []}
    keys = rows.keys()
    gns.save_time_series_results(network, rows, keys)
    gns.save_failed_time_step(network, rows, keys)
    assert rows["converged"] == [True, False]
    assert len(rows["nodal_pressure"]) == 2
