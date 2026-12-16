"""A failed time step is flagged, stored as NaN, and not used as a warm start."""
from pathlib import Path

import numpy as np
import pandas as pd

import GasNetSim as gns
from GasNetSim.simulation.timeseries import run_time_series

IRISH13 = Path(__file__).resolve().parents[1] / "examples" / "Irish13"


def test_failed_step_is_flagged_and_not_reused():
    network = gns.create_network_from_folder(IRISH13)
    demand = {
        i: n.volumetric_flow
        for i, n in network.nodes.items()
        if i not in network.reference_nodes and n.volumetric_flow is not None
    }
    normal = pd.Series(demand)
    profiles = pd.DataFrame([normal, normal * 100.0, normal], index=[0, 1, 2])

    results = run_time_series(
        network,
        profiles,
        profile_type="volumetric",
        tolerance=1e-6,
        # The damped pressure-flow default needs 33 iterations for the normal
        # steps (the nodal formulation 26); the 100-fold step fails either way.
        max_iter=50,
        tracking_method="no_mixing",
        save_to_file=False,
        log_errors=False,
    )

    assert results["converged"] == [True, False, True]
    assert np.all(np.isnan(results["nodal_pressure"][1]))
    assert np.all(np.isnan(results["pipeline_flowrate"][1]))
    np.testing.assert_allclose(results["nodal_pressure"][2], results["nodal_pressure"][0], rtol=1e-6)


def _three_steps(network):
    demand = pd.Series({
        i: n.volumetric_flow
        for i, n in network.nodes.items()
        if i not in network.reference_nodes and n.volumetric_flow is not None
    })
    return pd.DataFrame([demand, demand, demand], index=[0, 1, 2])


def _fail_at_step_one(monkeypatch, error):
    import GasNetSim.simulation.timeseries as ts
    real = ts.run_snapshot
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(ts, "run_snapshot", flaky)


def test_value_error_fails_only_that_step(monkeypatch, tmp_path):
    # e.g. a flow-direction cycle or an EOS evaluation out of range
    _fail_at_step_one(monkeypatch, ValueError("flow directions form a cycle"))
    network = gns.create_network_from_folder(IRISH13)
    results = run_time_series(
        network, _three_steps(network), profile_type="volumetric", tolerance=1e-6,
        tracking_method="no_mixing", save_to_file=False,
        output_filename=str(tmp_path / "run"),
    )
    assert results["converged"] == [True, False, True]
    log = (tmp_path / "run_error_log.txt").read_text()
    assert "ValueError: flow directions form a cycle" in log
    assert "Time step: 1" in log


def test_programming_error_stops_the_run(monkeypatch):
    import pytest
    _fail_at_step_one(monkeypatch, KeyError("missing node"))
    network = gns.create_network_from_folder(IRISH13)
    with pytest.raises(KeyError):
        run_time_series(
            network, _three_steps(network), profile_type="volumetric", tolerance=1e-6,
            tracking_method="no_mixing", save_to_file=False, log_errors=False,
        )


def test_gas_state_error_fails_only_that_step(monkeypatch, tmp_path):
    # An iterate that leaves the EOS domain (e.g. negative pressure).
    from GasNetSim.utils.exception import GasStateError
    _fail_at_step_one(monkeypatch, GasStateError("p=-1e5 Pa"))
    network = gns.create_network_from_folder(IRISH13)
    results = run_time_series(
        network, _three_steps(network), profile_type="volumetric", tolerance=1e-6,
        tracking_method="no_mixing", save_to_file=False,
        output_filename=str(tmp_path / "run"),
    )
    assert results["converged"] == [True, False, True]


def test_type_error_stops_the_run(monkeypatch):
    # A TypeError is a programming or input error, not a failed solve.
    import pytest
    _fail_at_step_one(monkeypatch, TypeError("unsupported operand type(s)"))
    network = gns.create_network_from_folder(IRISH13)
    with pytest.raises(TypeError):
        run_time_series(
            network, _three_steps(network), profile_type="volumetric", tolerance=1e-6,
            tracking_method="no_mixing", save_to_file=False, log_errors=False,
        )
