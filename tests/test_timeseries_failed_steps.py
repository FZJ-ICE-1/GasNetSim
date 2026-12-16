"""A failed time step is flagged, stored as NaN, and not used as a warm start."""
from pathlib import Path

import numpy as np
import pytest
import pandas as pd

import GasNetSim as gns
from GasNetSim.simulation.timeseries import run_time_series

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IRISH13 = EXAMPLES / "Irish13"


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


def test_invalid_simulation_option_is_raised_before_the_run(monkeypatch):
    # A configuration error, not a failed time step: no step is solved.
    import GasNetSim.simulation.timeseries as ts

    def must_not_run(*args, **kwargs):
        raise AssertionError("solved despite an invalid configuration")

    monkeypatch.setattr(ts, "run_snapshot", must_not_run)
    network = gns.create_network_from_folder(IRISH13)
    profiles = _three_steps(network)
    for options, error, match in (
        ({"formulation": "typo"}, ValueError, "Unknown formulation"),
        ({"tracking_method": "typo"}, ValueError, "Unknown tracking method"),
        ({"coupling_strategy": "typo"}, ValueError, "Unknown coupling_strategy"),
        ({"batch_outflow": "typo"}, ValueError, "Unknown batch_outflow"),
        ({"coupling_strategy": "staggered", "formulation": "pressure_flow"}, ValueError,
         "staggered strategy supports only"),
        ({"coupling_strategy": "staggered", "coupling_max_iter": 0}, ValueError,
         "coupling_max_iter must be at least 1"),
        ({"formulation": "pressure_flow", "sparse_matrix": True}, NotImplementedError,
         "dense CPU matrix"),
        ({"formulaton": "pressure"}, TypeError, "Invalid simulation option"),
        ({"profile_type": "typo"}, ValueError, "Unknown profile type"),
    ):
        kwargs = {"profile_type": "volumetric", "tracking_method": "simple_mixing", **options}
        with pytest.raises(error, match=match):
            run_time_series(network, profiles, save_to_file=False, log_errors=False, **kwargs)


def test_output_error_propagates_and_is_not_a_failed_step(monkeypatch, tmp_path):
    # Writing a chunk fails: the run stops with that error instead of
    # recording the step as failed and writing it a second time.
    import GasNetSim.simulation.results as results_module
    real = results_module.write_results
    calls = {"n": 0}

    def failing_write(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("disk full")
        return real(*args, **kwargs)

    monkeypatch.setattr(results_module, "write_results", failing_write)
    network = gns.create_network_from_folder(IRISH13)
    with pytest.raises(ValueError, match="disk full"):
        run_time_series(
            network, _three_steps(network).iloc[:2], profile_type="volumetric",
            tracking_method="no_mixing", log_errors=False, results_to_save=["nodal_pressure"],
            save_to_file=True, output_format="npz", chunk=1,
            output_filename=str(tmp_path / "run"),
        )


def test_chunked_output_has_one_row_per_time_step(tmp_path):
    network = gns.create_network_from_folder(IRISH13)
    profiles = _three_steps(network)
    results = run_time_series(
        network, profiles, profile_type="volumetric", tracking_method="no_mixing",
        log_errors=False, results_to_save=["nodal_pressure"], save_to_file=True,
        output_format="npz", chunk=2, output_filename=str(tmp_path / "run"),
    )
    assert results["converged"] == [True, True, True]
    steps = np.concatenate([np.load(f)["time_steps"] for f in results["files"]])
    np.testing.assert_array_equal(steps, profiles.index.astype(str))  # npz keeps them as text
    rows = sum(np.load(f)["nodal_pressure"].shape[0] for f in results["files"])
    assert rows == len(profiles)


def test_energy_profile_is_met_where_hydrogen_arrives(monkeypatch):
    # Nodes read from file are volumetric. An energy profile must be met with
    # the gas each node receives, not converted once with the initial gas and
    # held as a volume (which delivered 73 % of the energy at a node with 40 %
    # hydrogen).
    import GasNetSim.simulation.timeseries as ts
    real = ts.run_snapshot
    solved = {}

    def keep(network, **kwargs):
        solved["net"] = real(network=network, **kwargs)
        return solved["net"]

    monkeypatch.setattr(ts, "run_snapshot", keep)
    network = gns.create_network_from_folder(EXAMPLES / "Irish13_h2_injections")
    demand = {i: n.energy_flow for i, n in network.nodes.items()
              if i not in network.reference_nodes and n.energy_flow and n.energy_flow > 0}
    results = run_time_series(network, pd.DataFrame([demand]), profile_type="energy",
                              tracking_method="simple_mixing", save_to_file=False,
                              log_errors=False, results_to_save=["nodal_pressure"])
    assert results["converged"] == [True]
    net = solved["net"]
    assert max(net.nodes[i].gas_mixture.composition.get("hydrogen", 0.0) for i in demand) > 0.3
    for i, requested in demand.items():
        assert net.nodes[i].energy_flow == pytest.approx(requested, rel=1e-9)
