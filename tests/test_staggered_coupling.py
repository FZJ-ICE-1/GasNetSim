"""Composition-pressure coupling: the direct solve feeds tracked compositions into
the hydraulics, the staggered pressure step keeps them fixed and advances batches
once per time step, and both strategies reach the same coupled state."""
import copy
import logging
import re
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.simulation.results import HYDROGEN_INDEX
from GasNetSim.simulation.strategies import DirectStrategy

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IRISH13 = EXAMPLES / "Irish13"
# H2 injected at nodes 4-6, each connected to the grid by a short pipe.
IRISH13_H2 = EXAMPLES / "Irish13_h2_injections"
TOL = 1e-6


@pytest.fixture(scope="module")
def h2_network():
    return gns.create_network_from_folder(IRISH13_H2)


def solve(network, strategy, tracking_method="simple_mixing", **kwargs):
    net = copy.deepcopy(network)
    net.simulation(
        tol=TOL, max_iter=100, tracking_method=tracking_method,
        coupling_strategy=strategy, **kwargs,
    )
    return net


def solve_staggered_tightly(network, tracking_method="simple_mixing"):
    return solve(
        network, "staggered", tracking_method=tracking_method, coupling_tol=1e-8,
        composition_relaxation_factor=1.0, coupling_max_iter=100,
    )


def pressures(net):
    return np.array([n.pressure for n in net.nodes.values()])


def hydrogen(net):
    return np.array([n.gas_mixture.eos_composition[HYDROGEN_INDEX] for n in net.nodes.values()])


def flows(net):
    return np.array([c.flow_rate for c in net.connections.values()])


def nodal_imbalance(net):
    inflow = {i: 0.0 for i in net.nodes}
    for c in net.connections.values():
        inflow[c.inlet_index] -= c.flow_rate
        inflow[c.outlet_index] += c.flow_rate
    return max(
        abs(inflow[i] - n.volumetric_flow)
        for i, n in net.nodes.items() if i not in net.non_junction_nodes
    )


def test_pressure_step_keeps_compositions_fixed(h2_network):
    net = solve(h2_network, "direct")  # a converged, non-uniform composition field
    before = hydrogen(net)
    DirectStrategy(run_composition_tracking=False).solve(
        net, max_iter=100, tol=TOL, underrelaxation_factor=2.0, use_cuda=False,
        sparse_matrix=False, tracking_method="no_mixing", time_step=3600,
    )
    np.testing.assert_array_equal(hydrogen(net), before)


def test_staggered_converges_with_shortpipe_injections(h2_network):
    # Used to stall at a constant composition delta: the pressure step itself
    # mixed H2 across the short pipes, and the composition step undid it.
    net = solve(h2_network, "staggered")
    assert np.all(np.isfinite(pressures(net)))


def test_staggered_advances_batches_once_per_time_step():
    network = gns.create_network_from_folder(IRISH13)
    direct = solve(network, "direct", tracking_method="batch_tracking")
    staggered = solve(network, "staggered", tracking_method="batch_tracking")
    for i, pipe in direct.pipelines.items():
        other = staggered.pipelines[i]
        assert len(other.batch_location_history) == len(pipe.batch_location_history)
        np.testing.assert_allclose(
            other.batch_location_history, pipe.batch_location_history, rtol=1e-3
        )


def test_direct_solve_is_a_fixed_point_of_the_coupled_equations(h2_network):
    # Solving again from a converged state must not move it. Before the pipe
    # law saw the tracked compositions, every re-solve moved the pressures
    # (by 2.8 kPa on this network), because each solve used the compositions
    # of the one before.
    direct = solve(h2_network, "direct")
    again = copy.deepcopy(direct)
    again.simulation(tol=TOL, max_iter=100, tracking_method="simple_mixing")
    np.testing.assert_allclose(pressures(again), pressures(direct), atol=0.01)  # Pa
    np.testing.assert_allclose(hydrogen(again), hydrogen(direct), atol=1e-8)


@pytest.mark.parametrize("tracking_method", ["simple_mixing", "batch_tracking"])
def test_direct_and_staggered_reach_the_same_state(h2_network, tracking_method):
    # For batch tracking both must also start from the same state: the gas in
    # the pipes at the start of the step, not the seeded nodal compositions.
    staggered = solve_staggered_tightly(h2_network, tracking_method)
    direct = solve(h2_network, "direct", tracking_method=tracking_method)
    np.testing.assert_allclose(pressures(direct), pressures(staggered), atol=0.1)  # Pa
    np.testing.assert_allclose(flows(direct), flows(staggered), atol=1e-5)  # sm3/s
    np.testing.assert_allclose(hydrogen(direct), hydrogen(staggered), atol=1e-7)


def test_staggered_returned_network_balances(h2_network):
    net = solve(h2_network, "staggered")
    assert nodal_imbalance(net) <= 10 * TOL
    assert net.last_solve_result.final_residual_max <= 10 * TOL


@pytest.mark.parametrize("tracking_method", ["simple_mixing", "batch_tracking"])
def test_staggered_outer_iterations_stay_bounded(h2_network, tracking_method, caplog):
    # 3 outer iterations at the defaults (no composition damping). With the
    # former relaxation of 0.5 it took 12; before every iteration ended with a
    # pressure step, meeting the balance check took 20 at tol 1e-6; before the
    # composition steps started from the start-of-step state, batch tracking
    # did not converge in 20.
    with caplog.at_level(logging.INFO, logger="GasNetSim.simulation.strategies.staggered"):
        solve(h2_network, "staggered", tracking_method=tracking_method)
    # The log can also contain "Simulation converges in ..." for each inner solve.
    match = re.search(r"Staggered coupling converges in (\d+) iteration", caplog.text)
    assert match is not None
    assert int(match.group(1)) <= 6


def test_staggered_failure_reports_the_last_imbalance(h2_network):
    with pytest.raises(RuntimeError, match=r"not converged in 2 iteration.*nodal imbalance"):
        solve(h2_network, "staggered", coupling_max_iter=2)
