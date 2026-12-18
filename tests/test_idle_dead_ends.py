"""Idle dead-end branches: junctions without demand at the end of a pipe carry
no flow. PressureProblem (formulation="pressure") takes them out of the Newton
system, sets their pipe
flows to zero and gives them the pressure of zero flow (hydrostatic)."""
import numpy as np
import pytest
from scipy.constants import bar

from GasNetSim import Network, Node, Pipeline
from GasNetSim.simulation.formulations.pressure_problem import PressureProblem


def _network(altitudes=(0.0, 0.0, 0.0, 0.0), dead_end_gas=None):
    # 1 (reference) -> 2 (demand) -> 3 -> 4, with 3 and 4 idle; 3 and 4 hold
    # methane unless dead_end_gas is given.
    dead_end_gas = dead_end_gas or {"methane": 1.0}
    nodes = {
        1: Node(node_index=1, pressure_pa=70 * bar, temperature=288.15, node_type="reference",
                altitude=altitudes[0], gas_composition={"methane": 0.9, "hydrogen": 0.1}),
        2: Node(node_index=2, volumetric_flow=10.0, temperature=288.15, altitude=altitudes[1],
                gas_composition={"methane": 0.9, "hydrogen": 0.1}),
        3: Node(node_index=3, volumetric_flow=0.0, temperature=288.15, altitude=altitudes[2],
                gas_composition=dict(dead_end_gas)),
        4: Node(node_index=4, volumetric_flow=0.0, temperature=288.15, altitude=altitudes[3],
                gas_composition=dict(dead_end_gas)),
    }
    pipes = {
        k: Pipeline(pipeline_index=k, inlet=nodes[a], outlet=nodes[b], diameter=0.5,
                    length=20_000, efficiency=0.95, roughness=1e-4)
        for k, (a, b) in enumerate([(1, 2), (2, 3), (3, 4)], 1)
    }
    return Network(nodes=nodes, pipelines=pipes)


def test_idle_branch_is_found_and_taken_out():
    network = _network()
    problem = PressureProblem(network, tracking_method="simple_mixing")
    assert [(node, pipe.pipeline_index, nb) for node, pipe, nb in problem._dead_ends] == [
        (4, 3, 3), (3, 2, 2)]
    assert len(problem.initial_state()) == 1  # only node 2 is an unknown


@pytest.mark.parametrize("tracking", ["simple_mixing", "batch_tracking"])
def test_flat_idle_branch(tracking):
    network = _network()
    network.simulation(tol=1e-8, tracking_method=tracking, time_step=3600, formulation="pressure")
    assert network.pipelines[2].flow_rate == 0.0
    assert network.pipelines[3].flow_rate == 0.0
    assert network.nodes[3].pressure == network.nodes[2].pressure
    assert network.nodes[4].pressure == network.nodes[2].pressure
    # Stagnant gas stays as it was.
    assert network.nodes[4].gas_mixture.composition.get("hydrogen", 0.0) == 0.0


@pytest.mark.parametrize("tracking", ["simple_mixing", "batch_tracking"])
def test_inclined_idle_branch_is_hydrostatic(tracking):
    network = _network(altitudes=(0.0, 0.0, 60.0, 150.0))
    network.simulation(tol=1e-8, tracking_method=tracking, time_step=3600, formulation="pressure")
    for k in (2, 3):
        pipe = network.pipelines[k]
        assert pipe.flow_rate == 0.0
        balance = pipe.inlet.pressure ** 2 - pipe.outlet.pressure ** 2 - pipe.calc_pipe_slope_correction()
        assert abs(balance) < 1e-6 * pipe.inlet.pressure ** 2
    # Uphill, the pressure falls with the weight of the gas column.
    assert network.nodes[2].pressure > network.nodes[3].pressure > network.nodes[4].pressure
    # The stagnant methane stays. (Kept in the Newton system instead, the
    # dead ends' gas switches with the sign of round-off flows, and with it
    # the elevation term: this case then does not converge in 300 iterations.)
    for node_id in (3, 4):
        assert network.nodes[node_id].gas_mixture.composition.get("hydrogen", 0.0) == 0.0


def test_same_solution_as_solving_the_idle_branch():
    # With one gas throughout, keeping the branch in the Newton system gives
    # the same state (within tolerance; its flows are only numerically zero).
    gas = {"methane": 0.9, "hydrogen": 0.1}
    eliminated = _network(altitudes=(0.0, 0.0, 60.0, 150.0), dead_end_gas=gas)
    eliminated.simulation(tol=1e-8, tracking_method="simple_mixing", formulation="pressure")
    kept = _network(altitudes=(0.0, 0.0, 60.0, 150.0), dead_end_gas=gas)
    PressureProblem.ELIMINATE_IDLE_DEAD_ENDS = False
    try:
        kept.simulation(tol=1e-6, max_iter=300, tracking_method="simple_mixing", formulation="pressure")
    finally:
        PressureProblem.ELIMINATE_IDLE_DEAD_ENDS = True
    for node_id in (2, 3, 4):
        assert eliminated.nodes[node_id].pressure == pytest.approx(kept.nodes[node_id].pressure, rel=1e-6)
    assert abs(kept.pipelines[2].flow_rate) < 1e-6


def test_node_with_demand_is_not_idle():
    network = _network()
    network.nodes[4].volumetric_flow = 1.0
    problem = PressureProblem(network, tracking_method="simple_mixing")
    assert problem._dead_ends == []
