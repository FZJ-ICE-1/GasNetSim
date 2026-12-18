"""Prescribed-flow mixing tests for the terrain investigation.

This exercises the composition tracker alone. It does not assert that a
particular pressure field will generate the specified trial flows.
"""
import numpy as np
import pytest

from GasNetSim import Network, Node, Pipeline
from GasNetSim.simulation.formulations.composition_tracker import (
    CompositionTracker, snapshot_batch_state,
)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "after_acyclic_trial"])
@pytest.mark.parametrize(
    "tracking, travel, expected",
    [
        ("simple_mixing", 20.0, [1.0, 1.0, 1.0]),
        ("batch_tracking", 20.0, [0.5, 0.0, 0.0]),
        ("batch_tracking", 200.0, [8 / 15, 4 / 15, 2 / 15]),
    ],
)
def test_loop_with_hydrogen_feed(warm, tracking, travel, expected):
    # Hydrogen enters at 1. The loop is 2 -> 3 -> 4 -> 2, with a draw at 3.
    # The first pipe contains hydrogen and all three loop pipes contain methane.
    nodes = {
        1: Node(node_index=1, node_type="reference", pressure_pa=7e6,
                gas_composition={"hydrogen": 1.0}),
        **{i: Node(node_index=i, volumetric_flow=float(i == 3),
                   gas_composition={"methane": 1.0}) for i in [2, 3, 4]},
    }
    pipes = {}
    for k, (src, dest, q) in enumerate([(1, 2, 1.), (2, 3, 2.), (3, 4, 1.), (4, 2, 1.)], 1):
        p = Pipeline(pipeline_index=k, inlet=nodes[src], outlet=nodes[dest],
                     diameter=0.5 * np.sqrt(q), length=100.0)
        p.flow_rate = q
        p.flow_velocity = travel
        p.batch_direction = 1
        p.outflow_composition = nodes[src].gas_mixture.eos_composition.copy()
        pipes[k] = p
    net = Network(nodes=nodes, pipelines=pipes)
    net.batch_outflow = "time_averaged"
    tracker = CompositionTracker(network=net, tracking_method=tracking, time_step=1.0,
                                 cached_batch_information=snapshot_batch_state(pipes))
    if warm:
        # A previous trial has the return leg at rest. The next evaluation
        # of the same physical time step must include it when it reactivates.
        pipes[4].flow_rate = pipes[4].flow_velocity = 0.0
        tracker.update()
        pipes[4].flow_rate = 1.0
        pipes[4].flow_velocity = travel

    # For 20 m travel each discharge is entirely from initial inventory.
    # For 200 m travel each loop pipe discharges half old and half incoming gas.
    # Hence x2=(1+x4/2)/2, x3=x2/2, x4=x3/2.
    result = tracker.update()
    idx = [net.node_id_to_simulation_node_index(i) for i in [2, 3, 4]]
    np.testing.assert_allclose(result[14, idx], expected, atol=1e-10)

