"""Gas circulating in closed loops without any feed.

The mixing equations of such a component only fix that its junctions share
one gas; which gas is left open. The tracker keeps the gas of the start of
the solve. Round-off can give the singular system a nonzero LU pivot, so
this must not rely on the solver reporting singularity. Prescribed flows:
the composition tracker alone, not a pressure field producing them.
"""
import numpy as np
import pytest

from GasNetSim import Network, Node, Pipeline
from GasNetSim.simulation.formulations.composition_tracker import (
    CompositionTracker,
    snapshot_batch_state,
)


@pytest.mark.parametrize("rate", [1.0, 0.1, 10.1])
@pytest.mark.parametrize("tracking", ["simple_mixing", "batch_tracking"])
def test_closed_loop(rate, tracking):
    nodes = {
        1: Node(node_index=1, node_type="reference", pressure_pa=7e6,
                gas_composition={"methane": 1.0}),
        **{i: Node(node_index=i, volumetric_flow=0.0, gas_composition={"methane": 1.0})
           for i in range(2, 7)},
    }
    pipes = {}
    # Two circulating loops through node 2, and an idle connection to the reference.
    for k, (src, dest, q) in enumerate([(1, 2, 0.0), (2, 3, rate), (3, 4, rate), (4, 2, rate),
                                        (2, 5, 2 * rate), (5, 6, 2 * rate), (6, 2, 2 * rate)], 1):
        pipe = Pipeline(pipeline_index=k, inlet=nodes[src], outlet=nodes[dest],
                        diameter=0.5, length=100.0)
        pipe.flow_rate = q
        pipe.flow_velocity = 200.0 if q else 0.0
        pipe.batch_direction = 1
        pipe.outflow_composition = nodes[src].gas_mixture.eos_composition.copy()
        pipes[k] = pipe
    network = Network(nodes=nodes, pipelines=pipes)
    network.batch_outflow = "end_of_step"
    tracker = CompositionTracker(network=network, tracking_method=tracking, time_step=1.0,
                                 cached_batch_information=snapshot_batch_state(pipes))
    result = tracker.update()
    columns = [network.node_id_to_simulation_node_index(i) for i in range(2, 7)]
    np.testing.assert_allclose(result[:, columns].sum(axis=0), 1.0, atol=1e-10)
    np.testing.assert_allclose(result[0, columns], 1.0, atol=1e-10)  # methane
