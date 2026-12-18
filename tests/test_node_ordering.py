"""Results must not depend on the order in which nodes and connections are given.

The simulation numbers nodes by sorted ID. Vectors built by iterating over
``network.nodes`` (initial pressures, temperatures, demands, ...) were placed
at those indices, so a network whose node dictionary was not in ascending ID
order exchanged data between nodes: it either did not converge, or converged
with the temperatures of two nodes swapped.
"""

from collections import OrderedDict

import numpy as np
import pytest
from scipy.constants import bar

from GasNetSim import Network, Node, Pipeline
from GasNetSim.components.gas_mixture.typical_mixture_composition import (
    HYDROGEN,
    NATURAL_GAS_gri30,
)

# Sparse IDs: reference 1, demands 5 and 10 (equal demand, different
# temperature), hydrogen supply 3 feeding node 5.
NODE_IDS = (1, 3, 5, 10)
ORDERS = (
    (1, 3, 5, 10),
    (10, 5, 3, 1),
    (5, 1, 10, 3),
    (3, 10, 1, 5),
)


def _build(node_order, pipe_order):
    nodes = {
        1: Node(node_index=1, pressure_pa=70 * bar, temperature=288.15,
                gas_composition=NATURAL_GAS_gri30, node_type="reference"),
        3: Node(node_index=3, volumetric_flow=-2.0, temperature=300.0,
                gas_composition=HYDROGEN, node_type="demand"),
        5: Node(node_index=5, volumetric_flow=10.0, temperature=280.0,
                gas_composition=NATURAL_GAS_gri30, node_type="demand"),
        10: Node(node_index=10, volumetric_flow=10.0, temperature=310.0,
                 gas_composition=NATURAL_GAS_gri30, node_type="demand"),
    }
    pipe_ends = {11: (1, 5), 12: (5, 10), 13: (3, 5)}
    pipelines = {
        pid: Pipeline(pipeline_index=pid, inlet=nodes[u], outlet=nodes[v], diameter=0.5,
                      length=20_000, efficiency=0.95, roughness=1e-4)
        for pid, (u, v) in ((pid, pipe_ends[pid]) for pid in pipe_order)
    }
    ordered_nodes = OrderedDict((nid, nodes[nid]) for nid in node_order)
    return Network(nodes=ordered_nodes, pipelines=pipelines)


def _state(network):
    nodes = network.nodes
    return {
        "pressure": np.array([nodes[n].pressure for n in NODE_IDS]),
        "temperature": np.array([nodes[n].temperature for n in NODE_IDS]),
        "composition": np.array([nodes[n].gas_mixture.eos_composition for n in NODE_IDS]),
        "volumetric_flow": np.array([nodes[n].volumetric_flow for n in NODE_IDS], dtype=float),
        "pipe_flow": np.array([network.pipelines[p].flow_rate for p in (11, 12, 13)]),
        "hydrogen": np.array([nodes[n].gas_mixture.composition.get("hydrogen", 0.0)
                              for n in NODE_IDS]),
    }


@pytest.mark.parametrize("formulation", ["pressure", "pressure_flow"])
def test_results_do_not_depend_on_insertion_order(formulation):
    states = []
    for k, node_order in enumerate(ORDERS):
        pipe_order = (11, 12, 13) if k % 2 == 0 else (13, 12, 11)
        network = _build(node_order, pipe_order)
        network.simulation(tol=1e-6, max_iter=100, formulation=formulation,
                           tracking_method="simple_mixing")
        states.append(_state(network))

    reference = states[0]
    # Node data stays with its node: inputs are unchanged ...
    np.testing.assert_array_equal(reference["temperature"], [288.15, 300.0, 280.0, 310.0])
    np.testing.assert_array_equal(reference["volumetric_flow"][1:], [-2.0, 10.0, 10.0])
    # ... and the hydrogen supplied at node 3 mixes into nodes 5 and 10 only.
    hydrogen = dict(zip(NODE_IDS, reference["hydrogen"]))
    assert hydrogen[3] == pytest.approx(1.0)
    assert 0 < hydrogen[5] < 1 and hydrogen[10] == pytest.approx(hydrogen[5])
    assert hydrogen[1] < hydrogen[5]
    for state in states[1:]:
        for key in reference:
            np.testing.assert_allclose(state[key], reference[key], rtol=1e-12, atol=1e-12,
                                       err_msg=key)


def test_network_orders_components_by_id():
    network = _build((10, 5, 3, 1), (13, 12, 11))
    assert list(network.nodes) == [1, 3, 5, 10]
    assert list(network.pipelines) == [11, 12, 13]
    for sim_idx, node_id in enumerate(network.nodes):
        assert network.node_id_to_simulation_node_index(node_id) == sim_idx


def _chain(node_order):
    """Reference 1 -> 5 (280 K) -> 10 (310 K), equal demands. Node 5 is the
    inlet of the second pipe, so its temperature enters that pipe's law."""
    nodes = {
        1: Node(node_index=1, pressure_pa=70 * bar, temperature=288.15,
                gas_composition=NATURAL_GAS_gri30, node_type="reference"),
        5: Node(node_index=5, volumetric_flow=10.0, temperature=280.0,
                gas_composition=NATURAL_GAS_gri30, node_type="demand"),
        10: Node(node_index=10, volumetric_flow=10.0, temperature=310.0,
                 gas_composition=NATURAL_GAS_gri30, node_type="demand"),
    }
    pipelines = {
        pid: Pipeline(pipeline_index=pid, inlet=nodes[u], outlet=nodes[v], diameter=0.5,
                      length=20_000, efficiency=0.95, roughness=1e-4)
        for pid, (u, v) in ((1, (1, 5)), (2, (5, 10)))
    }
    return Network(nodes=OrderedDict((n, nodes[n]) for n in node_order), pipelines=pipelines)


@pytest.mark.parametrize("formulation", ["pressure", "pressure_flow"])
def test_converged_solution_keeps_node_temperatures(formulation):
    # Previously the order (1, 10, 5) converged with the temperatures of nodes
    # 5 and 10 exchanged, and node 10's pressure off by about 1.4 kPa: equal
    # demands hid the misplaced data from the residual check.
    solved = {}
    for order in ((1, 5, 10), (1, 10, 5), (10, 5, 1)):
        network = _chain(order)
        network.simulation(tol=1e-6, max_iter=100, formulation=formulation)
        solved[order] = network
        assert network.nodes[5].temperature == 280.0
        assert network.nodes[10].temperature == 310.0
    reference = solved[(1, 5, 10)]
    for network in solved.values():
        for n in (1, 5, 10):
            assert network.nodes[n].pressure == pytest.approx(reference.nodes[n].pressure, rel=1e-12)
        for p in (1, 2):
            assert network.pipelines[p].flow_rate == pytest.approx(
                reference.pipelines[p].flow_rate, rel=1e-12)
