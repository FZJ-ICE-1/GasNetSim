"""Gas mixtures are recomputed only where the nodal state has moved beyond the
given limits (Network.update_node_parameters)."""
import copy
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.components.gas_mixture.gas_mixture import (
    calculate_gas_mixture,
    properties_are_current,
)
HYDROGEN_INDEX = 14  # GERG-2008 component index of hydrogen

IRISH13_H2 = Path(__file__).resolve().parents[1] / "examples" / "Irish13_h2_injections"


@pytest.fixture(scope="module")
def solved():
    net = gns.create_network_from_folder(IRISH13_H2)
    net.simulation(tol=1e-6, tracking_method="simple_mixing")
    return net


def update(net, **limits):
    ids = [net.simulation_node_index_to_node_id(i) for i in range(len(net.nodes))]
    pressure = [net.nodes[i].pressure for i in ids]
    flow = [net.nodes[i].volumetric_flow for i in ids]
    net.update_node_parameters(pressure=pressure, flow=flow, temperature=None, **limits)


def test_unchanged_state_keeps_the_mixture(solved):
    net = copy.deepcopy(solved)
    before = {i: n.gas_mixture for i, n in net.nodes.items()}
    update(net)
    assert all(net.nodes[i].gas_mixture is before[i] for i in net.nodes)


def test_change_beyond_the_limit_rebuilds(solved):
    net = copy.deepcopy(solved)
    node = net.nodes[12]
    old = node.gas_mixture
    changed = old.eos_composition.copy()
    changed[HYDROGEN_INDEX] += 1e-6
    changed /= changed.sum()
    old.eos_composition = changed
    update(net, composition_atol=1e-8)
    assert node.gas_mixture is not old
    np.testing.assert_allclose(node.gas_mixture.evaluated_state[2], changed)


def test_change_within_the_limit_keeps_a_consistent_mixture(solved):
    net = copy.deepcopy(solved)
    node = net.nodes[12]
    old = node.gas_mixture
    evaluated = old.evaluated_state[2].copy()
    nudged = evaluated.copy()
    nudged[HYDROGEN_INDEX] += 1e-12
    old.eos_composition = nudged
    update(net, composition_atol=1e-10)
    assert node.gas_mixture is old
    # The composition is reset to the one the properties were computed at.
    np.testing.assert_array_equal(node.gas_mixture.eos_composition, evaluated)


def test_mixture_without_recorded_state_is_never_current():
    gm = calculate_gas_mixture(pressure=50e5, temperature=288.15,
                               composition={"methane": 0.9, "hydrogen": 0.1})
    assert properties_are_current(gm, 50e5, 288.15, gm.eos_composition)
    gm.evaluated_state = None
    assert not properties_are_current(gm, 50e5, 288.15, gm.eos_composition)
