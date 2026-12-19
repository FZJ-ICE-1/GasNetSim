"""Networks with resistances and linear resistances (issue #9).

Both laws use the gas of the upstream node: Resistance
Q = c sign(d) sqrt(|d|) with d = p1^2 - p2^2 (smoothed at zero flow like the
pipe law), LinearResistance Q = c (p1 - p2), c = 1 / sqrt(SG T Z f) / R.
"""
import math
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.components.network import Network
from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import LinearResistance, Pipeline, Resistance, _LumpedResistance
from GasNetSim.simulation.convergence import nodal_balance_residual
from GasNetSim.simulation.formulations import PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

from test_jacobian import finite_difference_jacobian, frozen_properties  # noqa: F401

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
METHANE = {"methane": 1.0}
BLEND = {"methane": 0.8, "hydrogen": 0.2}


def node(i, kind="junction", p=None, q=0.0, gas=METHANE):
    return Node(node_index=i, pressure_pa=p, volumetric_flow=q, temperature=288.15,
                node_type=kind, flow_type="volumetric", gas_composition=gas)


def balance(network):
    return float(np.max(np.abs(nodal_balance_residual(network))))


# --- Laws of a single resistance --------------------------------------------------

@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
def test_equal_pressures_give_zero_flow_and_finite_derivatives(cls):
    a, b = node(1, p=50e5), node(2, p=50e5)
    resistance = cls(a, b, resistance=1e3)
    assert resistance.calc_flow_rate() == 0.0
    assert resistance.flow_rate == 0.0
    assert resistance.determine_flow_direction() == 0
    for is_inlet in (True, False):
        derivative = resistance.flow_rate_first_order_derivative(is_inlet)
        assert math.isfinite(derivative) and derivative > 0


@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
@pytest.mark.parametrize("p1, p2", [
    (50e5, 49e5), (49e5, 50e5),          # both directions
    (50e5, 50e5),                        # no flow
    (50e5, 50e5 - 0.002),                # inside the zero-flow smoothing
    (50e5, 50e5 - 0.02),
])
def test_derivatives_match_finite_differences(cls, p1, p2):
    a, b = node(1, p=p1), node(2, p=p2)
    resistance = cls(a, b, resistance=1e3)

    def flow(p_in, p_out):
        a.pressure, b.pressure = p_in, p_out
        return resistance.calc_flow_rate()

    h = 1e-5  # Pa; the smoothing curves on a scale of ~0.0025 Pa at 50 bar
    dq_dp1 = (flow(p1 + h, p2) - flow(p1 - h, p2)) / (2 * h)
    dq_dp2 = (flow(p1, p2 + h) - flow(p1, p2 - h)) / (2 * h)
    a.pressure, b.pressure = p1, p2
    # Convention of Network.jacobian_matrix: dQ/dp_inlet and -dQ/dp_outlet.
    assert resistance.flow_rate_first_order_derivative(True) == pytest.approx(dq_dp1, rel=1e-4)
    assert resistance.flow_rate_first_order_derivative(False) == pytest.approx(-dq_dp2, rel=1e-4)


def test_square_law_is_unchanged_away_from_zero_flow():
    a, b = node(1, p=50e5), node(2, p=45e5)
    resistance = Resistance(a, b, resistance=1e3)
    c = resistance.calculate_coefficient_for_iteration()
    assert resistance.calc_flow_rate() == pytest.approx(c * math.sqrt(50e5**2 - 45e5**2), rel=1e-12)
    # Reverse the element, keeping both gases at their evaluated pressures.
    reverse = Resistance(b, a, resistance=1e3)
    assert reverse.calc_flow_rate() == pytest.approx(-c * math.sqrt(50e5**2 - 45e5**2), rel=1e-12)


@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
@pytest.mark.parametrize("value", [0, -1.0, math.nan, math.inf, None, "1e3", True])
def test_invalid_resistance_is_refused(cls, value):
    with pytest.raises(ValueError, match="Resistance must be a positive number"):
        cls(node(1, p=50e5), node(2, p=49e5), resistance=value)


@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
def test_stable_flow_and_velocity(cls):
    resistance = cls(node(1, p=50e5), node(2, p=49e5), resistance=1e3)
    assert resistance.calculate_stable_flow_rate() == resistance.calc_flow_rate() == resistance.flow_rate > 0
    assert resistance.calc_flow_velocity() is None  # no cross-section


# --- Networks --------------------------------------------------------------------------

@pytest.mark.parametrize("formulation", [None, "pressure"])
def test_irish13_resistance_converges(formulation):
    network = gns.create_network_from_folder(EXAMPLES / "Irish13_resistance")
    network.simulation(formulation=formulation)
    assert network.last_solve_result.converged
    assert balance(network) < 1e-3
    for resistance in network.resistances.values():
        # The stored flow is that of the law at the solved pressures.
        assert resistance.flow_rate == pytest.approx(resistance.calc_flow_rate(), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("cls, value", [(LinearResistance, 1e5), (Resistance, 1e3)])
def test_single_resistance_matches_its_law(cls, value):
    nodes = {1: node(1, "reference", 50e5), 2: node(2, q=10.0)}
    element = cls(nodes[1], nodes[2], resistance=value)
    key = "linear_resistances" if cls is LinearResistance else "resistances"
    network = Network(nodes=nodes, **{key: {1: element}})
    network.simulation(tol=1e-8)
    c = element.calculate_coefficient_for_iteration()  # gas of the reference node
    p1, p2 = 50e5, nodes[2].pressure
    if cls is LinearResistance:
        assert p2 == pytest.approx(p1 - 10.0 / c, rel=1e-9)
    else:
        assert p2 == pytest.approx(math.sqrt(p1**2 - (10.0 / c) ** 2), rel=1e-9)
    assert element.flow_rate == pytest.approx(10.0, rel=1e-8)


def symmetric_network():
    """Two equal branches from the reference to equal demands, linked by a
    resistance that carries no flow."""
    nodes = {1: node(1, "reference", 50e5), 2: node(2, q=10.0), 3: node(3, q=10.0)}
    resistances = {1: Resistance(nodes[1], nodes[2], 1e3), 2: Resistance(nodes[1], nodes[3], 1e3),
                   3: Resistance(nodes[2], nodes[3], 1e3)}
    linear = {1: LinearResistance(nodes[2], nodes[3], 1e5)}
    return Network(nodes=nodes, resistances=resistances, linear_resistances=linear)


def test_idle_resistances_between_equal_pressures():
    network = symmetric_network()
    network.simulation(tol=1e-8)
    assert network.last_solve_result.converged
    assert network.nodes[2].pressure == pytest.approx(network.nodes[3].pressure, rel=1e-12)
    assert abs(network.resistances[3].flow_rate) < 1e-6
    assert abs(network.linear_resistances[1].flow_rate) < 1e-6
    assert balance(network) < 1e-8


@pytest.mark.parametrize("key, cls, value", [("resistances", Resistance, 1e3),
                                             ("linear_resistances", LinearResistance, 1e5)])
def test_reverse_flow_carries_the_upstream_gas(key, cls, value):
    # The resistance is defined against the flow: from the demand to the supply.
    nodes = {1: node(1, "reference", 50e5, gas=BLEND), 2: node(2, q=10.0, gas=METHANE)}
    element = cls(nodes[2], nodes[1], resistance=value)
    network = Network(nodes=nodes, **{key: {1: element}})
    network.simulation(tol=1e-8)
    assert element.flow_rate == pytest.approx(-10.0, rel=1e-8)
    assert element.gas_mixture is network.nodes[1].gas_mixture  # upstream: the supply
    np.testing.assert_allclose(network.nodes[2].gas_mixture.eos_composition,
                               network.nodes[1].gas_mixture.eos_composition, atol=1e-12)


def mixed_network():
    """A pipeline, both resistance types and a loop."""
    nodes = {1: node(1, "reference", 50e5), 2: node(2), 3: node(3, q=6.0), 4: node(4, q=4.0)}
    return Network(
        nodes=nodes,
        pipelines={1: Pipeline(1, nodes[1], nodes[2], 0.5, 20_000)},
        resistances={1: Resistance(nodes[2], nodes[3], 1e5), 2: Resistance(nodes[2], nodes[4], 2e5)},
        linear_resistances={1: LinearResistance(nodes[3], nodes[4], 1e5)},
    )


def test_mixed_network_converges():
    network = mixed_network()
    network.simulation(tol=1e-8)
    assert network.last_solve_result.converged
    assert balance(network) < 1e-8


def test_jacobian_is_the_derivative_of_the_residual(frozen_properties, monkeypatch):  # noqa: F811
    # Hold the resistance coefficients fixed, as frozen_properties holds the
    # pipe's friction factor and Z: they depend on the gas, not the unknowns.
    monkeypatch.setattr(_LumpedResistance, "calculate_coefficient_for_iteration",
                        lambda self: 0.8 / self.resistance)
    problem = PressureProblem(mixed_network(), run_composition_tracking=False)
    result = NewtonRaphsonSolver(underrelaxation_factor=2.0).solve(
        problem.residual, problem.jacobian, problem.initial_state(), tol=1e-8, max_iter=200
    )
    assert result.converged
    jacobian = np.array(problem.jacobian(result.x), dtype=float)
    reference = finite_difference_jacobian(problem, result.x)
    np.testing.assert_allclose(jacobian, reference, rtol=0, atol=1e-6 * np.max(np.abs(reference)))


def test_linear_resistances_are_refreshed_with_the_network():
    network = mixed_network()
    element = network.linear_resistances[1]
    element.flow_rate = -1.0
    network.update_resistance_parameters()
    assert element.gas_mixture is network.nodes[4].gas_mixture  # outlet is upstream now
    assert element.inlet is network.nodes[3] and element.outlet is network.nodes[4]


def test_network_sets_one_zero_flow_smoothing_for_pipes_and_resistances():
    network = mixed_network()
    deltas = [c.zero_flow_smoothing_pa2 for c in [*network.pipelines.values(), *network.resistances.values()]]
    assert deltas == pytest.approx([1e-9 * (50e5) ** 2] * 3, rel=1e-12)


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_square_law_numpy_pressures_match_float(dtype):
    # The difference of squared pressures fits in int64. Its square overflows.
    a, b = node(1, p=50e5), node(2, p=49e5)
    r = Resistance(a, b, 1e5)
    q = r.calc_flow_rate()
    slope = r.flow_rate_first_order_derivative()
    a.pressure, b.pressure = dtype(a.pressure), dtype(b.pressure)
    assert r.calc_flow_rate() == pytest.approx(q, rel=1e-12)
    assert r.flow_rate_first_order_derivative() == pytest.approx(slope, rel=1e-12)


@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
def test_unsigned_pressures_allow_reverse_flow(cls):
    a, b = node(1, p=49e5), node(2, p=50e5)
    r = cls(a, b, 1e5)
    expected = r.calc_flow_rate()
    a.pressure, b.pressure = np.uint64(a.pressure), np.uint64(b.pressure)
    assert r.determine_flow_direction() == -1
    assert r.calc_flow_rate() == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("cls", [Resistance, LinearResistance])
def test_standalone_reverse_flow_uses_upstream_without_network_refresh(cls):
    a = node(1, p=49e5, gas=METHANE)
    b = node(2, p=50e5, gas={"hydrogen": 1.0})
    forward = cls(b, a, 1e5)
    reverse = cls(a, b, 1e5)
    # A derivative can be requested before the first flow calculation.
    assert reverse.flow_rate_first_order_derivative() == pytest.approx(
        forward.flow_rate_first_order_derivative(is_inlet=False), rel=1e-12
    )
    assert reverse.calculate_stable_flow_rate() == pytest.approx(-forward.calc_flow_rate(), rel=1e-12)
    assert reverse.gas_mixture is b.gas_mixture
    assert reverse.calc_gas_mass_flow() == pytest.approx(-forward.calc_gas_mass_flow(), rel=1e-12)
    a.pressure = 51e5
    assert reverse.calc_flow_rate() > 0
    assert reverse.gas_mixture is a.gas_mixture


def test_linear_resistance_appears_in_dense_connection_matrix():
    a, b = node(10, "reference", 50e5), node(42, q=1.0)
    net = Network(nodes={42: b, 10: a}, linear_resistances={7: LinearResistance(a, b, 1e5)})
    np.testing.assert_array_equal(net.connection_matrix, [[0, 3], [3, 0]])


def test_explicit_pressure_flow_is_unsupported_for_resistances():
    net = gns.create_network_from_folder(EXAMPLES / "Irish13_resistance")
    with pytest.raises(NotImplementedError, match="Resistance"):
        net.simulation(formulation="pressure_flow")
