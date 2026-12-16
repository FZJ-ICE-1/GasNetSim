"""Zero-flow smoothing of the pipe law scales with the network's pressure level.

Q = c d / (d^2 + delta^2)^(1/4), d = p1^2 - p2^2 - S, with
delta = ZERO_FLOW_SMOOTHING_RELATIVE * p_ref^2. A fixed delta (formerly
1e9 Pa^2) corresponded to ~70 Pa at 70 bar but ~5 kPa at 1 bar, so a 25 mbar
distribution grid violated the exact pipe law by about two thirds of its
total demand.
"""
import copy
import math

import numpy as np
import pytest
from scipy.constants import bar

from GasNetSim import Network, Node, Pipeline
from GasNetSim.components.gas_mixture.typical_mixture_composition import NATURAL_GAS_gri30
from GasNetSim.components.pipeline import ZERO_FLOW_SMOOTHING_RELATIVE, zero_flow_smoothing_pa2
from GasNetSim.simulation.formulations import PressureFlowProblem, PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

LOW_PRESSURE = 101325.0 + 2500.0  # 25 mbar gauge


def grid(p_ref, demand, n=4, spacing=150.0, diameter=0.15, dead_ends=True):
    """n x n meshed grid fed at a corner; optionally two idle zero-demand dead ends."""
    nodes, pipes = {}, {}

    def node_id(i, j):
        return i * n + j + 1

    for i in range(n):
        for j in range(n):
            k = node_id(i, j)
            reference = k == 1
            nodes[k] = Node(node_index=k, pressure_pa=p_ref if reference else None,
                            volumetric_flow=None if reference else demand, temperature=288.15,
                            gas_composition=NATURAL_GAS_gri30,
                            node_type="reference" if reference else "demand")

    def add_pipe(u, v):
        pid = len(pipes) + 1
        pipes[pid] = Pipeline(pipeline_index=pid, inlet=nodes[u], outlet=nodes[v],
                              diameter=diameter, length=spacing, efficiency=1.0, roughness=1e-5)

    for i in range(n):
        for j in range(n):
            if j + 1 < n:
                add_pipe(node_id(i, j), node_id(i, j + 1))
            if i + 1 < n:
                add_pipe(node_id(i, j), node_id(i + 1, j))
    if dead_ends:
        for leaf, parent in ((n * n + 1, node_id(n - 1, n - 1)), (n * n + 2, node_id(0, n - 1))):
            nodes[leaf] = Node(node_index=leaf, volumetric_flow=0.0, temperature=288.15,
                               gas_composition=NATURAL_GAS_gri30, node_type="demand")
            add_pipe(parent, leaf)
    return Network(nodes=nodes, pipelines=pipes)


def exact_law_violation(network):
    """Largest nodal imbalance with the exact law c sign(d) sqrt|d| [sm3/s]."""
    inflow = {k: 0.0 for k in network.nodes}
    for pipe in network.pipelines.values():
        d = pipe.inlet.pressure**2 - pipe.outlet.pressure**2 - pipe.calc_pipe_slope_correction()
        q = pipe.calculate_coefficient_for_iteration() * pipe.conversion_factor
        q *= math.copysign(math.sqrt(abs(d)), d)
        inflow[pipe.inlet_index] -= q
        inflow[pipe.outlet_index] += q
    return max(abs(node.volumetric_flow - inflow[k])
               for k, node in network.nodes.items() if k not in network.reference_nodes)


def test_network_sets_smoothing_from_reference_pressure():
    network = grid(70 * bar, 5.0)
    expected = ZERO_FLOW_SMOOTHING_RELATIVE * (70 * bar) ** 2
    assert all(p.zero_flow_smoothing() == pytest.approx(expected) for p in network.pipelines.values())
    # Re-applied at the start of a solve, e.g. after the reference pressure changed.
    network.nodes[1].pressure = 60 * bar
    PressureProblem(network)
    assert network.pipelines[1].zero_flow_smoothing() == pytest.approx(zero_flow_smoothing_pa2(60 * bar))


def test_relative_smoothing_error_does_not_depend_on_pressure_level():
    def flow_ratio(p_bar, dp_in_bands):
        inlet = Node(node_index=1, pressure_pa=p_bar * bar)
        outlet = Node(node_index=2, pressure_pa=p_bar * bar)
        pipe = Pipeline(1, inlet, outlet, diameter=0.5, length=10e3)
        delta = pipe.zero_flow_smoothing()
        outlet.pressure = inlet.pressure - dp_in_bands * delta / (2 * inlet.pressure)
        d = inlet.pressure**2 - outlet.pressure**2
        return d / (d**2 + delta**2) ** 0.25 / math.sqrt(d)  # smoothed / exact

    for bands in (0.5, 1.0, 10.0):
        assert flow_ratio(70.0, bands) == pytest.approx(flow_ratio(1.025, bands), rel=1e-6)
    assert flow_ratio(70.0, 1e3) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("formulation", ["pressure", "pressure_flow"])
@pytest.mark.parametrize("p_ref, demand", [(LOW_PRESSURE, 2e-3), (4 * bar, 0.2), (70 * bar, 5.0)])
def test_solution_satisfies_exact_pipe_law_at_any_pressure_level(formulation, p_ref, demand):
    network = grid(p_ref, demand, spacing=150.0 if p_ref < 10 * bar else 5000.0,
                   diameter=0.15 if p_ref < 10 * bar else 0.5)
    total = demand * 15
    network.simulation(tol=1e-8 * total, max_iter=200, formulation=formulation)
    # Formerly 66 % (25 mbar), 4.6 % (4 bar) and 0.3 % (70 bar) of the demand.
    assert exact_law_violation(network) < 1e-4 * total


@pytest.fixture
def frozen_properties(monkeypatch):
    monkeypatch.setattr(Pipeline, "calculate_pipe_friction_factor", lambda self: 0.012)
    monkeypatch.setattr(Pipeline, "calc_average_compressibility", lambda self, gas_mixture=None: 0.98)


@pytest.mark.parametrize("formulation", [PressureProblem, PressureFlowProblem])
def test_jacobian_matches_residual_on_low_pressure_grid(frozen_properties, formulation):
    problem = formulation(grid(LOW_PRESSURE, 2e-3, dead_ends=False), run_composition_tracking=False)
    result = NewtonRaphsonSolver(underrelaxation_factor=2.0).solve(
        problem.residual, problem.jacobian, problem.initial_state(), tol=1e-12, max_iter=200
    )
    assert result.converged
    x = result.x
    jacobian = np.array(problem.jacobian(x), dtype=float)
    # Central differences with a step (1e-5 Pa) well below the smallest pipe
    # pressure drop of the symmetric grid (~0.02 Pa); 1e-3 Pa is too coarse.
    columns = []
    for k in range(x.size):
        h = 1e-10 * max(abs(x[k]), 1e-3)
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        columns.append((problem.residual(xp) - problem.residual(xm)) / (2 * h))
    reference = np.column_stack(columns)
    np.testing.assert_allclose(jacobian, reference, rtol=0, atol=1e-5 * np.max(np.abs(reference)))
