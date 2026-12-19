"""Compressors in the steady-state solve.

A compressor holds p_outlet = r * p_inlet; its flow follows from the nodal
balances. Both formulations build the ratio into their unknowns (see
GasNetSim.simulation.formulations.compressor_groups), so it holds exactly, and
PressureFlowProblem solves the compressor flows as unknowns. These tests cover
series compressors, branches on both sides, sparse node ids, a compressor
linked to a fixed-pressure node, reverse flow, the Jacobians, and networks
whose compressors make the flows undetermined.
"""
import copy
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import bar

import GasNetSim as gns
from GasNetSim.components.compressor import Compressor, ReverseFlowError
from GasNetSim.components.gas_mixture.typical_mixture_composition import NATURAL_GAS_gri30
from GasNetSim.components.network import Network
from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import Pipeline
from GasNetSim.components.utils.initialization_strategies import (
    resistance_weighted_initialization,
)
from GasNetSim.simulation.convergence import nodal_balance_residual
from GasNetSim.simulation.formulations import PressureFlowProblem, PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

from test_jacobian import finite_difference_jacobian, frozen_properties  # noqa: F401

MINIMAL_COMPRESSOR = (
    Path(__file__).resolve().parents[1] / "examples" / "minimal_network_with_compressor"
)
FORMULATIONS = ("pressure", "pressure_flow")


def node(i, kind="junction", p=None, q=0.0):
    return Node(node_index=i, pressure_pa=p, volumetric_flow=q, temperature=288.15,
                altitude=0, node_type=kind, flow_type="volumetric",
                gas_composition=NATURAL_GAS_gri30)


def series(ids=(1, 2, 3, 4, 5), ratios=(1.2, 1.15)):
    """reference - pipe - C1 - C2 - pipe - demand: the middle node is reached
    only through compressors."""
    a, b, c, d, e = ids
    nodes = {a: node(a, "reference", 50 * bar), b: node(b), c: node(c), d: node(d),
             e: node(e, "demand", q=20.0)}
    pipes = {1: Pipeline(1, nodes[a], nodes[b], 0.5, 50_000),
             2: Pipeline(2, nodes[d], nodes[e], 0.5, 80_000)}
    compressors = {1: Compressor(1, nodes[b], nodes[c], compression_ratio=ratios[0]),
                   2: Compressor(2, nodes[c], nodes[d], compression_ratio=ratios[1])}
    return Network(nodes=nodes, pipelines=pipes, compressors=compressors)


def branched():
    """Demands on both sides of the compressor, and two pipes after it."""
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2), 3: node(3),
             4: node(4, "demand", q=8.0), 5: node(5, "demand", q=6.0),
             6: node(6, "demand", q=4.0)}
    pipes = {1: Pipeline(1, nodes[1], nodes[2], 0.5, 40_000),
             2: Pipeline(2, nodes[3], nodes[4], 0.4, 60_000),
             3: Pipeline(3, nodes[3], nodes[5], 0.4, 30_000),
             4: Pipeline(4, nodes[2], nodes[6], 0.3, 20_000)}
    return Network(nodes=nodes, pipelines=pipes,
                   compressors={7: Compressor(7, nodes[2], nodes[3], compression_ratio=1.25)})


def outlet_reference():
    """A compressor that discharges into the fixed-pressure node, so its
    inlet pressure is fixed too (p_reference / r)."""
    nodes = {1: node(1, q=-20.0), 2: node(2), 3: node(3, "reference", 60 * bar),
             4: node(4, "demand", q=15.0)}
    pipes = {1: Pipeline(1, nodes[1], nodes[2], 0.5, 50_000),
             2: Pipeline(2, nodes[3], nodes[4], 0.5, 50_000)}
    return Network(nodes=nodes, pipelines=pipes,
                   compressors={1: Compressor(1, nodes[2], nodes[3], compression_ratio=1.2)})


NETWORKS = {
    "example": lambda: gns.create_network_from_folder(MINIMAL_COMPRESSOR),
    "series": series,
    "sparse_ids": lambda: series(ids=(10, 25, 7, 42, 3)),
    "branched": branched,
    "outlet_reference": outlet_reference,
}


def solve(network, formulation, tol=1e-7, **kwargs):
    net = copy.deepcopy(network)
    net.simulation(tol=tol, max_iter=100, formulation=formulation, **kwargs)
    return net


def ratio_error(net):
    return max(
        abs(net.nodes[c.outlet_index].pressure
            - c.compression_ratio * net.nodes[c.inlet_index].pressure)
        / net.nodes[c.outlet_index].pressure
        for c in net.compressors.values()
    )


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_ratio_and_balances_hold(name, formulation):
    net = solve(NETWORKS[name](), formulation)
    assert ratio_error(net) < 1e-14
    assert np.max(np.abs(nodal_balance_residual(net))) < 1e-7
    for c in net.compressors.values():
        assert c.flow_rate > 0
        assert c.mass_flow_rate == pytest.approx(
            c.flow_rate * c.gas_mixture.standard_density, rel=1e-12
        )


@pytest.mark.parametrize("name", NETWORKS)
def test_formulations_give_the_same_solution(name):
    a, b = (solve(NETWORKS[name](), f) for f in FORMULATIONS)
    for i in a.nodes:
        assert a.nodes[i].pressure == pytest.approx(b.nodes[i].pressure, rel=1e-9)
    for k in a.compressors:
        assert a.compressors[k].flow_rate == pytest.approx(b.compressors[k].flow_rate, abs=1e-6)


def test_series_flows_and_pressures():
    # Nothing leaves between the supply and the demand: every connection
    # carries the demand, and each compressor multiplies its inlet pressure.
    net = solve(series(), "pressure_flow")
    for c in net.compressors.values():
        assert c.flow_rate == pytest.approx(20.0, abs=1e-6)
    p = {i: n.pressure for i, n in net.nodes.items()}
    assert p[3] == pytest.approx(1.2 * p[2], rel=1e-14)
    assert p[4] == pytest.approx(1.15 * p[3], rel=1e-14)
    assert p[1] > p[2] and p[4] > p[5]


def test_sparse_ids_match_sequential_ids():
    a = solve(series(), "pressure_flow")
    b = solve(series(ids=(10, 25, 7, 42, 3)), "pressure_flow")
    for i, j in zip((1, 2, 3, 4, 5), (10, 25, 7, 42, 3)):
        assert a.nodes[i].pressure == pytest.approx(b.nodes[j].pressure, rel=1e-12)


def test_branched_compressor_flow_is_the_downstream_demand():
    net = solve(branched(), "pressure_flow")
    assert net.compressors[7].flow_rate == pytest.approx(8.0 + 6.0, abs=1e-6)


def test_compressor_into_fixed_pressure_node():
    net = solve(outlet_reference(), "pressure_flow")
    assert net.nodes[2].pressure == pytest.approx(60 * bar / 1.2, rel=1e-14)
    assert net.compressors[1].flow_rate == pytest.approx(20.0, abs=1e-6)
    # The reference node takes up the difference between supply and demand:
    # it receives 20 sm3/s and passes on 15 (positive: withdrawal).
    assert net.nodes[3].volumetric_flow == pytest.approx(20.0 - 15.0, abs=1e-6)


def test_staggered_strategy_with_compressors():
    direct = solve(branched(), None)
    staggered = copy.deepcopy(branched())
    staggered.simulation(tol=1e-7, coupling_strategy="staggered")
    for i in direct.nodes:
        assert staggered.nodes[i].pressure == pytest.approx(direct.nodes[i].pressure, rel=1e-9)


def test_default_formulation_handles_compressors():
    assert PressureFlowProblem.unsupported_reason(series()) is None


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_reverse_flow_is_rejected(formulation):
    # Supply only downstream of the compressor: gas would have to pass it
    # backwards to reach the fixed-pressure node.
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2), 3: node(3),
             4: node(4, q=-20.0)}
    pipes = {1: Pipeline(1, nodes[1], nodes[2], 0.5, 50_000),
             2: Pipeline(2, nodes[3], nodes[4], 0.5, 50_000)}
    net = Network(nodes=nodes, pipelines=pipes,
                  compressors={1: Compressor(1, nodes[2], nodes[3], compression_ratio=1.2)})
    with pytest.raises(ReverseFlowError, match="compressor 1"):
        net.simulation(tol=1e-7, formulation=formulation)
    assert issubclass(ReverseFlowError, RuntimeError)  # a failed time step


@pytest.mark.parametrize("formulation", [PressureProblem, PressureFlowProblem])
@pytest.mark.parametrize("name", ["series", "outlet_reference"])
def test_jacobian_is_the_derivative_of_the_residual(frozen_properties, formulation, name):  # noqa: F811
    problem = formulation(NETWORKS[name](), run_composition_tracking=False)
    result = NewtonRaphsonSolver(underrelaxation_factor=2.0).solve(
        problem.residual, problem.jacobian, problem.initial_state(), tol=1e-8, max_iter=200
    )
    assert result.converged
    jacobian = np.array(problem.jacobian(result.x), dtype=float)
    reference = finite_difference_jacobian(problem, result.x)
    np.testing.assert_allclose(
        jacobian, reference, rtol=0, atol=1e-6 * np.max(np.abs(reference))
    )


def test_unknowns_match_equations():
    # Junctions 2, 3, 4 and 5 share one pressure anchor for 2-3-4; the two
    # compressor flows take the place of the two eliminated pressures.
    problem = PressureFlowProblem(series(), run_composition_tracking=False)
    x0 = problem.initial_state()
    assert problem.jacobian(x0).shape == (4 + 2, 2 + 4)
    nodal = PressureProblem(series(), run_composition_tracking=False)
    assert nodal.jacobian(nodal.initial_state()).shape == (2, 2)


def test_initialization_crosses_compressors():
    net = series()
    p = resistance_weighted_initialization(net)
    index = net.node_id_to_simulation_node_index
    assert all(v is not None for v in p)
    assert p[index(3)] == pytest.approx(1.2 * p[index(2)])
    assert p[index(4)] == pytest.approx(1.15 * p[index(3)])


def test_initialization_reports_unreachable_nodes():
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2, "demand", q=1.0),
             3: node(3), 4: node(4)}
    pipes = {1: Pipeline(1, nodes[1], nodes[2], 0.5, 1_000),
             2: Pipeline(2, nodes[3], nodes[4], 0.5, 1_000)}
    with pytest.raises(ValueError, match=r"node\(s\) \[3, 4\]"):
        resistance_weighted_initialization(Network(nodes=nodes, pipelines=pipes))


def test_update_compressor_parameters_keeps_pressures():
    net = series()
    for i, n in net.nodes.items():
        n.pressure = 40 * bar + i
    before = {i: n.pressure for i, n in net.nodes.items()}
    net.update_compressor_parameters()
    assert {i: n.pressure for i, n in net.nodes.items()} == before


def _undetermined(kind):
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2), 3: node(3),
             4: node(4, "demand", q=5.0)}
    pipes = {1: Pipeline(1, nodes[1], nodes[2], 0.5, 10_000),
             2: Pipeline(2, nodes[3], nodes[4], 0.5, 10_000)}
    compressors = {1: Compressor(1, nodes[2], nodes[3], compression_ratio=1.2)}
    if kind == "parallel":
        compressors[2] = Compressor(2, nodes[2], nodes[3], compression_ratio=1.2)
    elif kind == "two_fixed":
        nodes[3] = node(3, "reference", 60 * bar)
        pipes[2] = Pipeline(2, nodes[3], nodes[4], 0.5, 10_000)
        compressors = {1: Compressor(1, nodes[2], nodes[3], compression_ratio=1.2),
                       2: Compressor(2, nodes[1], nodes[2], compression_ratio=1.0)}
    elif kind == "zero_ratio":
        compressors[1].compression_ratio = 0.0
    return Network(nodes=nodes, pipelines=pipes, compressors=compressors)


@pytest.mark.parametrize("kind, message", [
    ("parallel", "run in parallel"),
    ("two_fixed", "linked only by compressors"),
    ("zero_ratio", "positive number"),
])
@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_undetermined_compressor_networks_are_refused(kind, message, formulation):
    with pytest.raises(ValueError, match=message):
        _undetermined(kind).simulation(tol=1e-7, formulation=formulation)


@pytest.mark.parametrize("formulation", FORMULATIONS)
def test_equal_initial_pressures_preserve_downstream_reference(formulation):
    # The input pressure at 2 is already the correct warm start. With equal
    # pressures across the pipe the outlet reference supplies no flow.
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2, "demand", 60 * bar, q=10.0),
             3: node(3, "reference", 60 * bar)}
    net = Network(nodes=nodes, pipelines={1: Pipeline(1, nodes[2], nodes[3], 0.5, 50_000)},
                  compressors={1: Compressor(1, nodes[1], nodes[2], compression_ratio=1.2)})
    net = solve(net, formulation)
    assert net.nodes[3].pressure == 60 * bar
    assert net.pipelines[1].flow_rate == pytest.approx(0.0, abs=1e-7)
    assert net.compressors[1].flow_rate == pytest.approx(10.0, abs=1e-7)


@pytest.mark.parametrize("formulation, strategy", [
    ("pressure", "direct"), ("pressure_flow", "direct"), ("pressure", "staggered"),
])
@pytest.mark.parametrize("idle_branch", [False, True])
def test_compressor_with_no_free_pressures(formulation, strategy, idle_branch):
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2, "demand", q=10.0)}
    pipes = None
    if idle_branch:
        nodes[3] = node(3)
        pipes = {1: Pipeline(1, nodes[2], nodes[3], 0.5, 5000)}
    net = Network(nodes=nodes, pipelines=pipes,
                  compressors={1: Compressor(1, nodes[1], nodes[2], compression_ratio=1.2)})
    net = solve(net, formulation, coupling_strategy=strategy)
    assert net.nodes[2].pressure == 60 * bar
    assert net.compressors[1].flow_rate == pytest.approx(10.0, abs=1e-7)
    assert net.nodes[1].volumetric_flow == pytest.approx(-10.0, abs=1e-7)
    if idle_branch:
        assert net.pipelines[1].flow_rate == pytest.approx(0.0, abs=1e-7)


def test_no_free_pressures_still_checks_reverse_flow():
    nodes = {1: node(1, "reference", 50 * bar), 2: node(2, q=-10.0)}
    net = Network(nodes=nodes,
                  compressors={1: Compressor(1, nodes[1], nodes[2], compression_ratio=1.2)})
    with pytest.raises(ReverseFlowError, match="compressor 1"):
        solve(net, "pressure")
