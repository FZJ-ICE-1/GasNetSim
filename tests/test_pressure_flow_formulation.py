"""PressureFlowProblem (nodal pressures + pipe flows) against PressureProblem."""
import copy
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.simulation.formulations import PressureFlowProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
IRISH13 = EXAMPLES / "Irish13"
MINIMAL_COMPRESSOR = EXAMPLES / "minimal_network_with_compressor"
IRISH13_SHORTPIPES = EXAMPLES / "Irish13_h2_injections"


@pytest.fixture(scope="module")
def irish13():
    return gns.create_network_from_folder(IRISH13)


def solve(network, formulation, underrelaxation_factor, tol=1e-7):
    net = copy.deepcopy(network)
    net.simulation(
        tol=tol,
        max_iter=100,
        formulation=formulation,
        solver=NewtonRaphsonSolver(underrelaxation_factor=underrelaxation_factor),
    )
    return net


def test_formulations_give_the_same_solution(irish13):
    a = solve(irish13, "pressure", 2.0)
    b = solve(irish13, "pressure_flow", 1.0)
    for i in a.nodes:
        assert b.nodes[i].pressure == pytest.approx(a.nodes[i].pressure, abs=1.0)  # Pa
    for i in a.pipelines:
        assert b.pipelines[i].flow_rate == pytest.approx(a.pipelines[i].flow_rate, abs=1e-4)


def test_pressure_flow_balances_every_node(irish13):
    net = solve(irish13, "pressure_flow", 1.0)
    assert net.last_solve_result.final_residual_max <= 1e-6
    inflow = {i: 0.0 for i in net.nodes}
    for p in net.pipelines.values():
        inflow[p.inlet_index] -= p.flow_rate
        inflow[p.outlet_index] += p.flow_rate
    for i, node in net.nodes.items():
        assert inflow[i] == pytest.approx(node.volumetric_flow, abs=1e-5)


def test_unknown_formulation_is_rejected(irish13):
    with pytest.raises(ValueError, match="Unknown formulation"):
        copy.deepcopy(irish13).simulation(formulation="loop")


def test_zero_flow_pipe_keeps_jacobian_regular(irish13):
    net = copy.deepcopy(irish13)
    problem = PressureFlowProblem(net, tracking_method="no_mixing")
    x = problem.initial_state()
    x[problem._n_j:] = 0.0  # every pipe at exactly zero flow
    assert np.isfinite(np.linalg.cond(problem.jacobian(x)))
    assert np.all(np.isfinite(problem.residual(x)))


def test_unpack_keeps_the_solved_flows(irish13):
    # At a loose tolerance the pipe law is satisfied only to within tol, so
    # flows recomputed from the pressures differ from the solved ones, which
    # are the ones that balance the nodes.
    net = copy.deepcopy(irish13)
    problem = PressureFlowProblem(net, tracking_method="simple_mixing")
    result = NewtonRaphsonSolver(underrelaxation_factor=1.0).solve(
        problem.residual, problem.jacobian, problem.initial_state(), tol=1e-3, max_iter=50
    )
    assert result.converged
    _, q = problem._split(result.x)
    problem.unpack(result.x)
    np.testing.assert_array_equal([p.flow_rate for p in problem._edges], q)
    for p in problem._edges:
        assert p.mass_flow_rate == pytest.approx(p.flow_rate * p.gas_mixture.standard_density)


def test_default_formulation_is_pressure_flow(irish13):
    default = solve(irish13, None, 2.0)
    explicit = solve(irish13, "pressure_flow", 2.0)
    assert default.last_solve_result.n_iter == explicit.last_solve_result.n_iter
    for i in default.nodes:
        assert default.nodes[i].pressure == explicit.nodes[i].pressure


def test_default_falls_back_to_pressure_where_unsupported():
    network = gns.create_network_from_folder(IRISH13_SHORTPIPES)
    assert PressureFlowProblem.unsupported_reason(network) is not None
    default = copy.deepcopy(network)
    default.simulation(tol=1e-4)
    nodal = copy.deepcopy(network)
    nodal.simulation(tol=1e-4, formulation="pressure")
    for i in default.nodes:
        assert default.nodes[i].pressure == nodal.nodes[i].pressure
    with pytest.raises(NotImplementedError, match="pipelines and compressors only"):
        copy.deepcopy(network).simulation(tol=1e-4, formulation="pressure_flow")


def test_default_uses_pressure_flow_with_compressors():
    network = gns.create_network_from_folder(MINIMAL_COMPRESSOR)
    assert PressureFlowProblem.unsupported_reason(network) is None
    default = copy.deepcopy(network)
    default.simulation(tol=1e-4)
    mixed = copy.deepcopy(network)
    mixed.simulation(tol=1e-4, formulation="pressure_flow")
    for i in default.nodes:
        assert default.nodes[i].pressure == mixed.nodes[i].pressure


def test_batch_tracking_uses_the_velocity_of_the_iterate(irish13):
    # Batches move with flow_velocity, which must follow the flows of each
    # iterate; it kept the initial guess's velocity, so batches in pipes 7 and
    # 11 reached the outlet within one step while the nodal solve left them at
    # the inlet.
    nets = {}
    for formulation in ("pressure", "pressure_flow"):
        net = copy.deepcopy(irish13)
        net.simulation(tol=1e-6, max_iter=100, tracking_method="batch_tracking",
                       formulation=formulation)
        nets[formulation] = net
    for i, pipe in nets["pressure"].pipelines.items():
        np.testing.assert_allclose(
            nets["pressure_flow"].pipelines[i].batch_location_history,
            pipe.batch_location_history, rtol=1e-3, atol=1e-6,
        )
