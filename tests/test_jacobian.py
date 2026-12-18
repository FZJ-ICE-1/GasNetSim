"""The formulations' Jacobians against finite differences of their residuals.

Problem.jacobian returns dF/dx. The analytic Jacobians hold the friction factor,
the compressibility factor and the gas composition fixed within an iteration
(a modified Newton method), so they are compared with finite differences of a
residual in which those quantities are constant: friction factor and Z are
patched to constants and composition tracking is off. Then the only remaining
dependence on x is the pipe law, the slope correction and the nodal balance,
which the Jacobian must reproduce exactly.
"""
import copy
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.components.pipeline import Pipeline
from GasNetSim.simulation.formulations import PressureFlowProblem, PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

IRISH13 = Path(__file__).resolve().parents[1] / "examples" / "Irish13"


@pytest.fixture(scope="module")
def irish13():
    return gns.create_network_from_folder(IRISH13)


@pytest.fixture
def frozen_properties(monkeypatch):
    monkeypatch.setattr(Pipeline, "calculate_pipe_friction_factor", lambda self: 0.012)
    monkeypatch.setattr(
        Pipeline, "calc_average_compressibility", lambda self, gas_mixture=None: 0.9
    )


def finite_difference_jacobian(problem, x, rel_step=1e-8):
    # Central differences, step about 0.05 Pa at 70 bar. The networks used
    # have no idle pipes: an idle pipe's law curves on the scale of the
    # zero-flow regularisation (delta / (2 p), ~0.0035 Pa at 70 bar), which
    # test_low_flow_regularisation checks on a single pipe.
    columns = []
    for k in range(x.size):
        h = rel_step * max(abs(x[k]), 1e-3)
        xp, xm = x.copy(), x.copy()
        xp[k] += h
        xm[k] -= h
        columns.append((problem.residual(xp) - problem.residual(xm)) / (2 * h))
    return np.column_stack(columns)


@pytest.mark.parametrize("formulation", [PressureProblem, PressureFlowProblem])
def test_jacobian_is_the_derivative_of_the_residual(irish13, frozen_properties, formulation):
    # Evaluated at the solution: PressureFlowProblem holds its pipe-row weights
    # fixed, and the term that omits multiplies the pipe-law residual.
    problem = formulation(copy.deepcopy(irish13), run_composition_tracking=False)
    # Damped (the library default): the undamped nodal Newton step overshoots
    # from the initial guess. Only the point reached matters here.
    result = NewtonRaphsonSolver(underrelaxation_factor=2.0).solve(
        problem.residual, problem.jacobian, problem.initial_state(), tol=1e-8, max_iter=200
    )
    assert result.converged
    jacobian = np.array(problem.jacobian(result.x), dtype=float)
    reference = finite_difference_jacobian(problem, result.x)
    np.testing.assert_allclose(
        jacobian, reference, rtol=0, atol=1e-6 * np.max(np.abs(reference))
    )
