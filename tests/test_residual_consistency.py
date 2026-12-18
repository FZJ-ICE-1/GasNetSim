"""The residual is a function of the unknowns, and solvers agree on its root.

A nonlinear solver needs F(x) to depend on x only. Every evaluation therefore
builds the state at x from the start of the time step (composition, friction
factor, flow direction and demands settled at x); evaluating another state in
between must not change F(x). The batch state at the start of the step is the
same for every evaluation.
"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.simulation.formulations import PressureFlowProblem, PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver, ScipySolver

sys.path.insert(0, str(Path(__file__).parent))
from test_composition_tracking_physics import _pipe, _prepare, _write_network  # noqa: E402

IRISH13 = Path(__file__).resolve().parents[1] / "examples" / "Irish13"


def _energy_node(index, *, pressure=None, mw=None, composition="{'methane': 1.0}",
                 node_type="energy", lon=6.0):
    flow_type = "" if node_type == "reference" else "energy"
    return (
        f"N{index};{index};{'' if pressure is None else pressure};;"
        f"{'' if mw is None else mw};0;288.15;{composition};{node_type};{flow_type};"
        f"{lon};51.0;DEA1A;DE"
    )


@pytest.fixture(scope="module")
def two_supply_energy_network():
    """Methane and a methane/hydrogen mix meet at a junction that feeds an
    energy demand, whose volume flow depends on the delivered gas."""
    with tempfile.TemporaryDirectory() as tmp:
        files = _write_network(
            Path(tmp),
            nodes=[
                _energy_node(1, pressure=5e6, node_type="reference", lon=6.0),
                _energy_node(2, pressure=5e6, node_type="reference", lon=6.1,
                             composition="{'methane': 0.5, 'hydrogen': 0.5}"),
                _energy_node(3, mw=0.0, lon=6.2),
                _energy_node(4, mw=1500.0, lon=6.3),
            ],
            pipes=[_pipe(1, 1, 3), _pipe(2, 2, 3), _pipe(3, 3, 4)],
        )
        yield _prepare(gns.create_network_from_files(files))


@pytest.mark.parametrize("formulation", [PressureProblem, PressureFlowProblem])
@pytest.mark.parametrize("tracking_method", ["simple_mixing", "batch_tracking", "no_mixing"])
def test_residual_does_not_depend_on_previous_evaluations(
    two_supply_energy_network, formulation, tracking_method
):
    problem = formulation(copy.deepcopy(two_supply_energy_network),
                          tracking_method=tracking_method)
    x = problem.initial_state()
    rng = np.random.default_rng(0)
    first = problem.residual(x).copy()
    for _ in range(3):
        problem.residual(x * (1 + 0.03 * rng.standard_normal(x.size)))
        # Equal to the tolerance of the flow-friction fixed point
        # (calculate_stable_flow_rate, relative 1e-12), which may settle on a
        # different last bit from a different starting flow. Before the
        # residual was a function of x, it differed by up to 8.9 sm3/s.
        np.testing.assert_allclose(problem.residual(x), first, rtol=1e-12, atol=0)


@pytest.fixture(scope="module")
def irish13():
    return gns.create_network_from_folder(IRISH13)


def _pressures(network, formulation, solver, tol):
    net = copy.deepcopy(network)
    net.simulation(tol=tol, max_iter=300, formulation=formulation, solver=solver)
    return np.array([node.pressure for node in net.nodes.values()])


@pytest.mark.parametrize("formulation", ["pressure", "pressure_flow"])
@pytest.mark.parametrize("method", ["hybr", "lm"])
def test_scipy_and_newton_reach_the_same_solution(irish13, formulation, method):
    tol = 1e-7  # sm3/s; with dF/dp ~ 1e-4 sm3/s/Pa a pressure error below 1e-2 Pa
    newton = _pressures(irish13, formulation, NewtonRaphsonSolver(), tol)
    scipy = _pressures(irish13, formulation, ScipySolver(method=method), tol)
    np.testing.assert_allclose(scipy, newton, rtol=0, atol=1e-2)
