"""Solver success must agree with the actual equation and returned network."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import OptimizeWarning

from GasNetSim.simulation.solvers import ScipySolver, SolveResult
from GasNetSim.simulation.strategies import DirectStrategy


def _solve_direct(problem, solver):
    return DirectStrategy(problem=problem, solver=solver).solve(
        problem.network, max_iter=10, tol=1e-6,
        underrelaxation_factor=2.0, use_cuda=False, sparse_matrix=False,
        tracking_method="no_mixing", time_step=3600,
    )


def test_scipy_success_flag_does_not_decide_convergence():
    # scipy's "lm" reports success at x0 for a constant residual (its relative
    # step criterion is met); ScipySolver judges by max|F| <= tol instead.
    class ConstantProblem:
        network = SimpleNamespace(connections={})

        def initial_state(self):
            return np.array([0.0])

        def residual(self, x):
            return np.array([1.0])

        def jacobian(self, x):
            return np.array([[0.0]])

        def unpack(self, x):
            raise AssertionError("An unsolved state must not be unpacked")

    problem = ConstantProblem()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="not converged"):
            _solve_direct(problem, ScipySolver(method="lm"))
    assert not any(
        isinstance(w.message, OptimizeWarning) and "Unknown solver options" in str(w.message)
        for w in caught
    )


def test_solver_success_with_nonzero_residual_is_rejected():
    class ConstantProblem:
        network = SimpleNamespace(connections={})

        def initial_state(self):
            return np.array([0.0])

        def residual(self, x):
            return np.array([1.0])

        def jacobian(self, x):
            return np.array([[0.0]])

        def unpack(self, x):
            raise AssertionError("An unsolved state must not be unpacked")

    class OverconfidentSolver:
        def solve(self, **kwargs):
            return SolveResult(kwargs["x0"], True, 0, "success")

    with pytest.raises(RuntimeError, match="Solver reported convergence with residual"):
        _solve_direct(ConstantProblem(), OverconfidentSolver())


def test_returned_state_is_checked_after_unpack():
    class ChangedOnUnpack:
        network = SimpleNamespace(connections={})

        def initial_state(self):
            return np.array([0.0])

        def residual(self, x):
            return np.array([0.0])

        def jacobian(self, x):
            return np.array([[1.0]])

        def unpack(self, x):
            self.network.returned_residual = 1e-3

        def final_residual(self):
            return np.array([self.network.returned_residual])

    class SuccessfulSolver:
        def solve(self, **kwargs):
            return SolveResult(kwargs["x0"], True, 0, "success")

    with pytest.raises(RuntimeError, match="Returned network has residual"):
        _solve_direct(ChangedOnUnpack(), SuccessfulSolver())


def test_nonpositive_pressure_root_is_rejected():
    # The pipe laws contain only squared pressures, so a field with negative
    # entries can satisfy them. Such a root must not be accepted (or become a
    # time-series warm start: GERG-2008 fails at a negative pressure).
    class NegativeRoot:
        network = SimpleNamespace(
            connections={},
            nodes={1: SimpleNamespace(pressure=50e5), 2: SimpleNamespace(pressure=-2e5)},
        )

        def initial_state(self):
            return np.array([0.0])

        def residual(self, x):
            return np.array([0.0])

        def jacobian(self, x):
            return np.array([[1.0]])

        def unpack(self, x):
            pass

        def final_residual(self):
            return np.array([0.0])

    class SuccessfulSolver:
        def solve(self, **kwargs):
            return SolveResult(kwargs["x0"], True, 0, "success")

    with pytest.raises(RuntimeError, match="non-positive absolute pressure at 1 node"):
        _solve_direct(NegativeRoot(), SuccessfulSolver())


def test_mixing_balance_is_checked_after_a_composition_solve():
    # With instantaneous mixing each node must hold the flow-weighted mix of its
    # inflows. A solve that mixes correctly records a negligible residual; a
    # composition that does not belong to the flows is detected.
    import copy
    from pathlib import Path

    import GasNetSim as gns
    from GasNetSim.simulation.convergence import MIXING_TOLERANCE, max_mixing_residual

    folder = Path(__file__).resolve().parents[1] / "examples" / "Irish13_h2_injections"
    network = gns.create_network_from_folder(folder)
    network.simulation(tol=1e-6, max_iter=100, tracking_method="simple_mixing")
    assert network.last_solve_result.mixing_residual_max <= MIXING_TOLERANCE

    broken = copy.deepcopy(network)
    junction = next(
        i for i, n in broken.nodes.items()
        if i not in broken.reference_nodes and (n.volumetric_flow or 0.0) >= 0.0
        and any(c.outlet_index == i or c.inlet_index == i for c in broken.connections.values())
    )
    composition = np.array(broken.nodes[junction].gas_mixture.eos_composition, dtype=float)
    composition[np.argmax(composition)] -= 0.05
    composition[np.argmin(composition)] += 0.05
    broken.nodes[junction].gas_mixture.eos_composition = composition
    assert max_mixing_residual(broken) > MIXING_TOLERANCE


def test_mixing_check_ignores_numerically_zero_flows():
    # A dead end whose only connection carries -1e-13 sm3/s holds old gas;
    # that is not a mixing violation.
    from types import SimpleNamespace
    from GasNetSim.simulation.convergence import max_mixing_residual

    gas = lambda x: SimpleNamespace(eos_composition=np.array([x, 1 - x]))
    nodes = {1: SimpleNamespace(gas_mixture=gas(1.0), volumetric_flow=None),
             2: SimpleNamespace(gas_mixture=gas(0.0), volumetric_flow=0.0)}
    pipe = SimpleNamespace(flow_rate=1e-13, inlet_index=1, outlet_index=2)
    network = SimpleNamespace(nodes=nodes, connections={1: pipe}, reference_nodes=[1])
    assert max_mixing_residual(network) == 0.0
    pipe.flow_rate = 1.0
    assert max_mixing_residual(network) == 1.0
