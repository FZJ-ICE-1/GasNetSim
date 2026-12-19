import logging

from GasNetSim.simulation.convergence import (
    MIXING_TOLERANCE,
    max_abs_residual,
    max_mixing_residual,
    nonpositive_pressure_nodes,
    reverse_flow_compressors,
)
from GasNetSim.components.compressor import ReverseFlowError

from GasNetSim.simulation.formulations import PressureFlowProblem, PressureProblem
from GasNetSim.simulation.solvers import NewtonRaphsonSolver

from .base_strategy import Strategy

logger = logging.getLogger(__name__)


class DirectStrategy(Strategy):
    """
    Single-pass Newton strategy: solves pressure and composition together
    in one Newton loop.

    PressureProblem handles composition tracking inside each residual
    evaluation, so pressure and composition are updated every iteration.

    Parameters
    ----------
    problem : Problem, optional
        Custom Problem instance.  If None, a PressureProblem is built
        from the network and the solve-time configuration.
    solver : Solver, optional
        Custom Solver instance.  If None, NewtonRaphsonSolver is used.
    formulation : str or None
        Problem built when ``problem`` is None: "pressure_flow" (pressures and
        pipe flows, PressureFlowProblem) or "pressure" (nodal pressures as
        unknowns, PressureProblem). None (default) uses "pressure_flow" where it
        is supported (pipelines only, dense CPU matrix) and "pressure"
        otherwise.
    run_composition_tracking : bool
        Passed to the problem built when ``problem`` is None. False keeps the
        nodal compositions fixed during the solve (the pressure step of
        StaggeredStrategy, which owns the composition updates).
    """

    FORMULATIONS = {"pressure": PressureProblem, "pressure_flow": PressureFlowProblem}

    def __init__(self, problem=None, solver=None, formulation=None,
                 run_composition_tracking=True):
        if formulation is not None and formulation not in self.FORMULATIONS:
            raise ValueError(
                f"Unknown formulation {formulation!r}; choose from {sorted(self.FORMULATIONS)}."
            )
        self.problem = problem
        self.solver = solver
        self.formulation = formulation
        self.run_composition_tracking = run_composition_tracking

    def solve(
        self,
        network,
        *,
        max_iter,
        tol,
        underrelaxation_factor,
        use_cuda,
        sparse_matrix,
        tracking_method,
        time_step,
    ):
        problem = self.problem
        solver = self.solver

        if problem is None:
            formulation = self.formulation
            if formulation is None:
                reason = PressureFlowProblem.unsupported_reason(
                    network, use_cuda, sparse_matrix
                )
                formulation = "pressure" if reason else "pressure_flow"
                if reason:
                    logger.info("Using formulation='pressure': %s", reason)
            problem = self.FORMULATIONS[formulation](
                network,
                use_cuda=use_cuda,
                sparse_matrix=sparse_matrix,
                tracking_method=tracking_method,
                time_step=time_step,
                run_composition_tracking=self.run_composition_tracking,
            )
        if solver is None:
            solver = NewtonRaphsonSolver(
                underrelaxation_factor=underrelaxation_factor
            )

        x0 = problem.initial_state()
        result = solver.solve(
            residual_fn=problem.residual,
            jacobian_fn=problem.jacobian,
            x0=x0,
            tol=tol,
            max_iter=max_iter,
        )

        if not result.converged:
            raise RuntimeError(
                f"Simulation not converged in {result.n_iter} iteration(s)!"
            )

        # SciPy and custom solvers have different success criteria. Apply the
        # formulation's own tolerance before accepting any solver's result.
        equation_error = max_abs_residual(problem.residual(result.x))
        result.equation_residual_max = equation_error
        if equation_error > tol:
            raise RuntimeError(
                f"Solver reported convergence with residual {equation_error:.3e} "
                f"sm3/s (tolerance {tol:.3e})."
            )

        logger.info("Simulation converges in %d iteration(s).", result.n_iter)
        problem.unpack(result.x)

        # This reads the returned pressures, flows and converted demands. It
        # deliberately does not call residual(x), whose cached value predates
        # unpack, or run composition tracking again (which can move batches).
        if hasattr(problem, "final_residual"):
            final_error = max_abs_residual(problem.final_residual())
            result.final_residual_max = final_error
            if final_error > tol:
                raise RuntimeError(
                    f"Returned network has residual {final_error:.3e} sm3/s "
                    f"(tolerance {tol:.3e})."
                )
        # A root with non-positive pressures satisfies the equations but is
        # not a physical state; reject it like a non-converged solve, so that
        # it is never recorded or used as a warm start.
        nonpositive = nonpositive_pressure_nodes(network)
        if nonpositive:
            raise RuntimeError(
                f"Solution has non-positive absolute pressure at "
                f"{len(nonpositive)} node(s), e.g. node {nonpositive[0]} "
                f"({network.nodes[nonpositive[0]].pressure:.4g} Pa)."
            )
        # Likewise a root that sends gas backwards through a compressor.
        reverse = reverse_flow_compressors(network, tol)
        if reverse:
            compressor = network.compressors[reverse[0]]
            raise ReverseFlowError(
                f"Solution needs reverse flow through {len(reverse)} "
                f"compressor(s), e.g. compressor {reverse[0]} "
                f"({compressor.flow_rate:.4g} sm3/s from node "
                f"{compressor.inlet_index} to {compressor.outlet_index})."
            )
        # Energy reporting then accepts the same small negative flows as
        # forward flow (reported as no flow) instead of rejecting them.
        for compressor in (getattr(network, "compressors", None) or {}).values():
            compressor.reverse_flow_tolerance = tol
        # With instantaneous mixing every node must hold the mix of its inflows.
        # The tracker cannot order a state whose flow directions form a loop
        # and then keeps an earlier order, so check the returned state itself.
        if tracking_method == "simple_mixing" and getattr(problem, "run_composition_tracking", False):
            mixing_error = max_mixing_residual(network)
            result.mixing_residual_max = mixing_error
            if mixing_error > MIXING_TOLERANCE:
                raise RuntimeError(
                    f"Returned compositions violate the mixing balance by {mixing_error:.2e} "
                    "(mole fraction); the flow directions probably form a loop."
                )
        network.last_solve_result = result

        for i_connection, connection in network.connections.items():
            logger.debug("Pipeline index: %s", i_connection)
            logger.debug("Pipeline flow rate: %s", connection.flow_rate)
            logger.debug(
                "Gas mixture composition: %s",
                connection.gas_mixture.composition,
            )

        return network
