import copy
import logging

import numpy as np

from GasNetSim.simulation.convergence import (
    FINAL_RESIDUAL_MARGIN,
    max_abs_residual,
    nodal_balance_residual,
)

from .base_strategy import Strategy
from .direct import DirectStrategy

logger = logging.getLogger(__name__)


class StaggeredStrategy(Strategy):
    """
    Staggered (outer-Picard) coupling strategy.

    Starts with a pressure step, then alternates two sub-steps until both
    pressure and composition converge:

    1. **Composition step** — freeze pressure, propagate compositions
       topologically (``network.composition_initialization``), then apply
       relaxed blending toward the new target.
    2. **Pressure step** — freeze composition, run a full direct Newton
       solve (``DirectStrategy`` with composition tracking off).

    Ending every iteration with the pressure step returns a network whose
    pressures and flows balance at its final compositions. Convergence also
    requires the composition update at the final pressures to be below
    ``coupling_tol`` (checked on a copy of the network).

    Parameters
    ----------
    solver : Solver, optional
        Inner Solver passed to the DirectStrategy pressure step.
        Defaults to NewtonRaphsonSolver.
    coupling_max_iter : int
        Maximum number of outer iterations (each one composition step and one
        pressure step, after the initial pressure step).
    coupling_tol : float
        Convergence tolerance on the composition change (max absolute
        difference across all nodal compositions).
    outer_pressure_tol : float, optional
        Convergence tolerance on the pressure change between outer
        iterations (Pa).  Defaults to ``max(10.0, tol * 1e5)``.
    composition_relaxation_factor : float
        Under-relaxation factor applied when blending compositions
        between outer iterations (1.0 = no relaxation, the default).
        Composition depends on pressure only weakly, through flow ratios and,
        for energy demands, heating values; the undamped iteration converged
        in 3-6 outer iterations on the H2 injection example, against 11-12
        with 0.5. Lower it only if the compositions oscillate.
    """

    def __init__(
        self,
        solver=None,
        coupling_max_iter=20,
        coupling_tol=1e-4,
        outer_pressure_tol=None,
        composition_relaxation_factor=1.0,
    ):
        self.solver = solver
        self.coupling_max_iter = coupling_max_iter
        self.coupling_tol = coupling_tol
        self.outer_pressure_tol = outer_pressure_tol
        self.composition_relaxation_factor = composition_relaxation_factor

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
        # no_mixing needs no composition coupling — delegate directly.
        if tracking_method == "no_mixing":
            return DirectStrategy(solver=self.solver, formulation="pressure").solve(
                network,
                max_iter=max_iter,
                tol=tol,
                underrelaxation_factor=underrelaxation_factor,
                use_cuda=use_cuda,
                sparse_matrix=sparse_matrix,
                tracking_method=tracking_method,
                time_step=time_step,
            )

        if self.coupling_max_iter < 1:
            raise ValueError("coupling_max_iter must be at least 1.")

        outer_pressure_tol = self.outer_pressure_tol
        if outer_pressure_tol is None:
            outer_pressure_tol = max(10.0, tol * 1e5)

        # The pressure step must not change compositions: those are set only
        # by the composition step below.
        inner_strategy = DirectStrategy(
            solver=self.solver, formulation="pressure", run_composition_tracking=False
        )
        common = dict(
            max_iter=max_iter,
            tol=tol,
            underrelaxation_factor=underrelaxation_factor,
            use_cuda=use_cuda,
            sparse_matrix=sparse_matrix,
            time_step=time_step,
        )

        # Save and restore network initialisation flags across outer iters.
        original_run_initialization = network.run_initialization
        original_pressure_prev = copy.deepcopy(network.pressure_prev)
        original_run_composition_initialization = (
            network.run_composition_initialization
        )

        # Batch state at the start of the time step. Every composition step
        # advances the batches from this state, so that one time step moves
        # the gas once however many outer iterations are needed.
        if tracking_method == "batch_tracking" and network.pipelines:
            cached_batch_information = {
                i: (
                    p.batch_location_history.copy(),
                    p.composition_history.copy(),
                    None if p.outflow_composition is None
                    else np.array(p.outflow_composition, copy=True),
                    {
                        node_id: np.array(composition, copy=True)
                        for node_id, composition in getattr(
                            p, "_boundary_outflow_compositions", {}
                        ).items()
                    },
                )
                for i, p in network.pipelines.items()
            }
        else:
            cached_batch_information = {}

        relaxation = self.composition_relaxation_factor
        # Composition state at the start of the time step. Every composition
        # step starts from it (like the batch snapshot above): starting from
        # the previous outer iteration's relaxed compositions would let pipes
        # with no stored boundary state discharge the node's own last value,
        # which makes the outer iteration converge very slowly.
        start_compositions = network._snapshot_nodal_eos_compositions()

        def pressure_step():
            """Frozen-composition pressure solve; the network then balances."""
            network.run_composition_initialization = False
            inner_strategy.solve(network, tracking_method="no_mixing", **common)
            # Later pressure steps warm-start from this solution.
            network.run_initialization = False
            network.pressure_prev = network.save_pressure_values()
            return np.array(network.save_pressure_values(), dtype=float)

        def composition_step(net):
            """Relaxed composition update at the current pressures, advancing
            the batches from the start-of-step snapshot. Returns its size."""
            net.run_composition_initialization = True
            previous = net._snapshot_nodal_eos_compositions()
            net.composition_initialization(
                tracking_method=tracking_method,
                time_step=time_step,
                cached_batch_information=cached_batch_information,
                start_compositions=start_compositions,
            )
            target = net._snapshot_nodal_eos_compositions()
            return net._apply_relaxed_nodal_compositions(previous, target, relaxation)

        # Every outer iteration ends with a pressure step, so the network is
        # always returned with pressures and flows that balance at its final
        # compositions (a composition step last would leave it unbalanced).
        pressure_delta = composition_delta = imbalance = np.inf
        try:
            pressure = pressure_step()
            for outer_iter in range(1, self.coupling_max_iter + 1):
                composition_delta = composition_step(network)
                new_pressure = pressure_step()
                pressure_delta = float(np.max(np.abs(new_pressure - pressure)))
                pressure = new_pressure
                imbalance = max_abs_residual(nodal_balance_residual(network))

                logger.info(
                    "Staggered coupling iteration %d/%d: composition delta %.3e, "
                    "pressure delta %.3f Pa, nodal imbalance %.3e sm3/s",
                    outer_iter, self.coupling_max_iter,
                    composition_delta, pressure_delta, imbalance,
                )

                if pressure_delta > outer_pressure_tol or composition_delta > self.coupling_tol:
                    continue
                # Fixed-point check: the composition update at the final
                # pressures must also be small. Evaluated on a copy, so the
                # returned compositions, pressures and batches stay as solved.
                next_delta = composition_step(copy.deepcopy(network))
                if next_delta > self.coupling_tol:
                    logger.info(
                        "Staggered coupling continues: composition update at the "
                        "final pressures is %.3e.", next_delta,
                    )
                    continue
                if imbalance > FINAL_RESIDUAL_MARGIN * tol:
                    continue
                network.last_solve_result.final_residual_max = imbalance
                logger.info(
                    "Staggered coupling converges in %d iteration(s).", outer_iter
                )
                return network
        finally:
            network.run_initialization = original_run_initialization
            network.pressure_prev = original_pressure_prev
            network.run_composition_initialization = (
                original_run_composition_initialization
            )

        raise RuntimeError(
            f"Staggered coupling not converged in {self.coupling_max_iter} "
            f"iteration(s): last composition delta {composition_delta:.3e} "
            f"(tolerance {self.coupling_tol:.1e}), pressure delta "
            f"{pressure_delta:.3f} Pa (tolerance {outer_pressure_tol:.1f} Pa), "
            f"nodal imbalance {imbalance:.3e} sm3/s "
            f"(limit {FINAL_RESIDUAL_MARGIN * tol:.1e})."
        )
