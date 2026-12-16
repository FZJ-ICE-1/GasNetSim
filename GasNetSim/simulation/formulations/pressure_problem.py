import numpy as np
import logging

from .base_problem import Problem
from .composition_tracker import CompositionTracker
from GasNetSim.simulation.convergence import nodal_balance_residual
from GasNetSim.components.utils.cuda_support import list_to_array

logger = logging.getLogger(__name__)

# Gas mixtures are recomputed during the iteration only where the nodal state
# has moved by more than these limits since the last evaluation (see
# Network.update_node_parameters): relative pressure change, and absolute
# change of any mole fraction.
GAS_PROPERTY_PRESSURE_RTOL = 0.0
GAS_PROPERTY_COMPOSITION_ATOL = 1e-10
# Fixed-point iterations of the state at given pressures (see _settle_state).
# Exceeding them raises: the residual is then not defined at that point.
STATE_MAX_ITER = 50


class PressureProblem(Problem):
    """
    Steady-state gas network problem with nodal pressures as unknowns.

    State vector x
    --------------
    Junction node pressures (Pa), in simulation-index order, excluding
    non-junction (reference / shortpipe-inlet) nodes whose pressures are fixed.

    Residual F(x)
    -------------
    Nodal flow balance at each junction node:
        F_i = f_target_i - sum_j Q_ij(p)
    where Q_ij is the flow from node i to node j computed from the current
    pressure state.

    Jacobian J(x)
    -------------
    ∂F/∂p, from the derivatives assembled by Pipeline/Resistance/Compressor in
    Network.jacobian_matrix() (which returns -∂F/∂p). Friction factor,
    compressibility and composition are held fixed, so J is exact only for
    the pipe law and slope correction (a modified Newton iteration).

    Composition coupling
    --------------------
    At every evaluation the state at x is settled from the start of the time
    step (_settle_state): compositions are tracked from the flows, the gas
    mixtures rebuilt from them, and the flows recomputed, until compositions
    and flows agree. Pipe law, demand conversion and composition therefore
    describe the same state, and F is a function of x alone. The Jacobian
    holds composition fixed (it has no d(composition)/dp terms).

    Caching
    -------
    Each call to residual(x) or jacobian(x) triggers _compute(x), which does
    the full evaluation: settled state at x → jacobian_matrix() → residual
    assembly. Results are cached by x so that the second
    call (same x) is a free lookup. This matters for Newton-Raphson which
    calls jacobian then residual for the same x every iteration.
    """

    def __init__(
        self,
        network,
        use_cuda: bool = False,
        sparse_matrix: bool = False,
        tracking_method: str = "simple_mixing",
        time_step: int = 3600,
        run_composition_tracking: bool = True,
    ):
        self.network = network
        # The pipes' zero-flow smoothing stays fixed during the solve.
        network.apply_zero_flow_smoothing()
        self.use_cuda = use_cuda
        self.sparse_matrix = sparse_matrix
        self.tracking_method = tracking_method
        self.time_step = time_step
        # When False, composition is frozen during Newton iterations and
        # initial_state skips the topological composition seeding. Used by
        # the staggered coupler, which owns composition updates.
        self.run_composition_tracking = run_composition_tracking

        # Derived index lists (computed once from the fixed network topology)
        non_junction_ids = set(network.non_junction_nodes)
        n = network.get_simulation_node_count()
        self._junction_sim_indices = [
            i for i in range(n)
            if network.simulation_node_index_to_node_id(i) not in non_junction_ids
        ]
        self._non_junction_ids = non_junction_ids

        # Internal state updated during iterations
        self._f_target = None
        self._t = None

        # Batch tracking snapshot — taken once so CompositionTracker can
        # restore pipeline history before each Newton iteration.
        if tracking_method == "batch_tracking" and network.pipelines is not None:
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

        self._composition_tracker = CompositionTracker(
            network=network,
            tracking_method=tracking_method,
            time_step=time_step,
            cached_batch_information=cached_batch_information,
        )

        self._gas_property_limits = dict(
            pressure_rtol=GAS_PROPERTY_PRESSURE_RTOL,
            composition_atol=GAS_PROPERTY_COMPOSITION_ATOL,
        )

        # Cache for last _compute(x) result
        self._cache_key: bytes = b""
        self._cache_r: np.ndarray = None
        self._cache_J = None

    # ------------------------------------------------------------------
    # Problem interface
    # ------------------------------------------------------------------

    def initial_state(self) -> np.ndarray:
        """
        Initialise network parameters and return junction pressures as x0.
        """
        network = self.network
        init_f, init_p, init_t = network.newton_raphson_initialization()

        self._t = list_to_array(init_t, use_cuda=self.use_cuda)
        self._f_target = list_to_array(init_f, use_cuda=self.use_cuda)
        # Nodal flows as given (energy demands are re-converted from their
        # energy flow at every evaluation, see _update_gas_state).
        self._f_input = list_to_array(init_f, use_cuda=self.use_cuda)

        p_full = list_to_array(init_p, use_cuda=self.use_cuda)
        network.update_node_parameters(
            pressure=p_full, flow=self._f_target, temperature=self._t
        )
        if network.pipelines is not None:
            network.update_pipeline_parameters()
        if network.resistances is not None:
            network.update_resistance_parameters()
        if network.compressors is not None:
            network.update_compressor_parameters()

        if self.run_composition_tracking:
            # Every evaluation tracks composition from the gas present at the
            # start of the step (see _settle_state), so no seeding pass is needed.
            self._composition_tracker.record_start_compositions()

        return self._full_p_to_x(p_full)

    def residual(self, x: np.ndarray) -> np.ndarray:
        r, _ = self._compute(x)
        return r

    def jacobian(self, x: np.ndarray) -> np.ndarray:
        _, J = self._compute(x)
        return J

    def final_residual(self) -> np.ndarray:
        """Measure nodal balance without changing the returned network state."""
        return nodal_balance_residual(self.network)

    def unpack(self, x: np.ndarray) -> None:
        """Write converged junction pressures back and update derived quantities."""
        network = self.network
        # Bring the network to the state at x (a cache hit when the solver's
        # last evaluation was at x, as for NewtonRaphsonSolver). Its gas
        # mixtures then already hold the tracked compositions.
        self._compute(x)

        # Update all node pressures
        for node_id in network.nodes:
            if node_id not in self._non_junction_ids:
                sim_idx = network.node_id_to_simulation_node_index(node_id)
                k = self._junction_sim_indices.index(sim_idx)
                network.nodes[node_id].pressure = x[k]

        # Recompute flow matrix to get supply/demand at non-junction nodes
        _, f_mat = network.jacobian_matrix(
            use_cuda=self.use_cuda, sparse_matrix=self.sparse_matrix
        )
        if self.use_cuda:
            import cupy as cp
            nodal_flow = cp.sum(f_mat, axis=1)
        else:
            nodal_flow = np.sum(f_mat, axis=1)

        for node_id in self._non_junction_ids:
            sim_idx = network.node_id_to_simulation_node_index(node_id)
            network.nodes[node_id].volumetric_flow = nodal_flow[sim_idx]
            node = network.nodes[node_id]
            if node.flow_type == "volumetric":
                node.convert_volumetric_to_energy_flow()
            elif node.flow_type == "energy":
                node.convert_energy_to_volumetric_flow()

        network.update_connection_flow_rate()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute(self, x: np.ndarray):
        """
        Core evaluation: bring the network to the state at junction pressures
        x (_settle_state), then return (residual, jacobian). Results are cached
        by x.tobytes() so that the second call with the same x is free.
        """
        cache_key = x.tobytes()
        if cache_key == self._cache_key:
            return self._cache_r, self._cache_J

        network = self.network
        self._settle_state(x)

        j_mat, f_mat = network.jacobian_matrix(
            use_cuda=self.use_cuda, sparse_matrix=self.sparse_matrix
        )
        if self.use_cuda:
            import cupy as cp
            nodal_flow = cp.sum(f_mat, axis=1)
        else:
            nodal_flow = np.sum(f_mat, axis=1)

        # Demands of the settled state: energy demands converted with the
        # heating value of the gas now at the node.
        self._f_target = self._nodal_flow_targets()
        delta_flow = self._f_target - nodal_flow
        residual = list_to_array(
            [
                delta_flow[i]
                for i in range(len(delta_flow))
                if network.simulation_node_index_to_node_id(i)
                not in self._non_junction_ids
            ],
            use_cuda=self.use_cuda,
        )

        # Network.jacobian_matrix assembles -dF/dp (the derivative of the
        # nodal outflow); Problem.jacobian returns dF/dx.
        self._cache_key = cache_key
        self._cache_r = residual
        self._cache_J = -j_mat

        return residual, self._cache_J

    # ------------------------------------------------------------------
    # State at given pressures
    # ------------------------------------------------------------------
    #
    # F(x) must be a function of x alone: evaluating F(x), then F(y), then
    # F(x) again must give the same value. The state at x is therefore built
    # from the start of the time step on every evaluation, never from what an
    # earlier evaluation left behind: compositions start from the start-of-step
    # state, and every quantity that depends on the state it determines
    # (friction factor on the flow, upstream gas on the flow direction,
    # compositions on the flows, flows on the gas properties) is iterated to
    # its fixed point at these pressures.

    def _settle_state(self, x) -> np.ndarray:
        """Bring the network to the state at junction pressures x."""
        p_full = self._x_to_full_p(x)
        if self.run_composition_tracking:
            self._restore_start_compositions()
        self._update_gas_state(p_full)
        p_full = self._apply_compressors(p_full)
        for _ in range(STATE_MAX_ITER):
            self._settle_flows()
            if not self.run_composition_tracking:
                return p_full
            self._composition_tracker.update()
            if not self._tracked_compositions_changed():
                return p_full
            self._adopt_tracked_compositions(p_full)
        raise RuntimeError(
            f"Flows and compositions at fixed pressures did not settle in "
            f"{STATE_MAX_ITER} iterations."
        )

    def _restore_start_compositions(self) -> None:
        start = self._composition_tracker._start_compositions
        for node_id, node in self.network.nodes.items():
            node.gas_mixture.eos_composition = np.array(start[node_id], copy=True)

    def _update_gas_state(self, p_full) -> None:
        """Nodal gas mixtures and demands at p_full for the current nodal
        compositions, and the gas each connection carries."""
        network = self.network
        network.update_node_parameters(
            pressure=p_full, flow=self._f_input, temperature=self._t,
            **self._gas_property_limits,
        )
        self._assign_connection_gas()

    def _apply_compressors(self, p_full):
        """Compressor flows and outlet pressures (Network.update_compressor_parameters).

        The compressor model sets each compressor's flow from the balances of
        its end nodes, with the pipe flows at the pressures in x, and then sets
        the outlet pressure to ratio * inlet pressure. The outlet pressure in x
        therefore enters F only through the compressor flow. This is applied
        once per evaluation, with settled pipe flows, so that it is a function
        of x. Returns the pressures after the constraint.
        """
        network = self.network
        if network.compressors is None:
            return p_full
        self._settle_flows()
        network.update_compressor_parameters()
        return np.array([
            network.nodes[network.simulation_node_index_to_node_id(i)].pressure
            for i in range(network.get_simulation_node_count())
        ], dtype=float)

    def _assign_connection_gas(self) -> None:
        network = self.network
        if network.pipelines is not None:
            network.update_pipeline_parameters()
        if network.resistances is not None:
            network.update_resistance_parameters()
        if network.compressors is not None:
            # Gas only; compressor flows and pressures: _apply_compressors.
            for compressor in network.compressors.values():
                compressor.inlet = network.nodes[compressor.inlet_index]
                compressor.outlet = network.nodes[compressor.outlet_index]
                compressor.update_gas_mixture()
        for connection in network.connections.values():
            connection.inlet = network.nodes[connection.inlet_index]
            connection.outlet = network.nodes[connection.outlet_index]

    def _settle_flows(self) -> None:
        """Connection flows at the current pressures and gas mixtures.

        Each pipe flow is iterated with the friction factor it implies, and a
        pipe carries the gas of its upstream node, which the flow direction
        determines; the flows are recomputed until the directions they imply
        are those the gas was assigned by.
        """
        network = self.network
        for _ in range(STATE_MAX_ITER):
            directions = self._flow_directions()
            if network.pipelines is not None:
                for pipeline in network.pipelines.values():
                    pipeline.calculate_stable_flow_rate()
            network.update_connection_flow_rate()
            self._assign_connection_gas()
            if self._flow_directions() == directions:
                return
        raise RuntimeError(
            f"Flow directions did not settle in {STATE_MAX_ITER} iterations."
        )

    def _flow_directions(self) -> list:
        return [
            0 if c.flow_rate is None else int(np.sign(c.flow_rate))
            for c in self.network.connections.values()
        ]

    def _tracked_compositions_changed(self) -> bool:
        return any(
            np.max(np.abs(node.gas_mixture.eos_composition_tmp
                          - node.gas_mixture.eos_composition))
            > GAS_PROPERTY_COMPOSITION_ATOL
            for node in self.network.nodes.values()
        )

    def _adopt_tracked_compositions(self, p_full) -> None:
        """Rebuild the nodal gas mixtures from the tracked compositions."""
        for node in self.network.nodes.values():
            node.gas_mixture.eos_composition = node.gas_mixture.eos_composition_tmp.copy()
        self._update_gas_state(p_full)

    def _nodal_flow_targets(self):
        return list_to_array(
            [
                node.volumetric_flow if node.volumetric_flow is not None else 0.0
                for node in self.network.nodes.values()
            ],
            use_cuda=self.use_cuda,
        )

    def _full_p_to_x(self, p_full) -> np.ndarray:
        """Extract junction pressures from the full pressure vector."""
        return np.array([p_full[i] for i in self._junction_sim_indices])

    def _x_to_full_p(self, x: np.ndarray) -> np.ndarray:
        """Build the full pressure vector from junction pressures x."""
        network = self.network
        n = network.get_simulation_node_count()
        p_full = np.zeros(n)
        for k, sim_idx in enumerate(self._junction_sim_indices):
            p_full[sim_idx] = x[k]
        # Fixed pressures for non-junction nodes
        for node_id in self._non_junction_ids:
            sim_idx = network.node_id_to_simulation_node_index(node_id)
            p_full[sim_idx] = network.nodes[node_id].pressure
        return p_full
