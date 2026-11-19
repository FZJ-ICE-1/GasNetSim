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
    Composition is tracked at every evaluation, from the flows at the current
    pressures, and the gas mixtures are rebuilt from the tracked compositions
    before the Jacobian and residual are formed. Pipe law, demand conversion and
    composition therefore describe the same state, and the converged x solves
    them together. The Jacobian holds composition fixed (it has no
    d(composition)/dp terms), so the coupling converges as a fixed point.

    Caching
    -------
    Each call to residual(x) or jacobian(x) triggers _compute(x), which does
    the full evaluation: property updates → composition tracking → property
    update from the tracked compositions → jacobian_matrix() → residual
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
            # Record the start state before seeding: the seeding pass below
            # overwrites the nodal compositions (an initial guess for the
            # iteration), but tracking must start from the gas actually present
            # at the start of the step, e.g. as the initial content of pipes.
            self._composition_tracker.record_start_compositions()
            network.composition_initialization(
                tracking_method=self.tracking_method,
                time_step=self.time_step,
                cached_batch_information=self._composition_tracker.cached_batch_information,
                start_compositions=self._composition_tracker._start_compositions,
            )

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
        Core evaluation: update network state for junction pressures x, then
        return (residual, jacobian). Results are cached by x.tobytes() so
        that the second call with the same x is free.
        """
        cache_key = x.tobytes()
        if cache_key == self._cache_key:
            return self._cache_r, self._cache_J

        network = self.network

        # 1. Write junction pressures into network nodes and update all
        #    gas-mixture properties (compressibility, viscosity, etc.)
        p_full = self._x_to_full_p(x)
        network.update_node_parameters(
            pressure=p_full, flow=self._f_target, temperature=self._t,
            **self._gas_property_limits,
        )
        # Refresh flow rates at the current pressures *before* re-assigning
        # gas-mixture nodes (inlet vs outlet).  For pipelines whose pressure
        # drive nearly equals the slope correction (p1²−p2²−sc ≈ 0), the
        # inlet/outlet choice depends on the sign of that tiny residual.
        # Using stale flow rates from the previous iteration can flip the sign,
        # leading to a self-sustaining oscillation.  This one-line refresh
        # mirrors the legacy loop, which called update_connection_flow_rate()
        # at the updated pressures before calling update_pipeline_parameters().
        network.update_connection_flow_rate()
        if network.pipelines is not None:
            network.update_pipeline_parameters()
        if network.resistances is not None:
            network.update_resistance_parameters()
        if network.compressors is not None:
            network.update_compressor_parameters()

        for connection in network.connections.values():
            connection.inlet = network.nodes[connection.inlet_index]
            connection.outlet = network.nodes[connection.outlet_index]

        # 2. Composition tracking at the flows of this iterate, then rebuild
        #    the gas mixtures from it so that the pipe law and the demand
        #    conversion below see the tracked gas.
        if self.run_composition_tracking:
            self._composition_tracker.update()
            self._adopt_tracked_compositions(p_full)

        # 3. Assemble Jacobian and flow matrix
        j_mat, f_mat = network.jacobian_matrix(
            use_cuda=self.use_cuda, sparse_matrix=self.sparse_matrix
        )

        # 4. Compute nodal flow balance residual using the target flow from the
        #    start of the iteration. The legacy solver only refreshed
        #    volumetric targets after forming the residual so the next Newton
        #    step sees the updated demand/supply state.
        if self.use_cuda:
            import cupy as cp
            nodal_flow = cp.sum(f_mat, axis=1)
        else:
            nodal_flow = np.sum(f_mat, axis=1)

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

        # Refresh f_target after forming the residual so the next iteration
        # uses gas-property-dependent conversions from the current state.
        for node in network.nodes.values():
            if node.flow_type == "volumetric":
                node.convert_volumetric_to_energy_flow()
            elif node.flow_type == "energy":
                node.convert_energy_to_volumetric_flow()

        self._f_target = list_to_array(
            [
                node.volumetric_flow if node.volumetric_flow is not None else 0.0
                for node in network.nodes.values()
            ],
            use_cuda=self.use_cuda,
        )

        # Network.jacobian_matrix assembles -dF/dp (the derivative of the
        # nodal outflow); Problem.jacobian returns dF/dx.
        self._cache_key = cache_key
        self._cache_r = residual
        self._cache_J = -j_mat

        return residual, self._cache_J

    def _adopt_tracked_compositions(self, p_full) -> None:
        """Rebuild the nodal gas mixtures from the tracked compositions.

        The tracker keeps its own start-of-solve compositions, so the permanent
        composition can hold the current iterate's. Skipped when nothing has
        changed noticeably, because rebuilding evaluates the EOS at every node.
        """
        network = self.network
        changed = any(
            np.max(np.abs(node.gas_mixture.eos_composition_tmp
                          - node.gas_mixture.eos_composition))
            > GAS_PROPERTY_COMPOSITION_ATOL
            for node in network.nodes.values()
        )
        if not changed:
            return
        for node in network.nodes.values():
            node.gas_mixture.eos_composition = node.gas_mixture.eos_composition_tmp.copy()
        network.update_node_parameters(
            pressure=p_full, flow=self._f_target, temperature=self._t,
            **self._gas_property_limits,
        )
        if network.pipelines is not None:
            network.update_pipeline_parameters()
        if network.resistances is not None:
            network.update_resistance_parameters()
        if network.compressors is not None:
            network.update_compressor_parameters()
        for connection in network.connections.values():
            connection.inlet = network.nodes[connection.inlet_index]
            connection.outlet = network.nodes[connection.outlet_index]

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
