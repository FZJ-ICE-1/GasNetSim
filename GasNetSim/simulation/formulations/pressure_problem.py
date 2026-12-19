import numpy as np
import logging

from .base_problem import Problem
from .composition_tracker import CompositionTracker, snapshot_batch_state
from .compressor_groups import CompressorPressureGroups
from GasNetSim.simulation.convergence import nodal_balance_residual
from GasNetSim.components.compressor import Compressor
from GasNetSim.components.pipeline import Pipeline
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

# Fixed point p_end^2 = p_neighbour^2 -+ S(p_end) for the pressure at the end
# of an idle dead-end pipe (S: elevation term): most passes, and the relative
# pressure change at which it stops.
DEAD_END_PRESSURE_PASSES = 20
DEAD_END_PRESSURE_RTOL = 1e-13


class PressureProblem(Problem):
    """
    Steady-state gas network problem with nodal pressures as unknowns.

    State vector x
    --------------
    Junction node pressures (Pa), in simulation-index order, excluding
    non-junction (reference / shortpipe-inlet) nodes whose pressures are fixed.
    With compressors, one anchor pressure per group of nodes linked by
    compressor ratios instead (see compressor_groups), so that
    p_outlet = r * p_inlet holds exactly at every iterate.

    Residual F(x)
    -------------
    Nodal flow balance at each junction node:
        F_i = f_target_i - sum_j Q_ij(p)
    where Q_ij is the flow from node i to node j computed from the current
    pressure state. With compressors, the balances of each compressor group
    are summed: the compressor flows cancel in the sum, and are recovered from
    the individual balances (_update_compressor_flows).

    Jacobian J(x)
    -------------
    ∂F/∂p, from the derivatives assembled by Pipeline/Resistance in
    Network.jacobian_matrix() (which returns -∂F/∂p); with compressors, S J T
    (summed group rows, anchor columns). Friction factor,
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

    # Take idle dead-end branches out of the Newton system (see
    # _find_idle_dead_ends). PressureFlowProblem, whose unknowns include the
    # pipe flows, keeps them.
    ELIMINATE_IDLE_DEAD_ENDS = True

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

        # Idle dead ends (see _find_idle_dead_ends): their pressures are not
        # unknowns; x holds the remaining junction pressures.
        self._dead_ends = (
            self._find_idle_dead_ends() if self.ELIMINATE_IDLE_DEAD_ENDS and not use_cuda else []
        )
        self._dead_end_ids = {node_id for node_id, _, _ in self._dead_ends}
        if self._dead_end_ids:
            dead_sim = {network.node_id_to_simulation_node_index(i) for i in self._dead_end_ids}
            # Positions in the Jacobian of Network.jacobian_matrix (all junctions).
            self._kept_positions = [
                k for k, i in enumerate(self._junction_sim_indices) if i not in dead_sim
            ]
            self._dead_positions = [
                k for k, i in enumerate(self._junction_sim_indices) if i in dead_sim
            ]
            self._junction_sim_indices = [
                i for i in self._junction_sim_indices if i not in dead_sim
            ]

        # Pressures linked by compressor ratios (None without compressors).
        self._groups = self._build_pressure_groups()
        if self._groups is not None and not self._compressor_flows_are_unknowns():
            self._group_sum = self._groups.row_sum_matrix(self._junction_sim_indices)
            self._group_expand = self._groups.expansion_matrix(self._junction_sim_indices)

        # Internal state updated during iterations
        self._f_target = None
        self._t = None

        # Batch tracking snapshot — taken once so CompositionTracker can
        # restore pipeline history before each Newton iteration.
        if tracking_method == "batch_tracking" and network.pipelines is not None:
            cached_batch_information = snapshot_batch_state(network.pipelines)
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
        # When all pressures are fixed by ratios, b"" is a valid state key.
        self._cache_key = None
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
        # (Idle dead ends keep the pressure _settle_state reconstructed.)
        p_full = self._x_to_full_p(x)
        for node_id in network.nodes:
            if node_id not in self._non_junction_ids and node_id not in self._dead_end_ids:
                sim_idx = network.node_id_to_simulation_node_index(node_id)
                network.nodes[node_id].pressure = p_full[sim_idx]

        # Recompute flow matrix to get supply/demand at non-junction nodes
        _, f_mat = network.jacobian_matrix(
            use_cuda=self.use_cuda, sparse_matrix=self.sparse_matrix
        )
        nodal_flow = self._row_sums(f_mat)

        for node_id in self._non_junction_ids:
            sim_idx = network.node_id_to_simulation_node_index(node_id)
            network.nodes[node_id].volumetric_flow = nodal_flow[sim_idx]
            node = network.nodes[node_id]
            if node.flow_type == "volumetric":
                node.convert_volumetric_to_energy_flow()
            elif node.flow_type == "energy":
                node.convert_energy_to_volumetric_flow()

        network.update_connection_flow_rate()
        self._stop_dead_end_flows()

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
        nodal_flow = self._row_sums(f_mat)
        # jacobian_matrix recomputes every connection flow from the pressures;
        # an idle dead-end pipe carries none (its round-off-level flow at the
        # reconstructed pressure is not part of the balance).
        for _, pipe, _ in self._dead_ends:
            i = network.node_id_to_simulation_node_index(pipe.inlet_index)
            j = network.node_id_to_simulation_node_index(pipe.outlet_index)
            nodal_flow[i] += pipe.flow_rate
            nodal_flow[j] -= pipe.flow_rate
        self._stop_dead_end_flows()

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
                and network.simulation_node_index_to_node_id(i)
                not in self._dead_end_ids
            ],
            use_cuda=self.use_cuda,
        )
        if self._dead_end_ids:
            j_mat = self._eliminate_dead_ends(j_mat)
        if self._groups is not None:
            residual, j_mat = self._reduce_to_groups(residual, j_mat)

        # Network.jacobian_matrix assembles -dF/dp (the derivative of the
        # nodal outflow); Problem.jacobian returns dF/dx.
        self._cache_key = cache_key
        self._cache_r = residual
        self._cache_J = -j_mat

        return residual, self._cache_J

    def _row_sums(self, f_mat):
        """Net outflow of each node: the row sums of the flow matrix, as a
        flat array (a SciPy sparse sum is an n x 1 matrix)."""
        if self.use_cuda:
            import cupy as cp
            return cp.sum(f_mat, axis=1)
        if self.sparse_matrix:
            return np.asarray(f_mat.sum(axis=1)).ravel()
        return np.sum(f_mat, axis=1)

    def _eliminate_dead_ends(self, j_mat):
        """Jacobian with respect to the kept junction pressures, the dead-end
        pressures following them so that their balances (zero pipe flow) hold:
        the Schur complement J_kk - J_kd J_dd^-1 J_dk."""
        kept, dead = self._kept_positions, self._dead_positions
        if self.sparse_matrix:
            from scipy import sparse
            j_mat = sparse.csr_matrix(j_mat)
            j_dd = j_mat[dead][:, dead].toarray()
            coupling = sparse.csr_matrix(np.linalg.solve(j_dd, j_mat[dead][:, kept].toarray()))
            return (j_mat[kept][:, kept] - j_mat[kept][:, dead] @ coupling).tocsr()
        j_mat = np.asarray(j_mat)
        j_dd = j_mat[np.ix_(dead, dead)]
        coupling = np.linalg.solve(j_dd, j_mat[np.ix_(dead, kept)])
        return j_mat[np.ix_(kept, kept)] - j_mat[np.ix_(kept, dead)] @ coupling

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
        p_full = self._settle_dead_end_pressures(p_full)
        for _ in range(STATE_MAX_ITER):
            self._settle_flows()
            if not self.run_composition_tracking:
                return p_full
            self._composition_tracker.update()
            if not self._tracked_compositions_changed():
                return p_full
            self._adopt_tracked_compositions(p_full)
            p_full = self._settle_dead_end_pressures(p_full)
        raise RuntimeError(
            f"Flows and compositions at fixed pressures did not settle in "
            f"{STATE_MAX_ITER} iterations."
        )

    def _settle_dead_end_pressures(self, p_full):
        """Idle dead-end pressures for the current gas state (no-op without
        inclined dead ends: they equal their neighbour's, set in _x_to_full_p)."""
        if not any(p.inlet.altitude != p.outlet.altitude for _, p, _ in self._dead_ends):
            return p_full
        p_full = self._reconstruct_dead_end_pressures(p_full)
        self._update_gas_state(p_full)
        return p_full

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

    def _assign_connection_gas(self) -> None:
        network = self.network
        if network.pipelines is not None:
            network.update_pipeline_parameters()
        network.update_resistance_parameters()
        if network.compressors is not None:
            # Gas only: compressor flows are set by the formulation
            # (_update_compressor_flows here, unknowns in PressureFlowProblem).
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
            self._stop_dead_end_flows()
            self._update_compressor_flows()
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

    # ------------------------------------------------------------------
    # Compressors
    # ------------------------------------------------------------------

    def _build_pressure_groups(self):
        """Compressor pressure groups, or None for a network without
        compressors (the unknowns are then the junction pressures)."""
        groups = CompressorPressureGroups(
            self.network, self._non_junction_ids, self._junction_sim_indices
        )
        return groups if groups.has_compressors else None

    def _compressor_flows_are_unknowns(self) -> bool:
        """True where compressor flows are unknowns (PressureFlowProblem);
        here they are eliminated by summing the group balances."""
        return False

    def _reduce_to_groups(self, residual, j_mat):
        """Sum the balances of each compressor group (rows) and express the
        pressures through the group anchors (columns): S F and S J T."""
        s, t = self._group_sum, self._group_expand
        if self.use_cuda:
            import cupy as cp
            s, t = cp.asarray(s), cp.asarray(t)
        elif self.sparse_matrix:
            from scipy import sparse
            s, t = sparse.csr_matrix(s), sparse.csr_matrix(t)
            return s @ residual, (s @ sparse.csr_matrix(j_mat) @ t).tocsr()
        return s @ residual, s @ j_mat @ t

    def _update_compressor_flows(self) -> None:
        """Compressor flows from the nodal balances, with the flows of all
        other connections as they are (see CompressorPressureGroups)."""
        groups = self._groups
        if groups is None or self._compressor_flows_are_unknowns():
            return
        network = self.network
        index = network.node_id_to_simulation_node_index
        imbalance = np.array(
            [float(v) for v in self._nodal_flow_targets()], dtype=float
        )
        for connection in network.connections.values():
            if type(connection) is Compressor:
                continue
            rate = float(connection.flow_rate or 0.0)
            imbalance[index(connection.inlet_index)] += rate
            imbalance[index(connection.outlet_index)] -= rate
        flows = groups.compressor_flows(imbalance, self._junction_sim_indices)
        for compressor, q in zip(groups.compressors, flows):
            compressor.flow_rate = float(q)
            compressor.mass_flow_rate = compressor.calc_gas_mass_flow()

    def _find_idle_dead_ends(self) -> list:
        """Junctions on branches that carry no flow: a junction without demand
        or supply whose only remaining connection is a pipeline, found by
        removing such junctions repeatedly (so idle branches of several pipes
        are found too).

        Their nodal balance says the pipe flow is zero, i.e. the pipe law at
        zero flow, p_in^2 - p_out^2 = S (S: elevation term), which gives their
        pressure from the neighbour's (_reconstruct_dead_end_pressures). The
        pipe flows are set to exactly zero. Solving them as Newton unknowns
        instead lets numerically tiny flows of either sign switch the gas at
        the dead end, and with it the elevation term.

        Returns [(node_id, pipeline, neighbour_id)] in removal order, so that
        each neighbour is either kept or appears later in the list.
        """
        network = self.network
        non_junction = set(network.non_junction_nodes)
        links = {node_id: [] for node_id in network.nodes}
        for connection in network.connections.values():
            links[connection.inlet_index].append(connection)
            links[connection.outlet_index].append(connection)

        def idle(node_id):
            node = network.nodes[node_id]
            return (
                node_id not in non_junction
                and not node.volumetric_flow
                and not getattr(node, "energy_flow", None)
            )

        removed, order = set(), []
        candidates = [i for i in network.nodes if idle(i)]
        while candidates:
            node_id = candidates.pop()
            if node_id in removed:
                continue
            remaining = [c for c in links[node_id]
                         if c.inlet_index not in removed and c.outlet_index not in removed]
            if len(remaining) != 1 or type(remaining[0]) is not Pipeline:
                continue
            pipe = remaining[0]
            neighbour = pipe.outlet_index if pipe.inlet_index == node_id else pipe.inlet_index
            if neighbour == node_id:
                continue
            removed.add(node_id)
            order.append((node_id, pipe, neighbour))
            if idle(neighbour):
                candidates.append(neighbour)

        kept_junctions = [i for i in network.nodes if i not in non_junction and i not in removed]
        if not kept_junctions:
            return []  # nothing would be left to solve
        return order

    def _reconstruct_dead_end_pressures(self, p_full):
        """Pressures of the idle dead ends from their neighbours (zero flow in
        the connecting pipe), written to the nodes and to p_full."""
        network = self.network
        index = network.node_id_to_simulation_node_index
        for _ in range(DEAD_END_PRESSURE_PASSES):
            change = 0.0
            for node_id, pipe, neighbour in reversed(self._dead_ends):
                p_neighbour = p_full[index(neighbour)]
                network.nodes[neighbour].pressure = p_neighbour
                slope = pipe.calc_pipe_slope_correction() or 0.0
                if node_id == pipe.outlet_index:   # p_in^2 - p_out^2 = S
                    square = p_neighbour ** 2 - slope
                else:                               # p_out^2 = p_in^2 - S
                    square = p_neighbour ** 2 + slope
                pressure = float(np.sqrt(max(square, 0.0)))
                change = max(change, abs(pressure - p_full[index(node_id)]) / pressure)
                p_full[index(node_id)] = pressure
                network.nodes[node_id].pressure = pressure
            if change <= DEAD_END_PRESSURE_RTOL:
                break
        return p_full

    def _stop_dead_end_flows(self) -> None:
        for _, pipe, _ in self._dead_ends:
            pipe.flow_rate = 0.0
            pipe.mass_flow_rate = 0.0
            pipe.flow_velocity = 0.0

    def _full_p_to_x(self, p_full) -> np.ndarray:
        """Extract junction pressures (or group anchors) from the full
        pressure vector."""
        if self._groups is not None:
            return self._groups.anchors(p_full)
        return np.array([p_full[i] for i in self._junction_sim_indices])

    def _x_to_full_p(self, x: np.ndarray) -> np.ndarray:
        """Build the full pressure vector from junction pressures x."""
        network = self.network
        n = network.get_simulation_node_count()
        p_full = np.zeros(n)
        if self._groups is None:
            for k, sim_idx in enumerate(self._junction_sim_indices):
                p_full[sim_idx] = x[k]
        # Fixed pressures for non-junction nodes
        for node_id in self._non_junction_ids:
            sim_idx = network.node_id_to_simulation_node_index(node_id)
            p_full[sim_idx] = network.nodes[node_id].pressure
        if self._groups is not None:
            # Junctions from their group's anchor, or from the fixed node
            # their group follows.
            self._groups.expand(x, p_full)
        # Idle dead ends start from their neighbour's pressure; the elevation
        # term is added once the gas state is known (_settle_state).
        index = network.node_id_to_simulation_node_index
        for node_id, _, neighbour in reversed(self._dead_ends):
            p_full[index(node_id)] = p_full[index(neighbour)]
        return p_full
