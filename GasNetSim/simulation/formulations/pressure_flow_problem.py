import logging

import numpy as np

from .pressure_problem import PressureProblem
from GasNetSim.components.pipeline import Pipeline, ZERO_FLOW_SMOOTHING_PA2
from GasNetSim.components.utils.cuda_support import list_to_array

logger = logging.getLogger(__name__)


class PressureFlowProblem(PressureProblem):
    """
    Steady-state gas network problem with nodal pressures AND pipe flows as
    unknowns (node-arc formulation).

    This is the mixed formulation of Osiadacz and Pienkosz (1988) and of the
    water-network Global Gradient Algorithm (Todini and Pilati, 1988), solved
    here as one Newton system as in Srinivasan et al. (2022). Unlike the nodal
    formulation (PressureProblem), the pipe law is not inverted, so the Jacobian
    contains no 1/sqrt(p1^2 - p2^2 - S) term that diverges at zero flow.

    State vector x (dimensionless)
    ------------------------------
    [p_j / p_ref for every junction node, q_e / q_ref for every pipeline],
    with p_ref the largest initial pressure and q_ref the largest initial nodal
    or pipe flow, so that both blocks are of order one.

    Residual F(x), both blocks in sm3/s
    -----------------------------------
    Junction node i:  f_i - (sum of inflows - sum of outflows).
    Pipeline e:       w_e * (p1^2 - p2^2 - S - h_e(q)),
    where h_e is the exact inverse of the pipe law of Pipeline.calc_flow_rate(),
    Q = C d / (d^2 + delta^2)^(1/4) with d = p1^2 - p2^2 - S:
        h(q) = sign(q) sqrt( q^2 (q^2 + sqrt(q^4 + 4 C^4 delta^2)) / (2 C^4) ),
    so both formulations solve the same equations. h is linear near zero flow
    (slope sqrt(delta) / C) instead of q|q|, whose derivative vanishes there and
    makes a loop of idle pipes singular (cf. Elhay and Simpson, 2011).
    w_e = 1 / |dF_e/dq| expresses the pipe residual as the flow correction it
    implies. Row weights do not change the Newton step, but make one tolerance
    (in sm3/s) meaningful for both blocks.

    Jacobian J(x) = dF/dx (the Problem interface).
    Friction factors and gas properties are evaluated at the current iterate
    and held constant within an iteration, as in PressureProblem.

    Only Pipeline connections are supported.
    """

    @staticmethod
    def unsupported_reason(network, use_cuda=False, sparse_matrix=False):
        """Why this formulation cannot solve the network, or None if it can."""
        unsupported = sorted(
            {type(c).__name__ for c in network.connections.values() if type(c) is not Pipeline}
        )
        if unsupported:
            return f"PressureFlowProblem supports pipelines only; network contains {unsupported}."
        if use_cuda or sparse_matrix:
            return "PressureFlowProblem assembles a dense CPU matrix."
        return None

    def __init__(self, network, **kwargs):
        reason = self.unsupported_reason(
            network, kwargs.get("use_cuda"), kwargs.get("sparse_matrix")
        )
        if reason:
            raise NotImplementedError(reason)
        super().__init__(network, **kwargs)

        self._edges = list(network.connections.values())
        self._u = np.array([network.node_id_to_simulation_node_index(c.inlet_index) for c in self._edges])
        self._v = np.array([network.node_id_to_simulation_node_index(c.outlet_index) for c in self._edges])
        self._n_j = len(self._junction_sim_indices)
        self._m = len(self._edges)
        self._row_of_node = {sim: k for k, sim in enumerate(self._junction_sim_indices)}
        self._p_ref = None
        self._q_ref = None

    # ------------------------------------------------------------------
    # Problem interface
    # ------------------------------------------------------------------

    def initial_state(self) -> np.ndarray:
        """Initial pressures as in PressureProblem; initial flows from the pipe law."""
        x_p = super().initial_state()
        network = self.network
        network.update_connection_flow_rate()
        q0 = np.array([c.calculate_stable_flow_rate() for c in self._edges], dtype=float)

        self._p_ref = float(np.max(np.abs(x_p))) if len(x_p) else 1.0e5
        self._q_ref = float(max(np.max(np.abs(self._f_target)), np.max(np.abs(q0)), 1.0))
        return np.concatenate([x_p / self._p_ref, q0 / self._q_ref])

    def unpack(self, x: np.ndarray) -> None:
        """Write pressures and flows back; flows at non-junction nodes from the balance."""
        network = self.network
        # Bring the network to the state at x (a cache hit when the solver's
        # last evaluation was at x). Its gas mixtures then already hold the
        # tracked compositions; only write the solved values back.
        self._compute(x)
        p_j, q = self._split(x)
        for k, sim_idx in enumerate(self._junction_sim_indices):
            network.nodes[network.simulation_node_index_to_node_id(sim_idx)].pressure = p_j[k]
        for connection, q_e in zip(self._edges, q):
            connection.flow_rate = float(q_e)

        net_in = self._net_inflow(q)
        for node_id in self._non_junction_ids:
            sim_idx = network.node_id_to_simulation_node_index(node_id)
            node = network.nodes[node_id]
            node.volumetric_flow = net_in[sim_idx]
            if node.flow_type == "volumetric":
                node.convert_volumetric_to_energy_flow()
            elif node.flow_type == "energy":
                node.convert_energy_to_volumetric_flow()

        # Keep the solved flows, which balance every node exactly. Derive the
        # dependent quantities from them directly: Pipeline.calc_gas_mass_flow()
        # (like update_connection_flow_rate) recomputes flow_rate from the
        # pressures and would overwrite them.
        for connection in self._edges:
            connection.mass_flow_rate = (
                connection.flow_rate * connection.gas_mixture.standard_density
            )
            connection.flow_velocity = connection.calc_flow_velocity()

    def final_residual(self) -> np.ndarray:
        """Nodal balance and weighted pipe laws at the returned pressures/flows."""
        nodal = super().final_residual()
        pipe_rows = np.empty(self._m)
        for e, pipe in enumerate(self._edges):
            pipe_rows[e], _ = self._pipe_law_residual_and_slope(pipe, pipe.flow_rate)
        return np.concatenate((nodal, pipe_rows))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split(self, x):
        return x[: self._n_j] * self._p_ref, x[self._n_j:] * self._q_ref

    def _net_inflow(self, q):
        n = self.network.get_simulation_node_count()
        net_in = np.zeros(n)
        np.add.at(net_in, self._u, -q)
        np.add.at(net_in, self._v, q)
        return net_in

    @staticmethod
    def _pipe_law_residual_and_slope(pipe, q):
        """Weighted pipe-law error (sm3/s) and dQ/dd at the supplied flow."""
        delta2 = ZERO_FLOW_SMOOTHING_PA2**2
        c = pipe.calculate_coefficient_for_iteration() * pipe.conversion_factor
        drive = (
            pipe.inlet.pressure**2 - pipe.outlet.pressure**2
            - pipe.calc_pipe_slope_correction()
        )
        q2 = q**2
        c4 = c**4
        d_of_q = np.sign(q) * np.sqrt(
            q2 * (q2 + np.sqrt(q2**2 + 4 * c4 * delta2)) / (2 * c4)
        )
        dq_dd = c * (d_of_q**2 / 2 + delta2) / (d_of_q**2 + delta2) ** 1.25
        return dq_dd * (drive - d_of_q), dq_dd

    def _set_state(self, p_j, q):
        network = self.network
        p_full = self._x_to_full_p(p_j)
        network.update_node_parameters(
            pressure=p_full, flow=self._f_target, temperature=self._t,
            **self._gas_property_limits,
        )
        for connection, q_e in zip(self._edges, q):
            connection.flow_rate = float(q_e)
        network.update_pipeline_parameters()
        for connection in network.connections.values():
            connection.inlet = network.nodes[connection.inlet_index]
            connection.outlet = network.nodes[connection.outlet_index]
        # Batch tracking moves gas with flow_velocity; derive it from this
        # iterate's flows and pressures, as the nodal formulation does, rather
        # than keeping the velocity of the initial guess.
        for connection in self._edges:
            connection.flow_velocity = connection.calc_flow_velocity()
        return p_full

    def _compute(self, x: np.ndarray):
        cache_key = x.tobytes()
        if cache_key == self._cache_key:
            return self._cache_r, self._cache_J

        network = self.network
        n_j, m = self._n_j, self._m
        p_j, q = self._split(x)
        p_full = self._set_state(p_j, q)
        if self.run_composition_tracking:
            # Track at the flows of this iterate; the pipe rows below then use
            # gas mixtures built from the tracked compositions.
            self._composition_tracker.update()
            self._adopt_tracked_compositions(p_full)

        residual = np.zeros(n_j + m)
        jac = np.zeros((n_j + m, n_j + m))

        # Node rows: f_i - (inflow - outflow); dF_i/dq_e = +1 at the inlet node,
        # -1 at the outlet node; J = dF/dx, scaled by q_ref.
        net_in = self._net_inflow(q)
        f_target = np.asarray(self._f_target, dtype=float)
        for k, sim_idx in enumerate(self._junction_sim_indices):
            residual[k] = f_target[sim_idx] - net_in[sim_idx]
        for e in range(m):
            ku = self._row_of_node.get(self._u[e])
            kv = self._row_of_node.get(self._v[e])
            if ku is not None:
                jac[ku, n_j + e] = self._q_ref
            if kv is not None:
                jac[kv, n_j + e] = -self._q_ref

        # Pipe rows.
        for e, pipe in enumerate(self._edges):
            p1, p2 = pipe.inlet.pressure, pipe.outlet.pressure
            # Row weighting is held fixed within this Newton iteration.
            residual[n_j + e], w = self._pipe_law_residual_and_slope(pipe, q[e])
            # dF_e/dq_e = -w * dh/dq = -1, since w = dq/dd = 1 / (dh/dq).
            jac[n_j + e, n_j + e] = -self._q_ref
            ku = self._row_of_node.get(self._u[e])
            kv = self._row_of_node.get(self._v[e])
            if ku is not None:
                df_dp1 = 2 * p1 - pipe.calc_slope_correction_pressure_derivative(is_inlet=True)
                jac[n_j + e, ku] = w * df_dp1 * self._p_ref
            if kv is not None:
                df_dp2 = -2 * p2 - pipe.calc_slope_correction_pressure_derivative(is_inlet=False)
                jac[n_j + e, kv] = w * df_dp2 * self._p_ref

        # Refresh volumetric targets from the current gas state (as PressureProblem).
        for node in network.nodes.values():
            if node.flow_type == "volumetric":
                node.convert_volumetric_to_energy_flow()
            elif node.flow_type == "energy":
                node.convert_energy_to_volumetric_flow()
        self._f_target = list_to_array(
            [node.volumetric_flow if node.volumetric_flow is not None else 0.0
             for node in network.nodes.values()],
            use_cuda=False,
        )

        self._cache_key = cache_key
        self._cache_r = residual
        self._cache_J = jac
        return residual, jac
