import logging

import networkx as nx
import numpy as np

from GasNetSim.components.pipeline import Pipeline
from GasNetSim.components.utils.utils import (
    averaged_batch_outflow,
    batch_tracking,
    reorient_batches,
)

logger = logging.getLogger(__name__)


class FlowCycleError(ValueError):
    """Flow directions form a cycle, so no topological order exists.

    No longer raised by CompositionTracker, which solves the mixing equations
    of flow loops directly; kept for code that catches it.
    """


_N_SPECIES = 21  # number of EOS composition entries


def snapshot_batch_state(pipelines) -> dict:
    """
    Copy each pipeline's batch state: head locations, batch compositions, the
    gas ahead of the front-most head (outflow_composition) and the flow
    direction the state is stored in. For new pipes, capture both possible
    discharge-end compositions before any solver pass can change them.
    CompositionTracker restores the state before every evaluation, so each
    evaluation advances the state of the start of the time step. Direct and
    staggered coupling take it once per time step.
    """
    if not pipelines:
        return {}
    return {
        i: (
            list(p.batch_location_history),
            list(p.composition_history),
            None if p.outflow_composition is None else np.array(p.outflow_composition, copy=True),
            getattr(p, "batch_direction", None),
            {
                node.index: node.gas_mixture.eos_composition.copy()
                for node in (p.inlet, p.outlet)
            } if p.outflow_composition is None else None,
        )
        for i, p in pipelines.items()
    }


class CompositionTracker:
    """
    Tracks gas composition through the network during Newton-Raphson iterations.

    Each update() computes the gas at every node from the gas delivered by the
    connections flowing into it and from the node's own supply, and (batch
    tracking) advances every pipe's batch state from the start-of-step
    snapshot.

    Mixing equations
    ----------------
    A connection with flow delivers gas that is an affine function of the gas
    at its upstream node: ``A + w * x_upstream``. Instantaneous mixing and
    pass-through components (ShortPipe, Compressor, Resistance) have
    ``A = 0, w = 1``; a ``no_mixing`` pipe delivers the gas already at its
    discharge end (``w = 0``); a batch-tracking pipe delivers gas from its
    start-of-step inventory plus, if the gas travels further than the pipe is
    long within the step, a share ``w`` of gas that entered during the step.

    A junction's gas is the flow-weighted mean of what it receives, so the
    node compositions satisfy a linear system. Only connections with
    ``w > 0`` couple nodes. The system is solved per strongly connected
    component of that coupling graph, in topological order: one node at a
    time where the coupling is acyclic, simultaneously where gas circulates
    within the step. Flow loops therefore need no special treatment, and no
    ordering is carried over between evaluations.
    """

    def __init__(self, network, tracking_method: str, time_step: int,
                 cached_batch_information: dict, start_compositions=None):
        self.network = network
        self.tracking_method = tracking_method
        self.time_step = time_step
        self.cached_batch_information = cached_batch_information  # may be {}

        # Nodal compositions at the start of the solve: given, or recorded on
        # the first update(). The solve may overwrite
        # node.gas_mixture.eos_composition with tracked compositions between
        # updates (so that the hydraulics see them), while every update() must
        # start again from this state: source nodes keep it, no_mixing pipes
        # and no_mixing pipes discharge it.
        # Start-of-step gas of the end nodes of pipes without a batch state,
        # restored from the batch snapshot in update().
        self._initial_fill_compositions: dict = {}
        self._start_compositions: dict | None = (
            None if start_compositions is None
            else {k: np.array(v, copy=True) for k, v in start_compositions.items()}
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def record_start_compositions(self) -> None:
        """Record the network's current nodal compositions as the start state."""
        self._start_compositions = {
            node_id: np.array(node.gas_mixture.eos_composition, copy=True)
            for node_id, node in self.network.nodes.items()
        }

    def update(self) -> np.ndarray:
        """
        Propagate composition through the network in one topological pass.

        Resets node.gas_mixture.eos_composition_tmp to the start-of-solve
        composition before propagating, then overwrites it with the new
        flow-weighted result for each node that has inflow.

        Returns
        -------
        nodal_composition_matrix : np.ndarray, shape (n_species, n_nodes)
            Column i is the flow-weighted inlet composition at simulation node i.
            Columns with no inflow are NaN.
        """
        network = self.network

        if self._start_compositions is None:
            self.record_start_compositions()

        # Reset tmp to the start-of-solve composition so that source nodes
        # (no incoming flow) keep their own composition.
        for node_id, node in network.nodes.items():
            node.gas_mixture.eos_composition_tmp = self._start_compositions[node_id].copy()

        # Restore the start-of-step batch state so it is not advanced more
        # than once per time step. outflow_composition (the gas ahead of the
        # front-most batch) and the direction the state is stored in are part
        # of it: a candidate iterate may push a batch across the outlet or
        # reverse the flow, and a later iterate must not inherit that.
        if self.tracking_method == "batch_tracking" and network.pipelines is not None:
            self._initial_fill_compositions = {}
            for i, pipeline in network.pipelines.items():
                locations, compositions, gas_ahead, direction, initial = (
                    self.cached_batch_information[i]
                )
                if initial is not None:
                    self._initial_fill_compositions.update(initial)
                pipeline.batch_location_history = locations[:]
                pipeline.composition_history = compositions[:]
                pipeline.outflow_composition = (
                    None if gas_ahead is None else np.array(gas_ahead, copy=True)
                )
                pipeline.batch_direction = direction

        if self.tracking_method not in ("simple_mixing", "no_mixing", "batch_tracking"):
            raise ValueError(f"Unknown tracking method: {self.tracking_method!r}")
        nodal_composition = self._propagate()

        # Write result into node tmp compositions.
        # Skip non-junction nodes (reference / shortpipe-inlet) — their
        # composition is defined by the supply source and must not be
        # overwritten by any transient inflow during Newton iterations.
        non_junction = network.non_junction_nodes
        for sim_idx in range(nodal_composition.shape[1]):
            col = nodal_composition[:, sim_idx]
            if not np.any(np.isnan(col)):
                node_id = network.simulation_node_index_to_node_id(sim_idx)
                if node_id in non_junction:
                    continue
                network.nodes[node_id].gas_mixture.eos_composition_tmp = col

        return nodal_composition

    # ------------------------------------------------------------------
    # Flow direction
    # ------------------------------------------------------------------

    def _flow_sign(self, connection) -> int:
        """Direction of transport through a connection.

        Derived from the flow rate, not the velocity: ShortPipe and Compressor
        report a velocity of zero (and have no such attribute at all before the
        first solve) whatever the sign of their flow, so a velocity-based test
        silently treats every reverse pass-through as forward.  Velocity is
        still the right quantity for batch displacement inside a pipeline, and
        is read separately there.
        """
        rate = getattr(connection, "flow_rate", None)
        if rate is None:
            rate = getattr(connection, "flow_velocity", None)
        if rate is None or rate == 0:
            return 0
        if not np.isfinite(rate):
            raise ValueError(
                f"Connection has a non-finite flow rate/velocity: {rate!r}"
            )
        return 1 if rate >= 0 else -1

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------

    def _seed_nodal_supplies(self, composition_sum, flow_sum) -> None:
        """Add the gas injected at junction nodes to their mixing sums.

        A junction with a negative nodal flow (a supply entered as negative
        demand, e.g. storage withdrawal, an import or a production site)
        injects its own gas (Node.supply_gas_mixture). It mixes with whatever
        the pipes bring, so it is counted before the edges are processed; the
        node's composition starts as that gas, so that a pure source passes it
        on and edges into the node dilute it. Reference and shortpipe-inlet
        nodes keep their fixed composition and are not seeded.
        """
        network = self.network
        non_junction = network.non_junction_nodes
        for node_id, node in network.nodes.items():
            if node_id in non_junction:
                continue
            supply = node.volumetric_flow
            if supply is None or not supply < 0:
                continue
            composition = node.supply_gas_mixture.eos_composition
            idx = network.node_id_to_simulation_node_index(node_id)
            composition_sum[:, idx] += composition * -supply
            flow_sum[idx] += -supply
            node.gas_mixture.eos_composition_tmp = np.array(composition, copy=True)

    def _batch_delivery(self, connection, downstream_id):
        """Batch state of a pipe expressed for its current flow direction, and
        the gas it delivers in this step as ``A + w * x_in`` (x_in: the gas
        entering during the step).

        Returns (A, w, state); ``state`` is what _advance_batches needs.
        """
        velocity = connection.flow_velocity or 0.0
        direction = 1 if velocity >= 0 else -1

        # The gas ahead of the front-most batch is the pipe's own, kept in
        # outflow_composition. It must not be the downstream node's
        # composition (that already contains anything injected there, so
        # an electrolyzer feeding the node would reappear as this pipe's
        # discharge). A pipe without a batch state yet is taken to be
        # filled with the gas its discharge-end node held at the start of
        # the time step (snapshot_batch_state).
        if connection.outflow_composition is None:
            gas_ahead = self._initial_fill_compositions[downstream_id]
            stored_direction = None
        else:
            gas_ahead = connection.outflow_composition
            stored_direction = getattr(connection, "batch_direction", None)
        compositions = list(connection.composition_history)
        # Express the stored state for the current direction before anything
        # reads it, so that the delivered gas is that at the physical
        # discharge end after a reversal.
        if velocity and stored_direction is not None and stored_direction != direction:
            compositions, gas_ahead = reorient_batches(
                compositions, gas_ahead, stored_direction, direction
            )
        gas_ahead = np.asarray(gas_ahead, dtype=float)
        locations = list(connection.batch_location_history)

        def delivered(inflow):
            # Gas delivered to the downstream node in this step; see
            # Network.simulation(batch_outflow=...). Both are affine in the
            # inflow composition.
            if getattr(self.network, "batch_outflow", "end_of_step") == "time_averaged":
                return np.asarray(averaged_batch_outflow(
                    self.time_step, velocity, connection.length, inflow,
                    gas_ahead, locations, compositions,
                ), dtype=float)
            return np.asarray(batch_tracking(
                self.time_step, velocity, connection.length, inflow,
                gas_ahead, locations, compositions,
            )[2], dtype=float)

        constant = delivered(np.zeros(_N_SPECIES))
        weight = float(delivered(np.ones(_N_SPECIES))[0] - constant[0])
        if abs(weight) < 1e-15:
            weight = 0.0
        return constant, weight, (velocity, direction, gas_ahead, locations, compositions)

    def _edge_delivery(self, connection, downstream_id):
        """Gas delivered by a connection with flow, as ``A + w * x_upstream``.
        Returns (A, w, batch state or None)."""
        if not isinstance(connection, Pipeline) or self.tracking_method == "simple_mixing":
            return np.zeros(_N_SPECIES), 1.0, None
        if self.tracking_method == "no_mixing":
            # The pipe leaves its contents alone, so it discharges whatever
            # was already at its downstream end. Read the start-of-solve
            # composition: feeding the running mixture back makes the
            # receiving node its own input and produces artificial drift.
            return np.asarray(self._start_compositions[downstream_id], dtype=float), 0.0, None
        return self._batch_delivery(connection, downstream_id)

    def _propagate(self) -> np.ndarray:
        """
        Solve the mixing equations (see the class docstring) and, with batch
        tracking, advance the batches.

        Returns
        -------
        nodal_composition_matrix : np.ndarray, shape (n_species, n_nodes)
            Column i is the flow-weighted composition of the gas arriving at
            simulation node i (inflows and the node's own supply). Columns
            with no inflow are NaN.
        """
        network = self.network
        n_nodes = network.get_simulation_node_count()
        non_junction = network.non_junction_nodes
        index = network.node_id_to_simulation_node_index

        composition_sum = np.zeros((_N_SPECIES, n_nodes))
        flow_sum = np.zeros(n_nodes)
        self._seed_nodal_supplies(composition_sum, flow_sum)

        incoming = {}  # downstream node -> [(flow, A, w, upstream node, connection)]
        batch_pipes = []  # (connection, upstream node, state)
        for connection in network.connections.values():
            flow_rate = connection.flow_rate
            if not flow_rate:
                connection.delivered_composition = None
                continue
            if self._flow_sign(connection) >= 0:
                upstream_id, downstream_id = connection.inlet_index, connection.outlet_index
            else:
                upstream_id, downstream_id = connection.outlet_index, connection.inlet_index
            constant, weight, state = self._edge_delivery(connection, downstream_id)
            abs_flow = abs(flow_rate)
            incoming.setdefault(downstream_id, []).append(
                (abs_flow, constant, weight, upstream_id, connection)
            )
            flow_sum[index(downstream_id)] += abs_flow
            if state is not None:
                batch_pipes.append((connection, upstream_id, state))

        # Junctions that receive gas are unknown; every other node keeps its
        # gas (eos_composition_tmp: start-of-solve, supply or fixed).
        unknown = [
            node_id for node_id in network.nodes
            if node_id not in non_junction and flow_sum[index(node_id)] > 0
        ]
        unknown_set = set(unknown)
        gas = {
            node_id: np.asarray(node.gas_mixture.eos_composition_tmp, dtype=float)
            for node_id, node in network.nodes.items()
            if node_id not in unknown_set
        }

        coupling = nx.DiGraph()
        coupling.add_nodes_from(unknown)
        for downstream_id in unknown:
            for _, _, weight, upstream_id, _ in incoming.get(downstream_id, ()):
                if weight > 0 and upstream_id in unknown_set:
                    coupling.add_edge(upstream_id, downstream_id)

        condensed = nx.condensation(coupling)
        for component in nx.topological_sort(condensed):
            members = list(condensed.nodes[component]["members"])
            self._solve_mixing(members, incoming, composition_sum, flow_sum, gas)

        for node_id in unknown:
            network.nodes[node_id].gas_mixture.eos_composition_tmp = gas[node_id]

        # Composition of the gas arriving at each node with inflow (reported
        # also for reference and shortpipe-inlet nodes, whose own gas is fixed).
        # Each connection records the gas it delivers in this step.
        for downstream_id, edges in incoming.items():
            i = index(downstream_id)
            for flow, constant, weight, upstream_id, connection in edges:
                delivered = constant + weight * gas[upstream_id]
                connection.delivered_composition = delivered
                composition_sum[:, i] += flow * delivered

        for connection, upstream_id, state in batch_pipes:
            self._advance_batches(connection, gas[upstream_id], state)

        with np.errstate(divide="ignore", invalid="ignore"):
            nodal_composition = np.where(
                flow_sum > 0,
                composition_sum / flow_sum,
                np.nan,
            )
        return nodal_composition

    def _solve_mixing(self, members, incoming, supply_sum, flow_sum, gas):
        """Gas at the junctions of one strongly connected component, given the
        gas of every node upstream of it.

        For each member v: F_v x_v - sum(q w x_u, u in component)
        = supply_v + sum(q A) + sum(q w x_u, u known), with F_v the total inflow.
        """
        index = self.network.node_id_to_simulation_node_index
        local = {node_id: k for k, node_id in enumerate(members)}
        n = len(members)
        matrix = np.zeros((n, n))
        rhs = np.zeros((n, _N_SPECIES))
        for node_id, k in local.items():
            i = index(node_id)
            matrix[k, k] += flow_sum[i]
            rhs[k] += supply_sum[:, i]
            for flow, constant, weight, upstream_id, _ in incoming.get(node_id, ()):
                rhs[k] += flow * constant
                if weight == 0:
                    continue
                if upstream_id in local:
                    matrix[k, local[upstream_id]] -= flow * weight
                else:
                    rhs[k] += flow * weight * gas[upstream_id]

        # In a closed component all inflows are internal and fully
        # coupled. No supply, upstream feed or retained inventory contributes
        # to rhs. For valid nonnegative mixtures this is exactly rhs == 0.
        # The nullspace consists of constant compositions. Project the start
        # state onto it directly, even if roundoff gives a nonzero LU pivot.
        if (n > 1 or matrix[0, 0] == 0) and not np.any(rhs):
            start = np.asarray([self._start_compositions[m] for m in members], dtype=float)
            solution = np.broadcast_to(start.mean(axis=0), rhs.shape)
        elif n == 1:
            solution = rhs / matrix[0, 0]
        else:
            solution = np.linalg.solve(matrix, rhs)
        if n > 1 and (not np.isfinite(solution).all()
                      or np.min(solution) < -1e-10
                      or np.max(np.abs(solution.sum(axis=1) - 1.0)) > 1e-8):
            raise ValueError(f"Invalid mixing solution for junctions {members}")
        for node_id, k in local.items():
            gas[node_id] = solution[k]

    def _advance_batches(self, connection, inflow, state):
        """Advance a pipe's batches by one time step from the start-of-step
        state, admitting gas of the upstream node's composition."""
        velocity, direction, gas_ahead, locations, compositions = state
        (
            connection.batch_location_history,
            connection.composition_history,
            outflow,
        ) = batch_tracking(
            self.time_step,
            velocity,
            connection.length,
            np.array(inflow, copy=True),
            gas_ahead,
            locations,
            compositions,
        )
        connection.outflow_composition = outflow
        if velocity:
            connection.batch_direction = direction
