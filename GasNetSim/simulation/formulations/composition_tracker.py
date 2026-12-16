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
    """Flow directions form a cycle, so no topological order exists."""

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

    Responsibilities
    ----------------
    - Build and cache the topological edge order (based on flow directions).
    - Propagate composition through the network in a single pass per call,
      eliminating the while-loop in the original calculate_nodal_inflow_states.
    - Return the nodal composition matrix and update node.gas_mixture.eos_composition_tmp.

    Caching
    -------
    The topological order is rebuilt only when the sign of flow_rate changes
    on any edge, including transitions to or from zero. For most Newton
    iterations the cached order is reused, saving one full NetworkX graph
    construction per iteration.

    Single-pass correctness
    -----------------------
    With edges processed in topological order, every edge upstream of a node is
    processed before any edge downstream of that node. After the last incoming
    edge to a node is processed, the node's composition is immediately finalised
    and available to downstream edges — so one pass is always sufficient.

    For batch_tracking the outflow composition depends on the stored batch
    history, not just the upstream node composition, so the same single-pass
    applies: each edge's batch state is advanced exactly once per call.
    """

    def __init__(self, network, tracking_method: str, time_step: int,
                 cached_batch_information: dict, start_compositions=None):
        self.network = network
        self.tracking_method = tracking_method
        self.time_step = time_step
        self.cached_batch_information = cached_batch_information  # may be {}

        # Cached topological edge order and the flow-direction fingerprint used
        # to detect when a pipe reversal requires a rebuild.
        self._cached_edge_order: list | None = None
        self._cached_flow_signs: dict = {}  # conn_id → -1 | 0 | 1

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

        edge_order = self._get_edge_order()

        if self.tracking_method == "simple_mixing":
            nodal_composition = self._propagate_simple_mixing(edge_order)
        elif self.tracking_method == "no_mixing":
            nodal_composition = self._propagate_no_mixing(edge_order)
        elif self.tracking_method == "batch_tracking":
            nodal_composition = self._propagate_batch_tracking(edge_order)
        else:
            raise ValueError(f"Unknown tracking method: {self.tracking_method!r}")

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
    # Topological order (cached)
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

    def _flow_directions_changed(self) -> bool:
        current_flow_signs = {
            conn_id: self._flow_sign(connection)
            for conn_id, connection in self.network.connections.items()
        }
        return current_flow_signs != self._cached_flow_signs

    def _get_edge_order(self) -> list:
        if self._cached_edge_order is None or self._flow_directions_changed():
            try:
                self._rebuild_edge_order()
            except FlowCycleError:
                # An intermediate Newton iterate can carry circular flows that the
                # converged state does not; aborting the solve there would end
                # the time step. Keep the previous order (compositions of the
                # previous iterate) until the flows are acyclic again.
                if self._cached_edge_order is None:
                    raise
                logger.debug("Flow directions form a cycle; keeping previous order.")
        return self._cached_edge_order

    def _rebuild_edge_order(self):
        connections = self.network.connections
        G = nx.MultiDiGraph()
        edge_index = {}

        for conn_id, connection in connections.items():
            # Propagation skips zero-flow connections, so they must not appear
            # in the ordering graph either: a loop of idle pipes otherwise
            # raises a cycle error despite carrying no composition at all.
            if self._flow_sign(connection) == 0:
                continue
            sign = self._flow_sign(connection)
            if sign >= 0:
                u, v = connection.inlet_index, connection.outlet_index
            else:
                u, v = connection.outlet_index, connection.inlet_index
            G.add_edge(u, v, key=conn_id)
            edge_index[(u, v, conn_id)] = conn_id

        if not nx.is_directed_acyclic_graph(G):
            raise FlowCycleError(
                "Flow directions form a cycle — cannot determine topological order. "
                "Check for bidirectional flow loops."
            )

        edge_order = []
        for node in nx.topological_sort(G):
            for successor in G.successors(node):
                for key in G.get_edge_data(node, successor):
                    edge_order.append(edge_index[(node, successor, key)])

        self._cached_edge_order = edge_order
        self._cached_flow_signs = {
            conn_id: self._flow_sign(c)
            for conn_id, c in connections.items()
        }
        logger.debug("Rebuilt topological edge order (%d edges).", len(edge_order))

    # ------------------------------------------------------------------
    # Propagation strategies (all single-pass)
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

    def _propagate_simple_mixing(self, edge_order: list) -> np.ndarray:
        """
        Flow-weighted mixing: outflow composition = upstream node composition.

        One pass is sufficient because the upstream node's tmp composition is
        finalised before any downstream edge is processed (topological order).
        """
        network = self.network
        n_nodes = network.get_simulation_node_count()
        non_junction = network.non_junction_nodes

        composition_sum = np.zeros((_N_SPECIES, n_nodes))
        flow_sum = np.zeros(n_nodes)
        self._seed_nodal_supplies(composition_sum, flow_sum)

        for conn_id in edge_order:
            connection = network.connections[conn_id]
            flow_rate = connection.flow_rate
            if not flow_rate:
                continue

            if self._flow_sign(connection) >= 0:
                upstream_id = connection.inlet_index
                downstream_id = connection.outlet_index
            else:
                upstream_id = connection.outlet_index
                downstream_id = connection.inlet_index

            outflow_comp = (
                network.nodes[upstream_id].gas_mixture.eos_composition_tmp
            )
            abs_flow = abs(flow_rate)
            ds_idx = network.node_id_to_simulation_node_index(downstream_id)

            composition_sum[:, ds_idx] += outflow_comp * abs_flow
            flow_sum[ds_idx] += abs_flow

            # Immediately finalise downstream node so edges further downstream
            # see the correct composition — but never overwrite a reference /
            # shortpipe-inlet node, whose composition is fixed by the supply.
            if downstream_id not in non_junction:
                network.nodes[downstream_id].gas_mixture.eos_composition_tmp = (
                    composition_sum[:, ds_idx] / flow_sum[ds_idx]
                )

        with np.errstate(divide="ignore", invalid="ignore"):
            nodal_composition = np.where(
                flow_sum > 0,
                composition_sum / flow_sum,
                np.nan,
            )
        return nodal_composition

    def _propagate_no_mixing(self, edge_order: list) -> np.ndarray:
        """
        No mixing: for Pipelines, the edge's outflow is the downstream node's
        current composition (pipe does not mix contents). For non-Pipeline
        connections (ShortPipe / Compressor / Resistance) the edge always
        carries the upstream composition — matching the inline semantics
        where ShortPipe/Compressor cache outflow_composition = inlet composition
        at construction.

        Pipeline outflow is fixed for the duration of the pass. Non-Pipeline
        connections pass through the upstream node composition. Because the
        edges are topologically ordered, immediately finalising each downstream
        node makes a single pass sufficient even for chains of pass-through
        connections.
        """
        network = self.network
        n_nodes = network.get_simulation_node_count()
        non_junction = network.non_junction_nodes

        composition_sum = np.zeros((_N_SPECIES, n_nodes))
        flow_sum = np.zeros(n_nodes)
        self._seed_nodal_supplies(composition_sum, flow_sum)

        for conn_id in edge_order:
            connection = network.connections[conn_id]
            flow_rate = connection.flow_rate
            if not flow_rate:
                continue

            if self._flow_sign(connection) >= 0:
                upstream_id = connection.inlet_index
                downstream_id = connection.outlet_index
            else:
                upstream_id = connection.outlet_index
                downstream_id = connection.inlet_index

            if isinstance(connection, Pipeline):
                # The pipe leaves its contents alone, so it discharges whatever
                # was already at its downstream end. Read the start-of-solve
                # composition: feeding the running mixture back makes the
                # receiving node its own input and produces artificial drift.
                outflow_comp = self._start_compositions[downstream_id]
            else:
                outflow_comp = (
                    network.nodes[upstream_id].gas_mixture.eos_composition_tmp
                )

            abs_flow = abs(flow_rate)
            ds_idx = network.node_id_to_simulation_node_index(downstream_id)
            composition_sum[:, ds_idx] += outflow_comp * abs_flow
            flow_sum[ds_idx] += abs_flow

            if downstream_id not in non_junction:
                network.nodes[downstream_id].gas_mixture.eos_composition_tmp = (
                    composition_sum[:, ds_idx] / flow_sum[ds_idx]
                )

        with np.errstate(divide="ignore", invalid="ignore"):
            nodal_composition = np.where(
                flow_sum > 0,
                composition_sum / flow_sum,
                np.nan,
            )

        return nodal_composition

    def _propagate_batch_tracking(self, edge_order: list) -> np.ndarray:
        """
        Batch tracking: advance each pipe's batch state and accumulate
        outflow compositions into downstream nodes.
        """
        network = self.network
        n_nodes = network.get_simulation_node_count()
        composition_sum = np.zeros((_N_SPECIES, n_nodes))
        flow_sum = np.zeros(n_nodes)
        self._seed_nodal_supplies(composition_sum, flow_sum)

        for conn_id in edge_order:
            connection = network.connections[conn_id]
            # ShortPipe / Compressor / Resistance are pass-through: they
            # contribute the upstream composition to the downstream node.
            if not isinstance(connection, Pipeline):
                flow_rate = connection.flow_rate
                if not flow_rate:
                    continue
                if self._flow_sign(connection) >= 0:
                    upstream_id = connection.inlet_index
                    downstream_id = connection.outlet_index
                else:
                    upstream_id = connection.outlet_index
                    downstream_id = connection.inlet_index
                outflow_comp = (
                    network.nodes[upstream_id].gas_mixture.eos_composition_tmp
                )
                abs_flow = abs(flow_rate)
                ds_idx = network.node_id_to_simulation_node_index(downstream_id)
                composition_sum[:, ds_idx] += outflow_comp * abs_flow
                flow_sum[ds_idx] += abs_flow
                if downstream_id not in network.non_junction_nodes:
                    network.nodes[downstream_id].gas_mixture.eos_composition_tmp = (
                        composition_sum[:, ds_idx] / flow_sum[ds_idx]
                    )
                continue

            flow_rate = connection.flow_rate
            sign = self._flow_sign(connection)
            velocity = connection.flow_velocity or 0.0

            if sign >= 0:
                upstream_id = connection.inlet_index
                downstream_id = connection.outlet_index
            else:
                upstream_id = connection.outlet_index
                downstream_id = connection.inlet_index
            inflow_comp = network.nodes[upstream_id].gas_mixture.eos_composition_tmp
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
            # Express the stored state for the current direction before
            # anything reads it, so that the time-averaged outflow sees the
            # gas at the physical discharge end after a reversal.
            if velocity and stored_direction is not None and stored_direction != direction:
                compositions, gas_ahead = reorient_batches(
                    connection.composition_history, gas_ahead, stored_direction, direction
                )
                connection.composition_history = compositions
            gas_ahead = np.asarray(gas_ahead, dtype=float)

            # Gas delivered to the downstream node in this step (from the
            # start-of-step state); see Network.simulation(batch_outflow=...).
            if getattr(network, "batch_outflow", "end_of_step") == "time_averaged":
                delivered_comp = averaged_batch_outflow(
                    self.time_step,
                    velocity,
                    connection.length,
                    inflow_comp,
                    gas_ahead,
                    connection.batch_location_history,
                    connection.composition_history,
                )
            else:
                delivered_comp = None

            (
                connection.batch_location_history,
                connection.composition_history,
                outflow_comp,
            ) = batch_tracking(
                self.time_step,
                velocity,
                connection.length,
                inflow_comp,
                gas_ahead,
                connection.batch_location_history,
                connection.composition_history,
            )
            connection.outflow_composition = outflow_comp
            if velocity:
                connection.batch_direction = direction
            if delivered_comp is None:
                delivered_comp = outflow_comp

            if not flow_rate:
                continue

            abs_flow = abs(flow_rate)
            ds_idx = network.node_id_to_simulation_node_index(downstream_id)
            composition_sum[:, ds_idx] += delivered_comp * abs_flow
            flow_sum[ds_idx] += abs_flow
            if downstream_id not in network.non_junction_nodes:
                network.nodes[downstream_id].gas_mixture.eos_composition_tmp = (
                    composition_sum[:, ds_idx] / flow_sum[ds_idx]
                )
            # Finalise the downstream node so edges further downstream see it.
            # Safe because the edge order groups edges by source node in
            # topological order -- every edge into a node is processed before any
            # edge out of it -- and because the edge rule above reads only this
            # pipe's own state, never the node it discharges into.

        with np.errstate(divide="ignore", invalid="ignore"):
            nodal_composition = np.where(
                flow_sum > 0,
                composition_sum / flow_sum,
                np.nan,
            )
        return nodal_composition
