"""Nodal pressures linked by compressor ratios.

A compressor holds a fixed ratio between its end pressures,
p_outlet = r * p_inlet. Nodes joined by compressors (directly or through a
chain of them) form a group whose pressures are all fixed multiples of one
anchor pressure, p_i = factor_i * p_anchor. The formulations use the anchors
as unknowns instead of the individual pressures, so the ratios hold exactly
at every iterate: there is no pressure-ratio residual (in Pa) next to the flow
residuals (in sm3/s), and no tolerance has to relate the two.

A group that contains a fixed-pressure (non-junction) node has no anchor: its
pressures follow from that node's. Every other group has one anchor. A node
without compressors is a group of its own with factor 1.

The compressor flows are not functions of the pressures. Each node of a group
balances through them, so a group with k compressors has k flows to find:
PressureFlowProblem keeps them as unknowns; PressureProblem sums the balances
of each group (the compressor flows cancel in the sum) and recovers the flows
from the individual balances (compressor_flows).
"""

import numpy as np

from GasNetSim.components.compressor import Compressor


class CompressorPressureGroups:
    """Groups of nodes whose pressures are linked by compressor ratios.

    Parameters
    ----------
    network : Network
    fixed_node_ids : iterable
        Ids of the nodes with fixed pressure (reference nodes and other
        non-junction nodes).
    unknown_sim_indices : sequence of int
        Simulation indices of the nodes whose pressures the formulation would
        otherwise solve for (its junctions). A group of only other nodes, such
        as an idle dead end that the formulation reconstructs itself, gets no
        anchor.
    """

    def __init__(self, network, fixed_node_ids, unknown_sim_indices):
        index = network.node_id_to_simulation_node_index
        n = network.get_simulation_node_count()
        fixed_sim = {index(i) for i in fixed_node_ids}
        unknown = set(unknown_sim_indices)

        self.compressors = [
            c for c in network.connections.values() if type(c) is Compressor
        ]
        self._ends = [
            (index(c.inlet_index), index(c.outlet_index)) for c in self.compressors
        ]

        neighbours = [[] for _ in range(n)]
        for c, (u, v) in zip(self.compressors, self._ends):
            ratio = float(c.compression_ratio)
            if not np.isfinite(ratio) or ratio <= 0:
                raise ValueError(
                    f"Compressor {c.compressor_index} has compression ratio "
                    f"{c.compression_ratio!r}; it must be a positive number."
                )
            if u == v:
                raise ValueError(
                    f"Compressor {c.compressor_index} connects node "
                    f"{c.inlet_index} to itself."
                )
            neighbours[u].append((v, ratio))
            neighbours[v].append((u, 1.0 / ratio))

        group = np.full(n, -1)
        factor = np.ones(n)
        members = []
        for start in range(n):
            if group[start] >= 0:
                continue
            g = len(members)
            group[start] = g
            nodes, stack, n_links = [start], [start], 0
            while stack:
                a = stack.pop()
                for b, ratio in neighbours[a]:
                    n_links += 1
                    if group[b] < 0:
                        group[b] = g
                        factor[b] = factor[a] * ratio
                        nodes.append(b)
                        stack.append(b)
            if n_links // 2 >= len(nodes):
                ids = sorted(network.simulation_node_index_to_node_id(i) for i in nodes)
                raise ValueError(
                    f"Compressors form a closed loop, or run in parallel, "
                    f"between nodes {ids}; how the flow divides between them "
                    "is undetermined. Model parallel units as one compressor."
                )
            members.append(nodes)

        self._group = group
        self.factor = factor
        self.members = members

        # Each group: the fixed node its pressures follow from, or an anchor
        # column. A group of only non-unknown nodes gets neither.
        self._fixed_node = [None] * len(members)
        self._col = np.full(len(members), -1)
        n_free = 0
        for g, nodes in enumerate(members):
            fixed = [i for i in nodes if i in fixed_sim]
            if len(fixed) > 1:
                ids = sorted(network.simulation_node_index_to_node_id(i) for i in fixed)
                raise ValueError(
                    f"Fixed-pressure nodes {ids} are linked only by compressors, "
                    "so the flow through them is undetermined."
                )
            if fixed:
                self._fixed_node[g] = fixed[0]
            elif any(i in unknown for i in nodes):
                self._col[g] = n_free
                n_free += 1
        self.n_free = n_free

    @property
    def has_compressors(self):
        return bool(self.compressors)

    def column(self, sim_idx):
        """Anchor column of a node's pressure, or -1 if it has none."""
        return int(self._col[self._group[sim_idx]])

    def expand(self, anchors, p_full):
        """Pressures of all group members from the anchors and the fixed
        pressures already in p_full. Returns p_full, modified in place."""
        for g, nodes in enumerate(self.members):
            fixed = self._fixed_node[g]
            if fixed is not None:
                base = p_full[fixed] / self.factor[fixed]
            elif self._col[g] >= 0:
                base = anchors[self._col[g]]
            else:
                continue
            for i in nodes:
                p_full[i] = self.factor[i] * base
        return p_full

    def anchors(self, p_full):
        """Anchor pressures closest to p_full (least squares per group), for
        a start point that need not satisfy the ratios."""
        x = np.zeros(self.n_free)
        for g, nodes in enumerate(self.members):
            col = self._col[g]
            if col < 0:
                continue
            f = self.factor[nodes]
            p = np.array([p_full[i] for i in nodes], dtype=float)
            x[col] = float(f @ p / (f @ f))
        return x

    def row_sum_matrix(self, row_sim_indices):
        """S (n_free x rows): sums the balances of each anchored group.
        Rows of nodes in groups without an anchor are dropped (the balance of
        a group that follows a fixed node closes through that node)."""
        s = np.zeros((self.n_free, len(row_sim_indices)))
        for k, i in enumerate(row_sim_indices):
            col = self.column(i)
            if col >= 0:
                s[col, k] = 1.0
        return s

    def expansion_matrix(self, col_sim_indices):
        """T (columns x n_free): d p_i / d p_anchor = factor_i."""
        t = np.zeros((len(col_sim_indices), self.n_free))
        for k, i in enumerate(col_sim_indices):
            col = self.column(i)
            if col >= 0:
                t[k, col] = self.factor[i]
        return t

    def compressor_flows(self, imbalance, balance_sim_indices):
        """Compressor flows that best close the nodal balances.

        ``imbalance`` (over all simulation nodes) is the demand minus the net
        inflow through all other connections, i.e. what the compressors must
        bring in. Only nodes in ``balance_sim_indices`` (the junctions) count;
        fixed-pressure nodes take up the rest. Exact where the group balances
        are closed (at a solution); least squares otherwise.
        """
        if not self.compressors:
            return np.zeros(0)
        rows = sorted({i for uv in self._ends for i in uv} & set(balance_sim_indices))
        if not rows:
            return np.zeros(len(self.compressors))
        position = {i: k for k, i in enumerate(rows)}
        a = np.zeros((len(rows), len(self.compressors)))
        for c, (u, v) in enumerate(self._ends):
            if u in position:
                a[position[u], c] = -1.0
            if v in position:
                a[position[v], c] = 1.0
        b = np.array([imbalance[i] for i in rows], dtype=float)
        return np.linalg.lstsq(a, b, rcond=None)[0]
