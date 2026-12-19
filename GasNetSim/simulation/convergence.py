"""Read-only convergence checks on a finalized network."""

import numpy as np



def max_abs_residual(residual):
    """Return infinity for a non-finite residual, rather than accepting it."""
    if hasattr(residual, "get"):
        residual = residual.get()  # CuPy array from the optional CUDA path
    values = np.asarray(residual, dtype=float)
    if not np.all(np.isfinite(values)):
        return np.inf
    return float(np.max(np.abs(values))) if values.size else 0.0


def nodal_balance_residual(network):
    """Junction target minus inflow, using the flows actually returned."""
    inflow = np.zeros(network.get_simulation_node_count())
    for connection in network.connections.values():
        rate = float(connection.flow_rate)
        inlet = network.node_id_to_simulation_node_index(connection.inlet_index)
        outlet = network.node_id_to_simulation_node_index(connection.outlet_index)
        inflow[inlet] -= rate
        inflow[outlet] += rate

    non_junction = set(network.non_junction_nodes)
    return np.array([
        float(node.volumetric_flow)
        - inflow[network.node_id_to_simulation_node_index(node_id)]
        for node_id, node in network.nodes.items()
        if node_id not in non_junction
    ], dtype=float)


def nonpositive_pressure_nodes(network):
    """Ids of nodes whose absolute pressure is not positive (or not a number).

    The pipe laws contain only squared pressures, so a pressure field with
    negative entries can satisfy every equation; it is not a physical state.
    """
    nodes = getattr(network, "nodes", None) or {}
    return [
        node_id for node_id, node in nodes.items()
        if node.pressure is not None and not node.pressure > 0
    ]


def reverse_flow_compressors(network, tol):
    """Ids of compressors whose flow runs from outlet to inlet by more than
    ``tol`` (sm3/s).

    A compressor raises the pressure in its own direction only; gas cannot
    pass it backwards. A solution that needs reverse flow (e.g. supply only
    downstream of the compressor) is not a valid operating point.
    """
    compressors = getattr(network, "compressors", None) or {}
    return [
        compressor_id for compressor_id, compressor in compressors.items()
        if compressor.flow_rate is not None and compressor.flow_rate < -tol
    ]


MIXING_TOLERANCE = 1e-6  # mole fraction
MIXING_MIN_FLOW = 1e-6  # sm3/s; smaller flows carry no composition


def max_mixing_residual(network):
    """Largest deviation of a node's composition from the mix of its inflows.

    With instantaneous mixing (``simple_mixing``) the gas at every node is the
    flow-weighted mean of the gas arriving through its connections plus its own
    supply. This holds for any physically consistent state; the composition
    tracker only reaches it when the flow directions are acyclic, so a
    violation marks a state whose compositions do not belong to its flows.
    Reference nodes and nodes without inflow are skipped, as are flows below
    ``MIXING_MIN_FLOW`` (numerically zero flows, e.g. -1e-13 sm3/s into a dead
    end, carry no gas). Mole fractions.
    """
    inflow = {node_id: [] for node_id in network.nodes}
    for connection in network.connections.values():
        rate = float(connection.flow_rate or 0.0)
        if abs(rate) < MIXING_MIN_FLOW:
            continue
        upstream, downstream = (
            (connection.inlet_index, connection.outlet_index)
            if rate > 0
            else (connection.outlet_index, connection.inlet_index)
        )
        inflow[downstream].append((abs(rate), upstream))

    worst = 0.0
    for node_id, node in network.nodes.items():
        if node_id in network.reference_nodes or not inflow[node_id]:
            continue
        total = sum(rate for rate, _ in inflow[node_id])
        mixed = sum(
            rate * np.asarray(network.nodes[up].gas_mixture.eos_composition, dtype=float)
            for rate, up in inflow[node_id]
        )
        supply = -float(node.volumetric_flow) if (node.volumetric_flow or 0.0) < 0 else 0.0
        if supply >= MIXING_MIN_FLOW:
            mixed = mixed + supply * np.asarray(node.supply_gas_mixture.eos_composition, dtype=float)
            total += supply
        own = np.asarray(node.gas_mixture.eos_composition, dtype=float)
        worst = max(worst, float(np.max(np.abs(mixed / total - own))))
    return worst
