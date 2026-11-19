"""Physics-level tests for nodal composition tracking.

These exercise ``CompositionTracker`` through a real network solve, which the
existing ``test_batch_tracking.py`` does not: that module tests the
``batch_tracking()`` helper in isolation, so a tracker that reported the pure
source composition at every junction still passed all of it.

The checks here are independent of the implementation:

* transport delay must equal L / v (analytic),
* a junction must report the flow-weighted mixture of its inflows,
* batch tracking and simple mixing must agree once the network is at steady
  state, because the transport delay has washed out by then,
* hydrogen must be conserved: what leaves equals what entered.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns

H2_INDEX = 14


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

NODE_HEADER = (
    "id;node_index;pressure_pa;flow_sm3_per_s;flow_MW;altitude_m;temperature_k;"
    "gas_composition;node_type;flow_type;longitude;latitude;nuts_id_3;country_code"
)
PIPE_HEADER = (
    "pipeline_index;inlet_index;outlet_index;name;inlet_country;outlet_country;"
    "source_id;diameter_m;length_m;is_bothDirection;max_cap_M_m3_per_d;"
    "max_pressure_bar;inlet_latitude;inlet_longitude;outlet_latitude;"
    "outlet_longitude;nuts_id_3_in;nuts_id_3_out"
)


def _write_network(tmp: Path, nodes: list[str], pipes: list[str]) -> dict:
    (tmp / "nodes.csv").write_text("\n".join([NODE_HEADER, *nodes]) + "\n")
    (tmp / "pipelines.csv").write_text("\n".join([PIPE_HEADER, *pipes]) + "\n")
    return {"nodes": tmp / "nodes.csv", "pipelines": tmp / "pipelines.csv"}


def _node(index, *, pressure=None, flow=None, composition="{'methane': 1.0}",
          node_type="volumetric", lon=6.0):
    return (
        f"N{index};{index};{'' if pressure is None else pressure};"
        f"{'' if flow is None else flow};;0;288.15;{composition};{node_type};"
        f"volumetric;{lon};51.0;DEA1A;DE"
    )


def _pipe(index, inlet, outlet, *, diameter=0.5, length=30000):
    return (
        f"{index};{inlet};{outlet};P{index};DE;DE;S{index};{diameter};{length};"
        f"0;20;80;51.0;6.0;51.0;6.1;DEA1A;DEA1A"
    )


def _h2(gas_mixture) -> float:
    composition = gas_mixture.composition
    if isinstance(composition, dict):
        return float(composition.get("hydrogen", 0.0))
    return float(np.asarray(composition).reshape(-1)[H2_INDEX])


def _advance(network, hours, tracking_method, time_step=3600):
    """Run `hours` sequential snapshots, carrying state between them."""
    states = []
    for hour in range(hours):
        network.pressure_prev = None if hour == 0 else network.save_pressure_values()
        network.run_initialization = hour == 0
        if network.pressure_prev is not None:
            network.assign_pressure_values(network.pressure_prev)
        network = gns.run_snapshot(
            network, tol=0.1, max_iter=300, tracking_method=tracking_method,
            time_step=time_step, underrelaxation_factor=2.0,
        )
        states.append({n: _h2(node.gas_mixture) for n, node in network.nodes.items()})
    return network, states


def _prepare(network):
    for pipeline in network.pipelines.values():
        pipeline.friction_factor_method = "chen"
        pipeline.efficiency = 1.0
    return network


@pytest.fixture
def y_network():
    """Two supplies of different composition meeting at one junction.

    Deliberately contains no short pipes: the junction-latching defect this
    guards against is a property of the tracker, not of hydrogen sources.
    """
    with tempfile.TemporaryDirectory() as tmp:
        files = _write_network(
            Path(tmp),
            nodes=[
                _node(1, pressure=5e6, node_type="reference", lon=6.0),
                _node(2, pressure=5e6, node_type="reference", lon=6.1,
                      composition="{'methane': 0.5, 'hydrogen': 0.5}"),
                _node(3, flow=0.0, lon=6.2),
                _node(4, flow=50.0, lon=6.3),
            ],
            pipes=[_pipe(1, 1, 3), _pipe(2, 2, 3), _pipe(3, 3, 4)],
        )
        yield files


# --------------------------------------------------------------------------
# tests
# --------------------------------------------------------------------------

def test_transport_delay_matches_length_over_velocity(y_network):
    """Hydrogen must not reach the junction before the gas physically does."""
    network = _prepare(gns.create_network_from_files(y_network))
    network, states = _advance(network, 6, "batch_tracking")

    velocity = network.pipelines[2].flow_velocity          # m/s
    length = network.pipelines[2].length                   # m
    expected_hours = length / (velocity * 3600.0)

    arrival = next(h for h, s in enumerate(states) if s[3] > 1e-6)
    assert expected_hours - 1.0 <= arrival <= expected_hours + 1.0, (
        f"hydrogen reported at hour {arrival}, but L/v = {expected_hours:.2f} h"
    )


def test_junction_reports_flow_weighted_mixture(y_network):
    """The junction must dilute, not latch onto one inflow's composition."""
    network = _prepare(gns.create_network_from_files(y_network))
    network, states = _advance(network, 6, "batch_tracking")

    q_methane = abs(network.pipelines[1].flow_rate)
    q_blend = abs(network.pipelines[2].flow_rate)
    expected = (q_blend * 0.5) / (q_methane + q_blend)

    assert states[-1][3] == pytest.approx(expected, rel=1e-3), (
        f"junction reports {states[-1][3]:.5f}, flow-weighted mixture is {expected:.5f}"
    )


def test_junction_does_not_latch_to_a_source_composition(y_network):
    """Regression: the junction once reported 1.0 regardless of dilution."""
    network = _prepare(gns.create_network_from_files(y_network))
    _, states = _advance(network, 6, "batch_tracking")
    assert states[-1][3] < 0.5, (
        "junction latched to the undiluted supply composition"
    )


def test_batch_tracking_agrees_with_simple_mixing_at_steady_state(y_network):
    """Once transport delay has washed out, the two schemes must coincide."""
    batch = _prepare(gns.create_network_from_files(y_network))
    _, batch_states = _advance(batch, 8, "batch_tracking")
    simple = _prepare(gns.create_network_from_files(y_network))
    _, simple_states = _advance(simple, 8, "simple_mixing")

    for node in (3, 4):
        assert batch_states[-1][node] == pytest.approx(
            simple_states[-1][node], rel=1e-3
        ), f"node {node}: batch={batch_states[-1][node]} simple={simple_states[-1][node]}"


def test_hydrogen_is_conserved_at_steady_state(y_network):
    """Hydrogen leaving the network must equal hydrogen entering it."""
    network = _prepare(gns.create_network_from_files(y_network))
    network, states = _advance(network, 8, "batch_tracking")

    h2_in = abs(network.pipelines[2].flow_rate) * 0.5
    h2_out = abs(network.pipelines[3].flow_rate) * states[-1][4]
    assert h2_out == pytest.approx(h2_in, rel=1e-2), (
        f"hydrogen in {h2_in:.4f} sm3/s, out {h2_out:.4f} sm3/s"
    )


def test_flow_derivative_is_finite_at_zero_flow():
    """Regression: dQ/dp diverged when a pipe sat at exactly zero flow.

    The derivative carries a factor 1 / sqrt(|p1^2 - p2^2 - S|). On a flat
    network the slope correction S is zero, so a pipe whose two ends settle at
    the same pressure -- any zero-demand stub -- drives that argument to zero.
    The unguarded expression returned inf, which propagated into the Jacobian
    and made Newton-Raphson report a singular matrix. GasNetSim logs
    "Pipeline N has same pressure on both ends" when this occurs.
    """
    from scipy.constants import bar
    from GasNetSim.components import Node, Pipeline

    pressure = 50 * bar
    inlet = Node(node_index=1, pressure_pa=pressure, temperature=288.15, altitude=0.0)
    outlet = Node(node_index=2, pressure_pa=pressure, temperature=288.15, altitude=0.0)
    pipe = Pipeline(pipeline_index=1, inlet=inlet, outlet=outlet,
                    diameter=0.5, length=30_000)

    assert pipe.calc_pipe_slope_correction() == pytest.approx(0.0), (
        "flat pipe should have no slope correction"
    )
    for is_inlet in (True, False):
        derivative = pipe.flow_rate_first_order_derivative(is_inlet=is_inlet)
        assert np.isfinite(derivative), (
            f"dQ/dp is {derivative} at zero flow with equal end pressures "
            f"(is_inlet={is_inlet}); this poisons the Jacobian"
        )


def test_pipe_fed_by_pure_methane_never_discharges_hydrogen(y_network):
    """A pipe can only discharge what was put into it.

    Pipeline 1 is fed exclusively by a pure-methane supply, so its outflow must
    contain no hydrogen at any time. The historical defect read a pipe's outflow
    from its *downstream* node, so pipeline 1 reported the junction's blended
    composition -- 28 % hydrogen -- as its own discharge.
    """
    network = _prepare(gns.create_network_from_files(y_network))
    seen = []
    for hour in range(6):
        network.pressure_prev = None if hour == 0 else network.save_pressure_values()
        network.run_initialization = hour == 0
        if network.pressure_prev is not None:
            network.assign_pressure_values(network.pressure_prev)
        network = gns.run_snapshot(
            network, tol=0.1, max_iter=300, tracking_method="batch_tracking",
            time_step=3600, underrelaxation_factor=2.0,
        )
        outflow = network.pipelines[1].outflow_composition
        seen.append(0.0 if outflow is None
                    else float(np.asarray(outflow).reshape(-1)[H2_INDEX]))
    assert max(seen) < 1e-9, (
        f"pure-methane pipe discharged hydrogen: max {max(seen):.5f} over {seen}"
    )


def test_junction_never_exceeds_the_flow_weighted_mixture(y_network):
    """The junction must not overshoot the mixture of its inflows, ever.

    The overshoot is transient -- it washes out by steady state -- so this has
    to inspect every hour, not just the final one.
    """
    network = _prepare(gns.create_network_from_files(y_network))
    network, states = _advance(network, 6, "batch_tracking")
    q_methane = abs(network.pipelines[1].flow_rate)
    q_blend = abs(network.pipelines[2].flow_rate)
    ceiling = (q_blend * 0.5) / (q_methane + q_blend)
    worst = max(s[3] for s in states)
    assert worst <= ceiling * 1.01, (
        f"junction peaked at {worst:.5f}, above the flow-weighted ceiling {ceiling:.5f}"
    )


# --------------------------------------------------------------------------
# regressions for the review findings
# --------------------------------------------------------------------------

def test_flow_direction_uses_flow_rate_not_velocity():
    """F2: pass-through components report zero velocity in either direction.

    ShortPipe and Compressor carry no velocity (the attribute does not even
    exist before the first solve, and reads zero afterwards), so deriving the
    transport direction from it silently treats every reverse pass-through as
    forward.
    """
    from GasNetSim.simulation.formulations.composition_tracker import CompositionTracker

    class FakeShortPipe:
        flow_velocity = 0.0          # what a ShortPipe actually reports
        def __init__(self, rate):
            self.flow_rate = rate

    tracker = CompositionTracker.__new__(CompositionTracker)
    assert tracker._flow_sign(FakeShortPipe(+5.0)) == 1
    assert tracker._flow_sign(FakeShortPipe(-5.0)) == -1, (
        "reverse flow through a zero-velocity component read as forward"
    )


def test_outflow_composition_is_restored_between_newton_iterates(y_network):
    """F1: batch state must be rolled back in full, outflow included.

    update() restores the batch state so it is not advanced more than once per
    Newton iteration. outflow_composition is part of that state: if a candidate
    iterate pushes a batch across the outlet and sets it, a later iterate that
    does not must not inherit the earlier value. Exercises the real restore
    path rather than a hand-built cache.
    """
    from GasNetSim.simulation.formulations.composition_tracker import CompositionTracker

    network = _prepare(gns.create_network_from_files(y_network))
    network = gns.run_snapshot(
        network, tol=0.1, max_iter=300, tracking_method="batch_tracking",
        time_step=3600, underrelaxation_factor=2.0,
    )

    # cache built exactly as PressureProblem builds it
    cache = {
        i: (
            pipe.batch_location_history.copy(),
            pipe.composition_history.copy(),
            None if pipe.outflow_composition is None
            else np.array(pipe.outflow_composition, copy=True),
            {
                node_id: np.array(composition, copy=True)
                for node_id, composition in pipe._boundary_outflow_compositions.items()
            },
        )
        for i, pipe in network.pipelines.items()
    }
    assert len(cache[1]) == 4, "cache does not carry the complete batch state"
    baseline = np.array(cache[1][2], copy=True)
    boundary_baseline = {
        node_id: np.array(composition, copy=True)
        for node_id, composition in cache[1][3].items()
    }

    # A discarded candidate iterate changes the outflow. Freeze displacement
    # for the restoring pass so no real batch crossing can obscure the check.
    network.pipelines[1].outflow_composition = np.ones_like(baseline)
    network.pipelines[1]._boundary_outflow_compositions = {
        node_id: np.ones_like(composition)
        for node_id, composition in boundary_baseline.items()
    }
    for pipe in network.pipelines.values():
        pipe.flow_velocity = 0.0

    tracker = CompositionTracker(
        network=network, tracking_method="batch_tracking", time_step=3600,
        cached_batch_information=cache,
    )
    tracker.update()

    restored = np.asarray(network.pipelines[1].outflow_composition, dtype=float)
    assert np.allclose(restored, baseline), (
        "outflow from a discarded Newton iterate survived the rollback: "
        f"H2 {restored[H2_INDEX]:.4f} against {baseline[H2_INDEX]:.4f}"
    )
    for node_id, expected in boundary_baseline.items():
        actual = network.pipelines[1]._boundary_outflow_compositions[node_id]
        assert np.allclose(actual, expected), (
            f"boundary state at node {node_id} survived a discarded iterate"
        )


@pytest.fixture
def reverse_flow_network():
    """A pipe whose gas travels opposite to its declared direction.

    The supply sits at the declared *outlet*, so the pipe discharges at its
    declared inlet. Seeding the pipe's outflow from the declared outlet is then
    reading the wrong end.
    """
    with tempfile.TemporaryDirectory() as tmp:
        yield _write_network(
            Path(tmp),
            nodes=[
                _node(1, flow=50.0, lon=6.0),                      # demand
                _node(2, pressure=5e6, node_type="reference", lon=6.1,
                      composition="{'methane': 0.5, 'hydrogen': 0.5}"),
            ],
            pipes=[_pipe(1, 1, 2)],                                # declared 1 -> 2
        )


def test_reverse_flow_seeds_the_actual_discharge_end(reverse_flow_network):
    """F3: under reverse flow the discharge boundary is the declared inlet."""
    network = _prepare(gns.create_network_from_files(reverse_flow_network))
    network, states = _advance(network, 6, "batch_tracking")

    assert network.pipelines[1].flow_rate < 0, (
        "fixture did not produce reverse flow; test is not exercising F3"
    )
    # Gas is 50 % hydrogen and travels from node 2 to node 1, so node 1 must
    # eventually see it. Seeding from the declared outlet (node 2) instead
    # leaves the discharge end reading its own supply composition.
    assert states[-1][1] == pytest.approx(0.5, rel=1e-2), (
        f"discharge node reports {states[-1][1]:.5f} hydrogen, expected 0.5"
    )


def test_zero_flow_loop_does_not_raise_a_false_cycle(y_network):
    """F5: idle connections must not appear in the ordering graph.

    Propagation skips zero-flow edges, so a loop of them carries no
    composition and must not trigger "Flow directions form a cycle".
    """
    from GasNetSim.simulation.formulations.composition_tracker import CompositionTracker

    network = _prepare(gns.create_network_from_files(y_network))
    solved = gns.run_snapshot(
        network, tol=0.1, max_iter=300, tracking_method="batch_tracking",
        time_step=3600, underrelaxation_factor=2.0,
    )
    # force a zero-flow cycle: two idle connections pointing at each other
    class IdleEdge:
        flow_rate = 0.0
        flow_velocity = 0.0
        def __init__(self, a, b):
            self.inlet_index, self.outlet_index = a, b

    tracker = CompositionTracker(
        network=solved, tracking_method="batch_tracking", time_step=3600,
        cached_batch_information={},
    )
    solved.connections["idle_a"] = IdleEdge(3, 4)
    solved.connections["idle_b"] = IdleEdge(4, 3)
    try:
        tracker._rebuild_edge_order()
    except ValueError as exc:            # pragma: no cover - this is the bug
        raise AssertionError(f"idle loop reported as a flow cycle: {exc}") from exc
    finally:
        del solved.connections["idle_a"], solved.connections["idle_b"]


def test_edge_order_is_rebuilt_when_flow_starts_from_zero():
    """An idle edge omitted from the DAG must appear when flow starts."""
    from GasNetSim.simulation.formulations.composition_tracker import CompositionTracker

    class Edge:
        inlet_index = 1
        outlet_index = 2
        flow_velocity = 0.0

        def __init__(self):
            self.flow_rate = 0.0

    class Network:
        def __init__(self, edge):
            self.connections = {1: edge}

    edge = Edge()
    tracker = CompositionTracker(
        network=Network(edge), tracking_method="simple_mixing", time_step=3600,
        cached_batch_information={},
    )

    assert tracker._get_edge_order() == []
    edge.flow_rate = 1.0
    assert tracker._get_edge_order() == [1]


@pytest.fixture
def pass_through_injection_network():
    """A large pipeline flow joined by a small pure-hydrogen pass-through.

    Reproduces the self-reference in no_mixing: the pipeline's discharge is read
    from the junction, while the short pipe contributes pure hydrogen to that
    same junction. If the pipeline reads the *temporary* value the junction
    becomes its own input and the mixture drifts upward pass after pass.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        _write_network(
            tmp,
            nodes=[
                _node(1, pressure=5e6, node_type="reference", lon=6.0),
                _node(2, flow=0.0, lon=6.1),
                _node(3, flow=99.0, lon=6.2),
                _node(4, flow=-1.0, lon=6.1,
                      composition="{'hydrogen': 1.0}"),   # pure H2 injection
            ],
            pipes=[_pipe(1, 1, 2), _pipe(2, 2, 3)],
        )
        (tmp / "shortpipes.csv").write_text(
            "shortpipe_index;inlet_index;outlet_index\n1;4;2\n"
        )
        yield {
            "nodes": tmp / "nodes.csv",
            "pipelines": tmp / "pipelines.csv",
            "shortpipes": tmp / "shortpipes.csv",
        }


def test_no_mixing_does_not_converge_onto_the_pass_through_stream(
    pass_through_injection_network,
):
    """F4: no_mixing must not feed its own running mixture back into itself.

    One unit of pure hydrogen joining 99 units of pipeline flow must stay near
    1 %, not drift towards pure hydrogen.
    """
    network = _prepare(
        gns.create_network_from_files(pass_through_injection_network)
    )
    _, states = _advance(network, 4, "no_mixing")
    worst = max(s[2] for s in states)
    assert worst < 0.10, (
        f"junction drifted to {worst:.4f} hydrogen; roughly 1 % is expected, so "
        f"no_mixing is feeding its own running mixture back into itself"
    )
