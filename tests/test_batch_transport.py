"""Single-pipe transport by batch_tracking: the gas admitted during a step
fills the distance it travels, and a flow reversal sends the pipe's content
back out of the end it entered through.

Times are zero-based and discharge is sampled at the end of each step.
The 100 m pipe is initially filled with methane. Each velocity is in m/s.
"""
import numpy as np
import pytest

from GasNetSim.components.utils.utils import batch_tracking


def gas(index):
    x = np.zeros(21)
    x[index] = 1.0
    return x


@pytest.mark.parametrize("speed", [20.0, -20.0, 120.0, -120.0])
def test_first_step_inventory(speed):
    methane, hydrogen = gas(0), gas(14)
    heads, compositions, out = batch_tracking(
        1.0, speed, 100.0, hydrogen, methane, [], []
    )
    # Reconstruct the H2 fraction by geometry, independently of any
    # inventory helper. A single uniform admission leaves at most one front.
    if abs(speed) < 100:
        assert len(heads) == len(compositions) == 1
        distance = heads[0] if speed > 0 else 100.0 - heads[0]
        inventory = (distance * compositions[0][14] + (100 - distance) * out[14]) / 100
        assert out[14] == pytest.approx(0.0)
    else:
        assert len(heads) == len(compositions) == 0
        inventory = out[14]
    assert inventory == pytest.approx(min(abs(speed) / 100, 1.0))


@pytest.mark.parametrize("speed", [30.0, -30.0])
def test_pulse_at_discharge_end(speed):
    # The leading edge arrives at 3.333 s, the trailing edge at 4.333 s.
    methane, hydrogen = gas(0), gas(14)
    heads, compositions, out = [], [], methane
    samples = []
    for step in range(6):
        inlet = hydrogen if step == 0 else methane
        heads, compositions, out = batch_tracking(
            1.0, speed, 100.0, inlet, out, heads, compositions
        )
        samples.append(out[14])
    assert samples == pytest.approx([0, 0, 0, 1, 0, 0])


def test_reversal_flushes_the_admitted_slug():
    methane, hydrogen = gas(0), gas(14)
    heads, compositions, ahead = batch_tracking(
        1.0, 20.0, 100.0, hydrogen, methane, [], []
    )
    # The state is stored for forward flow, with the methane beyond the H2
    # front as the gas ahead. After 30 m of reverse displacement all 20 m of
    # H2 must have left through x = 0, and methane must be at that end.
    _, _, out = batch_tracking(
        1.0, -30.0, 100.0, methane, ahead, heads, compositions,
        previous_direction=1,
    )
    np.testing.assert_allclose(out, methane)


def test_reversal_returns_the_slug_after_it_crossed_back():
    methane, hydrogen = gas(0), gas(14)
    state = batch_tracking(1.0, 20.0, 100.0, hydrogen, methane, [], [])
    # 10 m back: H2 now occupies [0, 10] and 10 m of it has left at x = 0.
    heads, compositions, out = batch_tracking(
        1.0, -10.0, 100.0, methane, state[2], state[0], state[1],
        previous_direction=1,
    )
    np.testing.assert_allclose(out, hydrogen)
    # Forward again by 50 m: the remaining 10 m of H2 is now at [50, 60].
    heads, compositions, out = batch_tracking(
        1.0, 50.0, 100.0, methane, out, heads, compositions,
        previous_direction=-1,
    )
    edges = [0.0] + sorted(heads) + [100.0]
    layers = list(reversed(compositions)) + [out]
    h2_metres = sum((b - a) * c[14] for a, b, c in zip(edges, edges[1:], layers))
    assert h2_metres == pytest.approx(10.0)
    np.testing.assert_allclose(out, methane)



def _hydrogen_into_methane_pipe():
    from scipy.constants import bar

    from GasNetSim import Network, Node, Pipeline
    from GasNetSim.components.gas_mixture.typical_mixture_composition import (
        HYDROGEN,
        NATURAL_GAS_gri30,
    )

    source = Node(node_index=1, pressure_pa=70 * bar, temperature=288.15,
                  gas_composition=HYDROGEN, node_type="reference")
    demand = Node(node_index=2, volumetric_flow=10.0, temperature=288.15,
                  gas_composition=NATURAL_GAS_gri30, node_type="demand")
    pipe = Pipeline(pipeline_index=1, inlet=source, outlet=demand, diameter=0.5,
                    length=50_000, efficiency=0.95, roughness=0.0001)
    return Network(nodes={1: source, 2: demand}, pipelines={1: pipe},
                   run_composition_initialization=False), pipe


def test_network_step_admits_the_distance_travelled():
    # Hydrogen from the reference node displaces the methane in a 50 km pipe.
    # The batch state advances once per time step (not once per Newton
    # iteration) and the hydrogen fills the distance it travelled.
    network, pipe = _hydrogen_into_methane_pipe()
    hydrogen, methane = gas(14), pipe.outlet.gas_mixture.eos_composition.copy()
    time_step = 600
    travelled = 0.0
    for _ in range(2):
        network.simulation(tol=1e-6, tracking_method="batch_tracking", time_step=time_step)
        travelled += pipe.flow_velocity * time_step
        assert 0 < travelled < pipe.length
        assert pipe.batch_location_history[0] == pytest.approx(travelled, rel=1e-9)
        h2_metres = sum(
            (head - tail) * composition[14]
            for head, tail, composition in zip(
                pipe.batch_location_history,
                list(pipe.batch_location_history[1:]) + [0.0],
                pipe.composition_history,
            )
        )
        assert h2_metres == pytest.approx(travelled, rel=1e-9)
        # The methane ahead of the front is still what the pipe delivers.
        np.testing.assert_allclose(pipe.outflow_composition, methane)
    np.testing.assert_allclose(pipe.composition_history[0], hydrogen, atol=1e-12)


@pytest.mark.parametrize("coupling_strategy", ["direct", "staggered"])
@pytest.mark.parametrize("composition_initialization", [False, True])
def test_one_step_moves_the_gas_once(coupling_strategy, composition_initialization):
    # However many Newton or outer coupling iterations a step takes, the
    # batches advance from the start-of-step state exactly once.
    network, pipe = _hydrogen_into_methane_pipe()
    network.run_composition_initialization = composition_initialization
    network.simulation(tol=1e-6, tracking_method="batch_tracking", time_step=600,
                       coupling_strategy=coupling_strategy)
    assert pipe.batch_location_history[0] == pytest.approx(600 * pipe.flow_velocity, rel=1e-5)


@pytest.mark.parametrize("hydrogen_pipe_first", [True, False])
def test_new_pipe_is_filled_with_the_gas_before_the_step(hydrogen_pipe_first):
    # Two pipes without a batch state feed one node. The hydrogen pipe is
    # flushed within the step; the slow pipe must still discharge the gas
    # the node held before the step, whichever pipe is processed first.
    from GasNetSim import Network, Node, Pipeline
    from GasNetSim.components.gas_mixture.typical_mixture_composition import (
        HYDROGEN,
        NATURAL_GAS_gri30,
    )
    from GasNetSim.simulation.formulations.composition_tracker import (
        CompositionTracker,
        snapshot_batch_state,
    )

    fast_id, slow_id = (1, 2) if hydrogen_pipe_first else (2, 1)
    fast = Node(node_index=fast_id, pressure_pa=7e6, node_type="reference", gas_composition=HYDROGEN)
    slow = Node(node_index=slow_id, pressure_pa=7e6, node_type="reference", gas_composition=NATURAL_GAS_gri30)
    load = Node(node_index=3, volumetric_flow=2.0, gas_composition=NATURAL_GAS_gri30)
    fast_pipe = Pipeline(pipeline_index=fast_id, inlet=fast, outlet=load, diameter=0.5, length=100)
    slow_pipe = Pipeline(pipeline_index=slow_id, inlet=slow, outlet=load, diameter=0.5, length=100)
    network = Network(nodes={fast_id: fast, slow_id: slow, 3: load},
                      pipelines={fast_id: fast_pipe, slow_id: slow_pipe})
    fast_pipe.flow_rate = slow_pipe.flow_rate = 1.0
    fast_pipe.flow_velocity, slow_pipe.flow_velocity = 120.0, 10.0
    before = load.gas_mixture.eos_composition.copy()
    CompositionTracker(network=network, tracking_method="batch_tracking", time_step=1,
                       cached_batch_information=snapshot_batch_state(network.pipelines)).update()
    np.testing.assert_allclose(slow_pipe.outflow_composition, before)
    np.testing.assert_allclose(fast_pipe.outflow_composition, fast.gas_mixture.eos_composition)


def test_random_displacements_match_a_cell_model():
    # Exact reference for integer displacements: each cell is 1 m of a 100 m
    # pipe and holds the step in which its gas entered.
    rng = np.random.default_rng(42)
    out, heads, comps, direction = 0, [], [], None
    cells = [0] * 100
    for t in range(1, 1001):
        v = int(rng.integers(-130, 131))
        heads, comps, out = batch_tracking(1, v, 100, t, out, heads, comps, previous_direction=direction)
        if v > 0:
            cells = ([t] * v + cells)[:100]
        elif v < 0:
            cells = (cells + [t] * -v)[-100:]
        if v != 0:
            direction = int(np.sign(v))
        cuts = [0] + sorted(int(x) for x in heads) + [100]
        layers = [out] + list(reversed(comps)) if direction == -1 else list(reversed(comps)) + [out]
        assert cells == [x for a, b, x in zip(cuts, cuts[1:], layers) for _ in range(b - a)]


def test_time_averaged_outflow_after_reversal_reads_the_physical_end():
    # Stored for forward flow: H2 fills x = 0..20 of a 100 m pipe, methane the
    # rest. The flow reverses at 30 m per step, so during the step the gas at
    # x = 0..30 leaves through x = 0: 20 m of H2 and 10 m of methane.
    from GasNetSim import Network, Node, Pipeline
    from GasNetSim.components.gas_mixture.typical_mixture_composition import NATURAL_GAS_gri30
    from GasNetSim.simulation.formulations.composition_tracker import (
        CompositionTracker,
        snapshot_batch_state,
    )

    load = Node(node_index=1, volumetric_flow=1.0, gas_composition=NATURAL_GAS_gri30)
    supply = Node(node_index=2, pressure_pa=7e6, node_type="reference", gas_composition=NATURAL_GAS_gri30)
    pipe = Pipeline(pipeline_index=1, inlet=load, outlet=supply, diameter=0.5, length=100)
    network = Network(nodes={1: load, 2: supply}, pipelines={1: pipe})
    network.batch_outflow = "time_averaged"
    methane = supply.gas_mixture.eos_composition.copy()
    pipe.batch_location_history, pipe.composition_history, pipe.outflow_composition = (
        [20.0], [gas(14)], methane)
    pipe.batch_direction = 1
    pipe.flow_rate, pipe.flow_velocity = -1.0, -30.0

    tracker = CompositionTracker(network=network, tracking_method="batch_tracking", time_step=1,
                                 cached_batch_information=snapshot_batch_state(network.pipelines))
    delivered = tracker.update()[:, network.node_id_to_simulation_node_index(1)]
    np.testing.assert_allclose(delivered, (2 * gas(14) + methane) / 3, atol=1e-12)
    # After the step the pipe is stored for reverse flow and H2 has left.
    assert pipe.batch_direction == -1
    np.testing.assert_allclose(pipe.outflow_composition, methane)


def test_time_averaged_outflow_conserves_hydrogen_over_reversals():
    # Over random steps with reversals and complete flushes, the hydrogen
    # admitted equals the hydrogen delivered (time-averaged outflow) plus the
    # change in pipe inventory, in metres of pipe at constant conditions.
    from GasNetSim.components.utils.utils import averaged_batch_outflow, reorient_batches

    rng = np.random.default_rng(7)
    length = 100.0
    heads, comps, ahead, stored = [], [], gas(0), None

    def inventory():
        # Batches lie behind their heads in the stored direction; the gas
        # ahead fills the rest up to the discharge end.
        cuts = [0.0] + sorted(heads) + [length]
        layers = [ahead] + list(reversed(comps)) if stored == -1 else list(reversed(comps)) + [ahead]
        return sum((b - a) * x[14] for a, b, x in zip(cuts, cuts[1:], layers))

    start, admitted, delivered = inventory(), 0.0, 0.0
    for _ in range(500):
        v = float(rng.uniform(-130.0, 130.0))
        inflow = rng.uniform(0.0, 1.0) * gas(14) + rng.uniform(0.0, 1.0) * gas(0)
        inflow /= inflow.sum()
        direction = 1 if v >= 0 else -1
        if stored is not None and stored != direction:
            comps, ahead = reorient_batches(comps, ahead, stored, direction)
        delivered += abs(v) * averaged_batch_outflow(1.0, v, length, inflow, ahead, heads, comps)[14]
        admitted += abs(v) * inflow[14]
        heads, comps, ahead = batch_tracking(1.0, v, length, inflow, ahead, heads, comps)
        stored = direction
    assert admitted == pytest.approx(delivered + inventory() - start, rel=1e-9, abs=1e-6)


def test_network_hydrogen_balance_includes_pipe_storage():
    # Hydrogen fills a methane pipe: within a step, what enters the pipe minus
    # what it delivers is the change of its hydrogen inventory (metres of pipe,
    # length-weighted) times its standard volume per metre in that step, q / v.
    # (Between steps q / v changes with the gas and the pressures; a
    # steady-state model has no line pack to account for that.)
    network, pipe = _hydrogen_into_methane_pipe()
    time_step = 600

    def h2_metres():
        cuts = [0.0] + sorted(pipe.batch_location_history) + [pipe.length]
        layers = list(reversed(pipe.composition_history)) + [pipe.outflow_composition]
        return sum((b - a) * x[14] for a, b, x in zip(cuts, cuts[1:], layers))

    # The pipe starts filled with the natural gas of its outlet node, which
    # holds a trace of hydrogen.
    before = pipe.length * pipe.outlet.gas_mixture.eos_composition[14]
    for _ in range(3):
        network.simulation(tol=1e-8, tracking_method="batch_tracking", time_step=time_step,
                           batch_outflow="time_averaged", formulation="pressure")
        after = h2_metres()
        entered = pipe.flow_rate * time_step * pipe.inlet.gas_mixture.eos_composition[14]
        delivered = pipe.flow_rate * time_step * pipe.delivered_composition[14]
        stored = (after - before) * pipe.flow_rate / pipe.flow_velocity
        assert entered - delivered == pytest.approx(stored, rel=1e-9)
        before = after
