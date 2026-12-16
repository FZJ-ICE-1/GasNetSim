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
