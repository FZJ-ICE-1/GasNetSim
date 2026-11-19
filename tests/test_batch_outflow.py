"""Tests for the batch-tracking outflow rule (Network.simulation(batch_outflow=...)).

"end_of_step" delivers the gas at the discharge end after the step;
"time_averaged" delivers the length-weighted mean of all gas that crossed it.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import GasNetSim as gns
from GasNetSim.components.utils.utils import averaged_batch_outflow, batch_tracking

from test_composition_tracking_physics import _advance, _node, _pipe, _prepare, _write_network

A = np.array([1.0, 0.0])
B = np.array([0.0, 1.0])
OUT = np.array([0.5, 0.5])   # gas retained at the discharge end
IN = np.array([0.2, 0.8])    # gas entering in this step


# Pipe of 100 m: batch A has its head at 90 m (spans 40-90 m), batch B at 40 m
# (spans 0-40 m), the retained outlet gas fills 90-100 m.
@pytest.mark.parametrize(
    "velocity, expected",
    [
        (20, (10 * OUT + 10 * A) / 20),                       # window 80-100 m
        (60, (10 * OUT + 50 * A) / 60),                       # window 40-100 m
        (120, (10 * OUT + 50 * A + 40 * B + 20 * IN) / 120),  # whole pipe + 20 m inflow
        (0, OUT),
    ],
)
def test_averaged_outflow_forward(velocity, expected):
    result = averaged_batch_outflow(1, velocity, 100, IN, OUT, [90, 40], [A, B])
    assert np.allclose(result, expected)


def test_averaged_outflow_reverse_mirrors_forward():
    # Reverse flow discharges at x = 0; mirrored layout of the forward case.
    reverse = averaged_batch_outflow(1, -60, 100, IN, OUT, [60, 10], [B, A])
    assert np.allclose(reverse, (10 * OUT + 50 * A) / 60)


def test_averaged_outflow_is_continuous_where_end_of_step_jumps():
    # Batch A's head sits 10 m before the outlet; a step of 10 m pushes it out.
    def end_of_step(v):
        return batch_tracking(1, v, 100, IN, OUT.copy(), [90.0, 40.0], [A, B])[2]

    def averaged(v):
        return averaged_batch_outflow(1, v, 100, IN, OUT, [90.0, 40.0], [A, B])

    below, above = 10 - 1e-6, 10 + 1e-6
    assert np.abs(end_of_step(above) - end_of_step(below)).max() > 0.4
    assert np.abs(averaged(above) - averaged(below)).max() < 1e-6


def test_every_batch_leaving_in_a_step_is_counted():
    # Three batches leave within one step; the delivered gas must contain all.
    locations, compositions = [95.0, 90.0, 85.0, 50.0], [A, B, A, B]
    delivered = averaged_batch_outflow(1, 30, 100, IN, OUT, locations, compositions)
    # 5 m OUT, 5 m A, 5 m B, 15 m of the A batch spanning 50-85 m
    assert np.allclose(delivered, (5 * OUT + 5 * A + 5 * B + 15 * A) / 30)
    end_of_step = batch_tracking(1, 30, 100, IN, OUT.copy(), locations, compositions)[2]
    assert np.allclose(end_of_step, A)  # only the last batch out


@pytest.fixture
def y_network():
    with tempfile.TemporaryDirectory() as tmp:
        yield _write_network(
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


def test_option_is_validated_and_kept(y_network):
    network = _prepare(gns.create_network_from_files(y_network))
    assert network.batch_outflow == "end_of_step"
    with pytest.raises(ValueError):
        network.simulation(tracking_method="batch_tracking", batch_outflow="mean")
    network = gns.run_snapshot(network, tol=0.1, max_iter=300, tracking_method="batch_tracking",
                               batch_outflow="time_averaged")
    assert network.batch_outflow == "time_averaged"


def test_time_averaged_agrees_with_simple_mixing_at_steady_state(y_network):
    batch = _prepare(gns.create_network_from_files(y_network))
    batch.batch_outflow = "time_averaged"
    _, batch_states = _advance(batch, 8, "batch_tracking")
    mixing = _prepare(gns.create_network_from_files(y_network))
    _, mixing_states = _advance(mixing, 8, "simple_mixing")
    for node in (3, 4):
        assert batch_states[-1][node] == pytest.approx(mixing_states[-1][node], abs=1e-4)
