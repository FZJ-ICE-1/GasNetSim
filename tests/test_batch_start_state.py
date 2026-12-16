import numpy as np
import pytest
from GasNetSim import Network, Node, Pipeline
from GasNetSim.components.gas_mixture.typical_mixture_composition import (
    HYDROGEN,
    NATURAL_GAS_gri30,
)
from GasNetSim.simulation.formulations.composition_tracker import snapshot_batch_state


def network():
    fast = Node(
        node_index=1, pressure_pa=7e6, node_type="reference", gas_composition=HYDROGEN
    )
    slow = Node(
        node_index=2,
        pressure_pa=7e6,
        node_type="reference",
        gas_composition=NATURAL_GAS_gri30,
    )
    load = Node(node_index=3, volumetric_flow=50.0, gas_composition=NATURAL_GAS_gri30)
    a = Pipeline(pipeline_index=1, inlet=fast, outlet=load, diameter=0.15, length=100)
    z = Pipeline(pipeline_index=2, inlet=slow, outlet=load, diameter=0.5, length=50_000)
    return (
        Network(nodes={1: fast, 2: slow, 3: load}, pipelines={1: a, 2: z}),
        a,
        z,
        load,
    )


@pytest.mark.parametrize(
    "strategy,init", [("direct", False), ("direct", True), ("staggered", True)]
)
def test_start_gas_survives_repeated_passes(strategy, init):
    n, a, z, load = network()
    n.run_composition_initialization = init
    initial = load.gas_mixture.eos_composition[14]
    n.simulation(
        tol=1e-6,
        max_iter=150,
        tracking_method="batch_tracking",
        time_step=600,
        coupling_strategy=strategy,
        coupling_max_iter=60,
    )
    assert a.flow_velocity * 600 > a.length
    assert 0 < z.flow_velocity * 600 < z.length
    assert z.outflow_composition[14] == pytest.approx(initial), (
        initial,
        z.outflow_composition[14],
        load.gas_mixture.eos_composition[14],
        a.flow_rate,
        z.flow_rate,
        a.flow_velocity * 600,
        z.flow_velocity * 600,
    )


def test_repeated_frozen_pressure_composition_steps(monkeypatch):
    n, a, z, load = network()
    initial = load.gas_mixture.eos_composition[14]
    load.pressure = 6.9e6
    a.flow_rate = z.flow_rate = 25.0
    a.flow_velocity = 1.0
    z.flow_velocity = 0.1
    cache = snapshot_batch_state(n.pipelines)
    monkeypatch.setattr(n, "update_connection_flow_rate", lambda: None)
    monkeypatch.setattr(n, "update_pipeline_parameters", lambda: None)
    for i in range(2):
        n.composition_initialization(
            tracking_method="batch_tracking",
            time_step=600,
            cached_batch_information=cache,
        )
        assert z.outflow_composition[14] == pytest.approx(initial), (
            i,
            initial,
            z.outflow_composition[14],
            load.gas_mixture.eos_composition[14],
        )
