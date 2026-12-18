"""Standard-condition consistency, pipe properties at the average state, and
gas injected at junction nodes."""
import math

import numpy as np
import pytest
from scipy.constants import R, atm, bar, zero_Celsius

from GasNetSim.components.gas_mixture import standard_conditions
from GasNetSim.components.gas_mixture.gas_mixture import calculate_gas_mixture
from GasNetSim.components.network import Network
from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import Pipeline


@pytest.fixture
def restore_standard_conditions():
    saved = (standard_conditions.STANDARD_TEMPERATURE, standard_conditions.STANDARD_PRESSURE)
    yield
    standard_conditions.set_standard_conditions(*saved)


def single_pipe(energy_mw=2000.0):
    n1 = Node(1, pressure_pa=70 * bar, temperature=288.15, node_type="reference")
    n2 = Node(2, energy_flow=energy_mw, temperature=288.15, flow_type="energy")
    pipe = Pipeline(1, n1, n2, diameter=1.0, length=100e3, efficiency=1.0,
                    friction_factor_method="constant", constant_friction_factor=0.01)
    net = Network(nodes={1: n1, 2: n2}, pipelines={1: pipe})
    net.simulation(tol=1e-9, tracking_method="no_mixing")
    return net


def test_default_reference_is_25_0():
    assert standard_conditions.STANDARD_TEMPERATURE == pytest.approx(zero_Celsius)
    assert standard_conditions.STANDARD_PRESSURE == pytest.approx(atm)
    assert standard_conditions.COMBUSTION_REFERENCE_TEMPERATURE_DEGC == 25.0


def test_pipe_transports_the_mass_the_energy_demand_needs():
    net = single_pipe()
    gas = net.nodes[2].gas_mixture
    required = 2000.0e6 / gas.HHV_J_per_kg
    molar_mass = gas.molar_mass / 1000.0
    rho_st = molar_mass * standard_conditions.STANDARD_PRESSURE / (R * standard_conditions.STANDARD_TEMPERATURE)
    # rel 1e-5: GERG-2008 uses R = 8.314472, scipy 8.314462
    assert net.pipelines[1].flow_rate * rho_st == pytest.approx(required, rel=1e-5)


def test_energy_driven_pressures_do_not_depend_on_the_reference(restore_standard_conditions):
    # The reference conditions only relabel volumes; with energy demands the
    # physics, and hence the pressures, must be the same.
    p0 = single_pipe().nodes[2].pressure
    standard_conditions.set_standard_conditions(temperature=zero_Celsius + 15)
    p15 = single_pipe().nodes[2].pressure
    assert p15 == pytest.approx(p0, abs=1.0)  # Pa


def test_pipe_uses_compressibility_at_average_state():
    net = single_pipe()
    pipe = net.pipelines[1]
    p_avg = pipe.calc_average_pressure()
    expected = calculate_gas_mixture(
        pressure=p_avg, temperature=pipe.calc_average_temperature(),
        composition=pipe.gas_mixture.eos_composition,
    ).compressibility
    assert pipe.calc_average_compressibility() == pytest.approx(expected, rel=1e-9)
    assert pipe.calc_average_compressibility() != pytest.approx(pipe.gas_mixture.compressibility, rel=1e-6)


def test_reynolds_number_and_velocity_from_mass_flow():
    pipe = single_pipe().pipelines[1]
    gas = pipe.gas_mixture
    mass_flow = pipe.flow_rate * gas.standard_density
    area = math.pi * pipe.diameter**2 / 4
    assert pipe.calculate_reynolds_number() == pytest.approx(
        mass_flow * pipe.diameter / (area * gas.viscosity), rel=1e-9)
    # Actual velocity at the average state: m / (rho_avg A), rho_avg = p M / (Z R T)
    rho_avg = (pipe.calc_average_pressure() * gas.molar_mass / 1000.0
               / (pipe.calc_average_compressibility() * R * pipe.calc_average_temperature()))
    assert pipe.calc_flow_velocity() == pytest.approx(mass_flow / (rho_avg * area), rel=1e-3)


def supply_network():
    """Blend from the reference node, natural gas supplied at junction 2."""
    n1 = Node(1, pressure_pa=70 * bar, gas_composition={"methane": 0.9, "hydrogen": 0.1},
              node_type="reference")
    n2 = Node(2, volumetric_flow=-50.0, gas_composition={"methane": 1.0})
    n3 = Node(3, volumetric_flow=100.0, gas_composition={"methane": 1.0})
    p1 = Pipeline(1, n1, n2, diameter=1.0, length=50e3)
    p2 = Pipeline(2, n2, n3, diameter=1.0, length=50e3)
    return Network(nodes={1: n1, 2: n2, 3: n3}, pipelines={1: p1, 2: p2})


@pytest.mark.parametrize("method, steps", [("simple_mixing", 1), ("batch_tracking", 30)])
def test_junction_supply_dilutes_the_inflow(method, steps):
    net = supply_network()
    for _ in range(steps):  # batch tracking: let the front pass through
        net.simulation(tol=1e-6, tracking_method=method, time_step=3600)
    for i in (2, 3):
        assert net.nodes[i].gas_mixture.composition.get("hydrogen", 0.0) == pytest.approx(0.05, abs=1e-6)


def test_supply_is_converted_with_its_own_heating_value():
    net = supply_network()
    net.simulation(tol=1e-6, tracking_method="simple_mixing")
    node = net.nodes[2]  # now holds the 5 % blend, supplies pure methane
    methane = calculate_gas_mixture(pressure=50 * bar, temperature=288.15, composition={"methane": 1.0})
    node.energy_flow = -500.0
    node.convert_energy_to_volumetric_flow()
    assert node.volumetric_flow == pytest.approx(-500.0e6 / methane.HHV_J_per_sm3)
    assert node.gas_mixture.HHV_J_per_sm3 != pytest.approx(methane.HHV_J_per_sm3, rel=1e-3)
