from collections import OrderedDict

from numpy.testing import assert_allclose
from scipy.constants import bar

from GasNetSim.components.gas_mixture import calculate_gas_mixture


def test_density_and_combustion_reference_temperatures_are_independent():
    composition = OrderedDict({"methane": 0.9, "hydrogen": 0.1})

    default_25_0 = calculate_gas_mixture(
        pressure=50 * bar,
        temperature=300.0,
        composition=composition,
    )
    same_comb_25_15 = calculate_gas_mixture(
        pressure=50 * bar,
        temperature=300.0,
        composition=composition,
        T_ref_dens_degreeC=15.0,
        T_ref_comb_degreeC=25.0,
    )
    same_density_15_0 = calculate_gas_mixture(
        pressure=50 * bar,
        temperature=300.0,
        composition=composition,
        T_ref_dens_degreeC=0.0,
        T_ref_comb_degreeC=15.0,
    )

    assert_allclose(default_25_0.HHV_J_per_kg, same_comb_25_15.HHV_J_per_kg)
    assert_allclose(default_25_0.HHV_J_per_m3, same_comb_25_15.HHV_J_per_m3)
    assert default_25_0.standard_density != same_comb_25_15.standard_density
    assert default_25_0.HHV_J_per_sm3 != same_comb_25_15.HHV_J_per_sm3

    assert_allclose(default_25_0.standard_density, same_density_15_0.standard_density)
    assert default_25_0.HHV_J_per_kg != same_density_15_0.HHV_J_per_kg
    assert default_25_0.HHV_J_per_m3 != same_density_15_0.HHV_J_per_m3


# Recalculating a mixture must keep the reference temperatures it was
# calculated with: with the defaults (0 degC, 25 degC) a 15 degC mixture's
# standard density and per-sm3 heating values change by about 5.5 %.

import pytest

from GasNetSim import Network, Node, Pipeline
from GasNetSim.components.gas_mixture.gas_mixture import update_gas_mixture

NON_DEFAULT_REFERENCES = dict(T_ref_dens_degreeC=15.0, T_ref_comb_degreeC=15.0)
REFERENCE_DEPENDENT = (
    "standard_density",
    "HHV_J_per_sm3",
    "LHV_J_per_sm3",
    "HHV_J_per_kg",
    "LHV_J_per_kg",
    "HHV_J_per_m3",
    "LHV_J_per_m3",
)


def _hydrogen_15c(pressure=50 * bar, temperature=300.0):
    return calculate_gas_mixture(
        pressure=pressure,
        temperature=temperature,
        composition=OrderedDict({"hydrogen": 1.0}),
        **NON_DEFAULT_REFERENCES,
    )


def _assert_same_reference_properties(after, before):
    assert after.T_ref_dens_degreeC == before.T_ref_dens_degreeC
    assert after.T_ref_comb_degreeC == before.T_ref_comb_degreeC
    for name in REFERENCE_DEPENDENT:
        assert_allclose(getattr(after, name), getattr(before, name), rtol=1e-12, err_msg=name)


def test_mixture_records_its_reference_temperatures():
    mixture = _hydrogen_15c()
    assert (mixture.T_ref_dens_degreeC, mixture.T_ref_comb_degreeC) == (15.0, 15.0)
    default = calculate_gas_mixture(50 * bar, 300.0, OrderedDict({"hydrogen": 1.0}))
    assert (default.T_ref_dens_degreeC, default.T_ref_comb_degreeC) == (0.0, 25.0)
    # The non-default references matter: otherwise the tests below prove nothing.
    assert default.standard_density / mixture.standard_density == pytest.approx(288.15 / 273.15)


def test_update_gas_mixture_keeps_reference_temperatures():
    mixture = _hydrogen_15c()
    before = _hydrogen_15c()
    update_gas_mixture(mixture)
    _assert_same_reference_properties(mixture, before)


def test_node_update_keeps_reference_temperatures():
    node = Node(node_index=1, pressure_pa=50 * bar, temperature=300.0,
                gas_composition=OrderedDict({"hydrogen": 1.0}), node_type="reference")
    node.gas_mixture = _hydrogen_15c()
    node.update_gas_mixture()
    _assert_same_reference_properties(node.gas_mixture, _hydrogen_15c())


def test_network_node_update_keeps_reference_temperatures():
    hydrogen = OrderedDict({"hydrogen": 1.0})
    source = Node(node_index=1, pressure_pa=50 * bar, temperature=300.0,
                  gas_composition=hydrogen, node_type="reference")
    demand = Node(node_index=2, pressure_pa=49 * bar, volumetric_flow=10.0, temperature=300.0,
                  gas_composition=hydrogen, node_type="demand")
    pipe = Pipeline(pipeline_index=1, inlet=source, outlet=demand, diameter=0.5,
                    length=5_000, efficiency=0.95, roughness=1e-4)
    network = Network(nodes={1: source, 2: demand}, pipelines={1: pipe})
    for node in network.nodes.values():
        node.gas_mixture = _hydrogen_15c(node.pressure, node.temperature)

    network.update_node_parameters(
        pressure=[50 * bar, 49 * bar], flow=[-10.0, 10.0], temperature=[300.0, 300.0]
    )

    for node in network.nodes.values():
        _assert_same_reference_properties(
            node.gas_mixture, _hydrogen_15c(node.pressure, node.temperature)
        )
