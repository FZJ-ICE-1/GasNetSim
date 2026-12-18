"""Check LBC against its published cP/atm formulation, independently of the calculator."""
import numpy as np
import pytest

from GasNetSim.components.gas_mixture import calculate_gas_mixture
from GasNetSim.components.gas_mixture.gas_mixture import update_gas_mixture
from GasNetSim.components.gas_mixture.viscosity import ViscosityMethod, calculate_viscosity
from GasNetSim.components.gas_mixture.viscosity.core import VISCOSITY_COMPONENT_PROPERTIES


def reference_lbc(temperature, composition, density):
    # Lohrenz--Bray--Clark: viscosity in cP, pressure in atm, mass in g/mol.
    mass, tc, pc, vc = VISCOSITY_COMPONENT_PROPERTIES[:, :4].T
    pc = pc / 101325.0
    xi = tc ** (1 / 6) / (np.sqrt(mass) * pc ** (2 / 3))
    tr = temperature / tc
    dilute = np.where(
        tr <= 1.5,
        34e-5 * tr ** 0.94 / xi,
        17.78e-5 * np.maximum(4.58 * tr - 1.67, 0) ** 0.625 / xi,
    )
    mu0 = np.dot(composition, dilute * np.sqrt(mass)) / np.dot(composition, np.sqrt(mass))
    mixture_mass = np.dot(composition, mass)
    mixture_xi = np.dot(composition, tc) ** (1 / 6) / (
        np.sqrt(mixture_mass) * np.dot(composition, pc) ** (2 / 3)
    )
    reduced_density = density / (mixture_mass / 1000) * np.dot(composition, vc)
    polynomial = np.polynomial.polynomial.polyval(
        reduced_density, [0.1023, 0.023364, 0.058533, -0.040758, 0.0093324]
    )
    return (mu0 + (polynomial ** 4 - 1e-4) / mixture_xi) * 1e-3


@pytest.mark.parametrize("composition", [
    {"methane": 1.0},
    {"methane": 0.70, "ethane": 0.10, "nitrogen": 0.05, "hydrogen": 0.15},
])
@pytest.mark.parametrize("pressure", [1e5, 5e6, 2e7])
def test_factory_default_matches_independent_lbc(composition, pressure):
    gas = calculate_gas_mixture(pressure, 300.0, composition)
    assert gas.viscosity_method == "LBC"
    assert gas.viscosity == pytest.approx(
        reference_lbc(gas.temperature, gas.eos_composition, gas.density), rel=1e-12
    )


def test_pressure_update_and_explicit_herning_override():
    gas = calculate_gas_mixture(1e5, 300.0, {"methane": 1.0})
    dilute_viscosity = gas.viscosity
    gas.pressure = 1e7
    update_gas_mixture(gas)
    assert gas.viscosity > dilute_viscosity
    assert gas.viscosity == pytest.approx(reference_lbc(300, gas.eos_composition, gas.density))
    legacy = calculate_gas_mixture(1e7, 300.0, {"methane": 1.0}, viscosity_method="Herning-Zipperer")
    assert legacy.viscosity == pytest.approx(calculate_viscosity(
        300, 1e7, legacy.eos_composition, ViscosityMethod.HERNING_ZIPPERER
    ))
    assert legacy.viscosity != pytest.approx(gas.viscosity)
    legacy.pressure = 5e6
    update_gas_mixture(legacy)
    assert legacy.viscosity_method == "Herning-Zipperer"


def test_explicit_lbc_without_density_has_clear_error():
    gas = calculate_gas_mixture(1e5, 300.0, {"methane": 1.0})
    with pytest.raises(ValueError, match="Density is required"):
        calculate_viscosity(300, 1e5, gas.eos_composition, ViscosityMethod.LBC)
