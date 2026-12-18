#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 8/7/24, 2:20 PM
#     Last change by yifei
#    *****************************************************************************
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping, Union

import numpy as np
from scipy.constants import atm, zero_Celsius

from . import standard_conditions
from ...utils.exception import GasStateError
from .eos import (
    calculate_gerg2008_properties,
    convert_gerg2008_to_dictionary,
    convert_to_gerg2008_composition,
)
from .thermochemistry import CalculateHeatingValuesMolar_numba
from .viscosity import ViscosityMethod, calculate_viscosity


CompositionInput = Union[Mapping[str, float], np.ndarray]


@dataclass(eq=False)
class GasMixture:
    """Calculated gas mixture properties."""

    pressure: float
    temperature: float
    composition: OrderedDict
    eos_composition: np.ndarray
    method: str = "GERG-2008"
    viscosity_method: str = "LBC"
    compressibility: float = None
    specific_gravity: float = None
    molar_mass: float = None
    density: float = None
    standard_density: float = None
    joule_thomson_coefficient: float = None
    viscosity: float = None
    heat_capacity_constant_pressure: float = None
    R_specific: float = None
    HHV_J_per_m3: float = None
    HHV_J_per_sm3: float = None
    # Superior Wobbe index HHV_J_per_sm3 / sqrt(SG), SG = M / M_air (ideal-gas
    # relative density, the basis of the ideal-gas standard volume) [J/sm3].
    WI_J_per_sm3: float = None
    HHV_J_per_kg: float = None
    LHV_J_per_m3: float = None
    LHV_J_per_sm3: float = None
    LHV_J_per_kg: float = None
    Z: float = None
    SG: float = None
    MolarMass: float = None
    rho: float = None
    JT: float = None
    Cp: float = None
    Cv: float = None
    # Reference temperatures of the standard-condition properties
    # (standard_density, *_per_sm3) and of the heating values [degC]. Kept so
    # that recalculating the mixture (update_gas_mixture) uses the same ones.
    T_ref_dens_degreeC: float = 0.0
    T_ref_comb_degreeC: float = 25.0
    # Reference pressure of the standard-condition properties [Pa].
    p_ref_dens_Pa: float = atm
    # (pressure, temperature, EOS composition) the properties above were
    # computed at. Kept separately because callers overwrite eos_composition
    # (e.g. composition tracking) before the properties are recomputed.
    evaluated_state: tuple = field(default=None, repr=False)


def calculate_gas_mixture(
    pressure: float,
    temperature: float,
    composition: CompositionInput,
    method: str = "GERG-2008",
    viscosity_method: str = "LBC",
    T_ref_dens_degreeC: float = None,
    T_ref_comb_degreeC: float = None,
    p_ref_dens_Pa: float = None,
) -> GasMixture:
    """
    Calculate EOS-backed gas mixture properties.

    Args:
        pressure: Gas pressure [Pa].
        temperature: Gas temperature [K].
        composition: Component mole fractions as a dictionary or GERG-2008 array.
        method: EOS method. Currently only GERG-2008 is supported.
        viscosity_method: Viscosity calculation method; defaults to density-dependent LBC.
        T_ref_dens_degreeC: Reference temperature for standard density and volume conversions [degC];
            default standard_conditions.STANDARD_TEMPERATURE (0 degC), the reference of the pipe law.
        T_ref_comb_degreeC: Reference temperature for heating value calculation [degC];
            default standard_conditions.COMBUSTION_REFERENCE_TEMPERATURE_DEGC (25 degC).
        p_ref_dens_Pa: Reference pressure for standard density and volume conversions [Pa];
            default standard_conditions.STANDARD_PRESSURE (1.01325 bar).

    The mixture records the three reference values it was calculated with
    (see reference_conditions), so that recalculating it keeps them even if
    the standard conditions are changed later.
    """
    _check_gas_state(pressure, temperature)
    if T_ref_dens_degreeC is None:
        T_ref_dens_degreeC = standard_conditions.STANDARD_TEMPERATURE - zero_Celsius
    if T_ref_comb_degreeC is None:
        T_ref_comb_degreeC = standard_conditions.COMBUSTION_REFERENCE_TEMPERATURE_DEGC
    if p_ref_dens_Pa is None:
        p_ref_dens_Pa = standard_conditions.STANDARD_PRESSURE
    p_st = p_ref_dens_Pa
    if method != "GERG-2008":
        raise NotImplementedError(f"Gas mixture method {method!r} is not supported.")

    eos_composition, composition_dict = _prepare_gerg2008_composition(composition)
    eos_mixture = calculate_gerg2008_properties(
        P_Pa=pressure,
        T_K=temperature,
        composition=eos_composition,
    )

    viscosity = calculate_viscosity(
        temperature,
        pressure,
        eos_composition,
        _viscosity_method(viscosity_method),
        density=eos_mixture.rho,
    )
    lhv_molar, hhv_molar = CalculateHeatingValuesMolar_numba(
        eos_composition,
        reference_temp=T_ref_comb_degreeC,
    )
    ref_temp_props_K = T_ref_dens_degreeC + zero_Celsius
    heating_value_sm3_factor = (
        1.0
        / eos_mixture.P
        / 1000.0
        * p_st
        / ref_temp_props_K
        * eos_mixture.T
        * eos_mixture.Z
    )
    standard_density = (
        eos_mixture.rho
        * eos_mixture.T
        / eos_mixture.P
        / 1e3
        * p_st
        / ref_temp_props_K
        * eos_mixture.Z
    )
    hhv_j_per_m3 = hhv_molar * eos_mixture.MolarDensity * 1e3
    lhv_j_per_m3 = lhv_molar * eos_mixture.MolarDensity * 1e3

    return GasMixture(
        pressure=pressure,
        temperature=temperature,
        composition=composition_dict,
        eos_composition=eos_composition,
        method=method,
        viscosity_method=viscosity_method,
        compressibility=eos_mixture.Z,
        specific_gravity=eos_mixture.SG,
        molar_mass=eos_mixture.MolarMass,
        density=eos_mixture.rho,
        standard_density=standard_density,
        joule_thomson_coefficient=eos_mixture.JT,
        viscosity=viscosity,
        heat_capacity_constant_pressure=eos_mixture.Cp,
        R_specific=eos_mixture.R_specific,
        HHV_J_per_m3=hhv_j_per_m3,
        HHV_J_per_sm3=hhv_j_per_m3 * heating_value_sm3_factor,
        WI_J_per_sm3=hhv_j_per_m3 * heating_value_sm3_factor / math.sqrt(eos_mixture.SG),
        HHV_J_per_kg=hhv_molar / eos_mixture.MolarMass * 1e3,
        LHV_J_per_m3=lhv_j_per_m3,
        LHV_J_per_sm3=lhv_j_per_m3 * heating_value_sm3_factor,
        LHV_J_per_kg=lhv_molar / eos_mixture.MolarMass * 1e3,
        Z=eos_mixture.Z,
        SG=eos_mixture.SG,
        MolarMass=eos_mixture.MolarMass,
        rho=eos_mixture.rho,
        JT=eos_mixture.JT,
        Cp=eos_mixture.Cp,
        Cv=eos_mixture.Cv,
        T_ref_dens_degreeC=T_ref_dens_degreeC,
        T_ref_comb_degreeC=T_ref_comb_degreeC,
        p_ref_dens_Pa=p_ref_dens_Pa,
        evaluated_state=(pressure, temperature, eos_composition.copy()),
    )


def properties_are_current(
    gas_mixture: GasMixture,
    pressure: float,
    temperature: float,
    eos_composition: np.ndarray,
    pressure_rtol: float = 0.0,
    composition_atol: float = 0.0,
) -> bool:
    """Whether the mixture's properties are within the given limits of those at
    the requested state: pressure within ``pressure_rtol`` (relative),
    temperature equal, and every mole fraction within ``composition_atol``."""
    state = gas_mixture.evaluated_state
    if state is None:
        return False
    p0, t0, c0 = state
    return (
        temperature == t0
        and abs(pressure - p0) <= pressure_rtol * abs(p0)
        and float(np.max(np.abs(np.asarray(eos_composition) - c0))) <= composition_atol
    )


def _check_gas_state(pressure, temperature):
    """Reject states the EOS cannot evaluate, instead of returning meaningless
    properties (a negative pressure gave Z = 1 and density 0, NaN propagated,
    zero divided by zero)."""
    if pressure is None or temperature is None:
        # Missing input, not a state reached by an iteration (Node falls back
        # to a default state on this).
        raise TypeError(f"Gas state needs pressure and temperature, got p={pressure!r}, T={temperature!r}.")
    if not (math.isfinite(pressure) and pressure > 0 and math.isfinite(temperature) and temperature > 0):
        raise GasStateError(
            f"Gas state outside the equation of state's domain: p={pressure!r} Pa, T={temperature!r} K "
            "(both must be finite and positive)."
        )


def reference_conditions(gas_mixture: GasMixture) -> dict:
    """Reference arguments of ``calculate_gas_mixture`` (density and combustion
    temperatures, standard pressure) that reproduce those ``gas_mixture`` was
    calculated with."""
    return {
        "T_ref_dens_degreeC": gas_mixture.T_ref_dens_degreeC,
        "T_ref_comb_degreeC": gas_mixture.T_ref_comb_degreeC,
        "p_ref_dens_Pa": gas_mixture.p_ref_dens_Pa,
    }


def reference_temperatures(gas_mixture: GasMixture) -> dict:
    """The two reference temperatures of ``gas_mixture``; see reference_conditions,
    which also includes the standard pressure."""
    return {
        "T_ref_dens_degreeC": gas_mixture.T_ref_dens_degreeC,
        "T_ref_comb_degreeC": gas_mixture.T_ref_comb_degreeC,
    }


def _prepare_gerg2008_composition(
    composition: CompositionInput,
) -> tuple[np.ndarray, OrderedDict]:
    if isinstance(composition, np.ndarray):
        eos_composition = np.array(composition, dtype=float, copy=True)
        composition_dict = convert_gerg2008_to_dictionary(eos_composition)
    else:
        composition_dict = OrderedDict(composition)
        eos_composition = convert_to_gerg2008_composition(composition_dict)

    return eos_composition, composition_dict


def sync_composition_from_eos(gas_mixture: GasMixture):
    """Update the ``composition`` dict from the current ``eos_composition`` array."""
    gas_mixture.composition = convert_gerg2008_to_dictionary(gas_mixture.eos_composition)


def update_gas_mixture(gas_mixture: GasMixture):
    """Recalculate all derived properties in-place from current state,
    keeping the mixture's method and reference temperatures."""
    updated = calculate_gas_mixture(
        pressure=gas_mixture.pressure,
        temperature=gas_mixture.temperature,
        composition=gas_mixture.eos_composition,
        method=gas_mixture.method,
        viscosity_method=gas_mixture.viscosity_method,
        **reference_conditions(gas_mixture),
    )
    for field in (
        "composition", "eos_composition", "compressibility", "specific_gravity",
        "molar_mass", "density", "standard_density", "joule_thomson_coefficient",
        "viscosity", "heat_capacity_constant_pressure", "R_specific",
        "HHV_J_per_m3", "HHV_J_per_sm3", "HHV_J_per_kg", "WI_J_per_sm3",
        "LHV_J_per_m3", "LHV_J_per_sm3", "LHV_J_per_kg",
        "Z", "SG", "MolarMass", "rho", "JT", "Cp", "Cv", "evaluated_state",
    ):
        setattr(gas_mixture, field, getattr(updated, field))


def _viscosity_method(method: str) -> ViscosityMethod:
    if method == "LBC":
        return ViscosityMethod.LBC
    if method == "Herning-Zipperer":
        return ViscosityMethod.HERNING_ZIPPERER
    if method == "Lucas":
        return ViscosityMethod.LUCAS
    raise ValueError(f"Unsupported viscosity calculation method: {method}")
