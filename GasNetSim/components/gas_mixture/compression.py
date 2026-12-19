"""Reversible compression work of a gas of fixed composition.

Every quantity is evaluated with GERG-2008 at the state it refers to. Results
are per kilogram of gas; GERG-2008 itself works per mole, so molar enthalpy,
entropy and Gibbs energy differences are divided by the molar mass once.

Single gas phase only: GERG-2008 does not locate phase boundaries, and a state
inside the two-phase region is evaluated as a metastable gas or liquid.
"""
import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .eos.gerg2008_constants import NcGERG, RGERG
from .eos.gerg2008_numba import (
    Alpha0GERG_numba,
    AlpharGERG_numba,
    DensityGERG_numba,
    MolarMassGERG_numba,
    enthalpy_numba,
    entropy_numba,
    gibbs_energy_numba,
    isentropic_exponent_numba,
    isobaric_heat_capacity_numba,
    isochoric_heat_capacity_numba,
)
from ...utils.exception import GasStateError

# Below this relative pressure rise, (p2 - p1) / p1, the work is the leading
# term (p2 - p1) / rho1 of both reversible processes: the next term is smaller
# by about half the relative rise, while differences of GERG-2008 enthalpy or
# Gibbs energy lose their accuracy to the density solver's tolerance.
SMALL_PRESSURE_RISE = 1e-6

# Accepted isentropic outlet temperature: the entropy residual, expressed as a
# temperature error (residual * T / Cp), must be below this [K].
OUTLET_TEMPERATURE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class GasState:
    """GERG-2008 properties of one state (pressure [Pa], temperature [K])."""

    pressure: float
    temperature: float
    molar_mass: float  # kg/mol
    density: float  # kg/m3
    Z: float
    enthalpy: float  # J/mol
    entropy: float  # J/(mol K)
    gibbs_energy: float  # J/mol
    cp_molar: float  # J/(mol K)
    cv_molar: float  # J/(mol K)
    isentropic_exponent: float  # kappa = w^2 rho / p

    @property
    def R_specific(self):
        """Specific gas constant [J/(kg K)]."""
        return RGERG / self.molar_mass


def checked_composition(x):
    """Validate mole fractions before calling the fixed-size GERG kernels."""
    try:
        composition = np.ascontiguousarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GasStateError("Expected numeric GERG-2008 mole fractions.") from exc
    if (
        composition.shape != (NcGERG,)
        or not np.all(np.isfinite(composition))
        or np.any(composition < 0)
        or abs(composition.sum() - 1.0) > 1e-7  # allow float32 rounding
    ):
        raise GasStateError(
            f"Expected {NcGERG} finite nonnegative GERG-2008 mole fractions summing to one."
        )
    return composition


def gas_state(pressure, temperature, x):
    """GERG-2008 state at ``pressure`` [Pa] and ``temperature`` [K].

    Raises GasStateError for a non-physical input, when the density iteration
    does not converge (GERG-2008 then returns the ideal-gas density, which
    would give finite but wrong properties) or when a property is not finite
    or not positive where it must be.
    """
    if not (
        pressure is not None and temperature is not None
        and math.isfinite(pressure) and pressure > 0
        and math.isfinite(temperature) and temperature > 0
    ):
        raise GasStateError(
            f"Gas state outside the equation of state's domain: p={pressure!r} Pa, "
            f"T={temperature!r} K (both must be finite and positive)."
        )
    x = checked_composition(x)
    ierr, herr, molar_density = DensityGERG_numba(pressure / 1000.0, temperature, x, 0)
    if ierr != 0 or not (math.isfinite(molar_density) and molar_density > 0):
        raise GasStateError(
            f"GERG-2008 density not found at p={pressure:.6g} Pa, T={temperature:.6g} K: {herr}"
        )
    a0 = Alpha0GERG_numba(temperature, molar_density, x)
    ar = AlpharGERG_numba(temperature, x, 1, 0, molar_density)
    molar_mass_g = MolarMassGERG_numba(x)
    state = GasState(
        pressure=pressure,
        temperature=temperature,
        molar_mass=molar_mass_g / 1000.0,
        density=molar_density * molar_mass_g,  # mol/l * g/mol = kg/m3
        Z=1.0 + ar[0][1],
        enthalpy=enthalpy_numba(RGERG, temperature, a0, ar),
        entropy=entropy_numba(RGERG, a0, ar),
        gibbs_energy=gibbs_energy_numba(RGERG, temperature, a0, ar),
        cp_molar=isobaric_heat_capacity_numba(temperature, molar_density, RGERG, a0, ar),
        cv_molar=isochoric_heat_capacity_numba(RGERG, a0, ar),
        isentropic_exponent=isentropic_exponent_numba(temperature, molar_density, RGERG, a0, ar, x),
    )
    values = (state.enthalpy, state.entropy, state.gibbs_energy)
    positive = (state.Z, state.density, state.cp_molar, state.cv_molar, state.isentropic_exponent)
    if not all(math.isfinite(v) for v in values + positive) or min(positive) <= 0:
        raise GasStateError(
            f"GERG-2008 gave non-physical properties at p={pressure:.6g} Pa, "
            f"T={temperature:.6g} K (cp={state.cp_molar!r} J/(mol K), "
            f"kappa={state.isentropic_exponent!r})."
        )
    return state


def ideal_gas_heat_capacity(temperature, x):
    """Ideal-gas isobaric heat capacity cp0 [J/(kg K)] at ``temperature``.

    From the ideal part of the GERG-2008 Helmholtz energy: cv0 = -R a0_tautau,
    cp0 = cv0 + R. a0_tautau does not depend on density; any positive molar
    density gives the same value.
    """
    if not (temperature is not None and math.isfinite(temperature) and temperature > 0):
        raise GasStateError(f"Temperature must be finite and positive, got {temperature!r} K.")
    x = checked_composition(x)
    a0 = Alpha0GERG_numba(temperature, 1.0, x)
    cp0 = (1.0 - a0[2]) * RGERG / (MolarMassGERG_numba(x) / 1000.0)
    if not (math.isfinite(cp0) and cp0 > 0):
        raise GasStateError(f"Ideal-gas heat capacity is not positive at T={temperature!r} K.")
    return cp0


def check_pressure_rise(p1, p2):
    if not (p2 is not None and math.isfinite(p2) and p2 > 0):
        raise GasStateError(f"Outlet pressure must be finite and positive, got {p2!r} Pa.")
    if p2 < p1:
        raise ValueError(
            f"Outlet pressure {p2:.6g} Pa is below inlet pressure {p1:.6g} Pa: "
            "expansion is not compression."
        )


def isentropic_outlet_temperature(p1, t1, p2, x, inlet=None):
    """Temperature T2s [K] at ``p2`` with the entropy of the inlet state.

    Newton's method on s(p2, T) - s1 with ds/dT = cp/T, started from the
    ideal-gas estimate with the inlet isentropic exponent; Brent's method on
    a bracket if Newton does not converge. The entropy residual of the result
    is checked in either case.
    """
    inlet = inlet or gas_state(p1, t1, x)
    check_pressure_rise(p1, p2)
    if p2 == p1:
        return t1

    def residual(temperature):
        state = gas_state(p2, temperature, x)
        return state.entropy - inlet.entropy, state

    def accepted(temperature):
        value, state = residual(temperature)
        return abs(value) * temperature / state.cp_molar <= OUTLET_TEMPERATURE_TOLERANCE

    kappa = inlet.isentropic_exponent
    temperature = t1 * math.exp((kappa - 1.0) / kappa * math.log(p2 / p1))
    try:
        for _ in range(50):
            value, state = residual(temperature)
            step = value * temperature / state.cp_molar
            temperature -= step
            if not (math.isfinite(temperature) and temperature > 0):
                break
            if abs(step) <= 1e-9 * temperature:
                if accepted(temperature):
                    return temperature
                break
    except GasStateError:
        pass

    # Fallback: entropy rises with temperature at fixed pressure, and the
    # isentropic outlet of a compression is not colder than the inlet.
    low, high = t1, t1 * 1.5
    for _ in range(20):
        if residual(high)[0] > 0:
            break
        low, high = high, high * 1.5
    else:
        raise RuntimeError(
            f"Isentropic outlet temperature not bracketed for p1={p1:.6g} Pa, "
            f"T1={t1:.6g} K, p2={p2:.6g} Pa."
        )
    temperature = brentq(lambda t: residual(t)[0], low, high, xtol=1e-10, rtol=1e-14, maxiter=200)
    if not accepted(temperature):
        raise RuntimeError(
            f"Isentropic outlet temperature did not converge for p1={p1:.6g} Pa, "
            f"T1={t1:.6g} K, p2={p2:.6g} Pa."
        )
    return temperature


def isentropic_work(p1, t1, p2, x):
    """Reversible isentropic compression work h(p2, T2s) - h(p1, T1) [J/kg]."""
    inlet = gas_state(p1, t1, x)
    check_pressure_rise(p1, p2)
    if (p2 - p1) <= SMALL_PRESSURE_RISE * p1:
        return (p2 - p1) / inlet.density
    t2s = isentropic_outlet_temperature(p1, t1, p2, x, inlet=inlet)
    return (gas_state(p2, t2s, x).enthalpy - inlet.enthalpy) / inlet.molar_mass


def isothermal_work(p1, t1, p2, x):
    """Reversible isothermal compression work g(p2, T1) - g(p1, T1) [J/kg].

    Equal to the integral of dp / rho at T1: dg = v dp - s dT.
    """
    inlet = gas_state(p1, t1, x)
    check_pressure_rise(p1, p2)
    if (p2 - p1) <= SMALL_PRESSURE_RISE * p1:
        return (p2 - p1) / inlet.density
    return (gas_state(p2, t1, x).gibbs_energy - inlet.gibbs_energy) / inlet.molar_mass
