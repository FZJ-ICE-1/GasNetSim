#  #!/usr/bin/env python
#  -*- coding: utf-8 -*-
#  ******************************************************************************
#    Copyright (c) 2022.
#    Developed by Yifei Lu
#    Last change on 1/17/22, 11:21 AM
#    Last change by yifei
#   *****************************************************************************
import math

import numpy as np
from scipy.constants import zero_Celsius

from ..utils.exception import GasStateError
from .gas_mixture import compression
from .gas_mixture.eos.gerg2008_constants import RGERG
from .gas_mixture.thermochemistry import CalculateHeatingValuesMolar_numba
from .gas_mixture.eos.gerg2008_numba import MolarMassGERG_numba
from .node import *


class ReverseFlowError(RuntimeError):
    """A solution needs gas to flow backwards through a compressor.

    A RuntimeError, like the other rejected solves, so that a time series
    records the step as failed."""
    pass


THERMODYNAMIC_PROCESSES = ("isentropic", "isothermal")
POWER_MODELS = ("real_gas_exact", "real_gas_approx", "ideal_gas")
ELECTRIC_DRIVES = ("electric",)
FUEL_DRIVES = ("gas_turbine", "gas_engine")
DRIVES = ELECTRIC_DRIVES + FUEL_DRIVES

# Negative flow [sm3/s] treated as zero when reporting energy. A network
# solve sets it to the solve's tolerance, the threshold below which it
# accepted a compressor's flow as forward (see ReverseFlowError); the default
# is the default tolerance of Network.simulation.
DEFAULT_REVERSE_FLOW_TOLERANCE = 1e-3


def _is_number(value):
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


def _efficiency(value, name):
    if not (_is_number(value) and math.isfinite(value) and 0 < value <= 1):
        raise ValueError(f"{name} must be a number in (0, 1], got {value!r}.")
    return float(value)


def _expm1_ratio(y):
    """expm1(y) / y, equal to 1 at y = 0."""
    return math.expm1(y) / y if y != 0 else 1.0


class Compressor:
    """
    Compressor station between two nodes.

    Hydraulics: the network solve holds ``outlet.pressure`` at
    ``compression_ratio * inlet.pressure`` and finds ``flow_rate`` [sm3/s].

    Energy (reporting only; nothing here changes the network): the methods
    use the state when they are called, i.e. the inlet node's current
    pressure, temperature and gas, the outlet node's pressure and the flow.

    - Specific work w [J/kg]: reversible work of compressing 1 kg of inlet gas
      from p1 to p2 along ``thermodynamic_process``:

      =================== ============================================ =========================
      ``power_model``     isentropic                                   isothermal
      =================== ============================================ =========================
      ``real_gas_exact``  h(p2, T2s) - h(p1, T1), s(p2, T2s) = s1      g(p2, T1) - g(p1, T1)
      ``real_gas_approx`` Z1 Rs T1 k/(k-1) (r^((k-1)/k) - 1)           Z1 Rs T1 ln r
      ``ideal_gas``       cp0 T1 (r^(Rs/cp0) - 1)                      Rs T1 ln r
      =================== ============================================ =========================

      r = p2/p1; all properties are GERG-2008 at the inlet state (p1, T1).
      Z1 is the compressibility factor and k the real-gas isentropic exponent
      w^2 rho / p (w: speed of sound) at the inlet. cp0 is the ideal-gas
      isobaric heat capacity at T1, held constant: ``ideal_gas`` is the
      constant-cp ideal-gas approximation, not the real-gas c_p in the
      ideal-gas formula. ``real_gas_exact`` is the default.
    - ``efficiency`` (0, 1]: overall compressor efficiency, reversible gas
      power over shaft power, including mechanical losses. It is the
      isentropic or the isothermal efficiency, by ``thermodynamic_process``.
    - Shaft power [MW]: m w / efficiency, with mass flow
      m = ``flow_rate`` * inlet standard density (as in the network balances),
      or ``mass_flow_rate`` [kg/s] when ``flow_rate`` is None.
    - ``drive`` and ``drive_efficiency`` (0, 1], required for drive input:
      for ``electric`` the motor efficiency, shaft power over electric power;
      for ``gas_turbine`` and ``gas_engine`` shaft power over fuel power on a
      lower-heating-value basis. Fuel consumption [kg/s] = fuel power / LHV
      of the fuel gas (the inlet gas unless given). Fuel is not withdrawn
      from the network.

    Single gas phase, fixed composition; no outlet temperature is returned
    or passed to the network.
    """

    def __init__(
        self,
        compressor_index: int,
        inlet: Node,
        outlet: Node,
        drive="electric",
        compression_ratio=1.1,
        thermodynamic_process="isentropic",
        efficiency=0.85,
        gas_density=None,
        *,
        power_model="real_gas_exact",
        drive_efficiency=None,
    ):
        if thermodynamic_process not in THERMODYNAMIC_PROCESSES:
            raise ValueError(
                "Only isentropic or isothermal process is currently supported."
            )
        if power_model not in POWER_MODELS:
            raise ValueError(
                f"Unknown compressor power model {power_model!r}; choose one of {POWER_MODELS}."
            )
        if drive not in DRIVES:
            raise ValueError(f"Unknown compressor drive {drive!r}; choose one of {DRIVES}.")
        self.compressor_index = compressor_index
        self.inlet = inlet
        self.outlet = outlet
        self.inlet_index = inlet.index
        self.outlet_index = outlet.index
        self.drive = drive
        self.compression_ratio = compression_ratio
        self.efficiency = _efficiency(efficiency, "Compressor efficiency")
        self.drive_efficiency = (
            None if drive_efficiency is None
            else _efficiency(drive_efficiency, "Compressor drive_efficiency")
        )
        self.thermodynamic_process = thermodynamic_process
        self.power_model = power_model
        self.gas_density = gas_density or inlet.gas_mixture.density
        self.reverse_flow_tolerance = DEFAULT_REVERSE_FLOW_TOLERANCE

        self.mass_flow_rate = None
        self.flow_rate = None  # Volumetric flow rate
        self.power_consumption_value = 0.0
        self.gas_mixture = inlet.gas_mixture

        # Gas composition tracking (for compatibility with Pipeline interface)
        self.outflow_composition = inlet.gas_mixture.eos_composition if hasattr(inlet.gas_mixture, 'eos_composition') else None

    # Informational properties of the current inlet state. The energy
    # calculations do not use them.
    @property
    def T1(self):
        """Inlet temperature [K]."""
        return self.inlet.temperature

    @property
    def cp(self):
        """Real-gas isobaric heat capacity at the inlet state [J/(kg K)]."""
        state = self._inlet_state()
        return state.cp_molar / state.molar_mass

    @property
    def cv(self):
        """Real-gas isochoric heat capacity at the inlet state [J/(kg K)]."""
        state = self._inlet_state()
        return state.cv_molar / state.molar_mass

    @property
    def n(self):
        """Legacy exponent: cp/cv at the inlet state for an isentropic
        process (not the real-gas isentropic exponent), 1 for isothermal."""
        if self.thermodynamic_process == "isothermal":
            return 1
        state = self._inlet_state()
        return state.cp_molar / state.cv_molar

    def _composition(self):
        gas = self.inlet.gas_mixture
        method = getattr(gas, "method", "GERG-2008")
        if method != "GERG-2008":
            raise ValueError(
                f"Compressor {self.compressor_index}: the energy calculation needs a "
                f"GERG-2008 gas mixture, the inlet gas uses {method!r}."
            )
        return gas.eos_composition

    def _inlet_state(self):
        return compression.gas_state(self.inlet.pressure, self.inlet.temperature, self._composition())

    def _mass_flow(self):
        """Mass flow [kg/s] to report energy for; 0 for no flow.

        ``flow_rate`` [sm3/s] takes precedence, even when it is 0; a negative
        value within ``reverse_flow_tolerance`` [sm3/s] counts as no flow.
        ``mass_flow_rate`` [kg/s] is used only when ``flow_rate`` is None, and
        must not be negative.
        """
        if self.flow_rate is not None:
            q = self.flow_rate
            if not math.isfinite(q):
                raise ValueError(f"Compressor {self.compressor_index}: flow rate {q!r} is not finite.")
            if q < -self.reverse_flow_tolerance:
                raise ReverseFlowError(
                    f"Compressor {self.compressor_index}: reverse flow {q:.6g} sm3/s; "
                    "energy is reported for forward flow only."
                )
            if q <= 0:
                return 0.0
            gas = self.inlet.gas_mixture
            rho = gas.standard_density
            if not (_is_number(rho) and math.isfinite(rho) and rho > 0):
                raise GasStateError(f"Invalid inlet standard density {rho!r} kg/sm3.")
            # Composition tracking may have replaced x since the last property
            # update. Use the same ideal standard-volume basis as GasMixture,
            # without changing any stored properties during reporting.
            state = gas.evaluated_state
            if state is not None and not np.array_equal(state[2], gas.eos_composition):
                x = compression.checked_composition(self._composition())
                p_ref = gas.p_ref_dens_Pa
                t_ref = gas.T_ref_dens_degreeC + zero_Celsius
                if not (math.isfinite(p_ref) and p_ref > 0 and math.isfinite(t_ref) and t_ref > 0):
                    raise GasStateError("Invalid standard conditions for the inlet gas.")
                rho = p_ref * (MolarMassGERG_numba(x) / 1000.0) / (RGERG * t_ref)
            return q * rho
        m = self.mass_flow_rate
        if m is None:
            return 0.0
        if not math.isfinite(m):
            raise ValueError(f"Compressor {self.compressor_index}: mass flow {m!r} is not finite.")
        if m < 0:
            raise ReverseFlowError(
                f"Compressor {self.compressor_index}: reverse mass flow {m:.6g} kg/s; "
                "energy is reported for forward flow only."
            )
        return m

    def calculate_specific_work(self, r=None):
        """Reversible specific compression work [J/kg], without ``efficiency``.

        Uses ``power_model`` and ``thermodynamic_process`` at the current inlet
        state. The pressure ratio is the actual p_out/p_in unless ``r`` is
        given (a ratio >= 1). Independent of the flow.
        """
        x = self._composition()
        p1, t1 = self.inlet.pressure, self.inlet.temperature
        if r is None:
            p2 = self.outlet.pressure
        else:
            if not (_is_number(r) and math.isfinite(r) and r > 0):
                raise ValueError(
                    f"Compressor {self.compressor_index}: pressure ratio must be a positive number, got {r!r}."
                )
            if r < 1:
                raise ValueError(
                    f"Compressor {self.compressor_index}: pressure ratio {r!r} below 1 is expansion, not compression."
                )
            p2 = None if p1 is None else p1 * r
        # These public settings can be changed between reports.
        if self.thermodynamic_process not in THERMODYNAMIC_PROCESSES:
            raise ValueError(f"Unknown thermodynamic process {self.thermodynamic_process!r}.")
        if self.power_model not in POWER_MODELS:
            raise ValueError(f"Unknown compressor power model {self.power_model!r}.")
        isothermal = self.thermodynamic_process == "isothermal"

        if self.power_model == "real_gas_exact":
            work = compression.isothermal_work if isothermal else compression.isentropic_work
            return work(p1, t1, p2, x)

        inlet = compression.gas_state(p1, t1, x)
        compression.check_pressure_rise(p1, p2)
        log_r = math.log1p((p2 - p1) / p1)
        if self.power_model == "real_gas_approx":
            zrt = inlet.Z * inlet.R_specific * t1
            if isothermal:
                return zrt * log_r
            k = inlet.isentropic_exponent
            # Z Rs T1 k/(k-1) (r^((k-1)/k) - 1), written so that k -> 1 gives Z Rs T1 ln r.
            return zrt * log_r * _expm1_ratio((k - 1) / k * log_r)
        # ideal_gas
        if isothermal:
            return inlet.R_specific * t1 * log_r
        cp0 = compression.ideal_gas_heat_capacity(t1, x)
        return cp0 * t1 * math.expm1(inlet.R_specific / cp0 * log_r)

    def calculate_shaft_power(self):
        """Shaft power [MW]: mass flow * specific work / ``efficiency``."""
        efficiency = _efficiency(self.efficiency, "Compressor efficiency")
        mass_flow = self._mass_flow()
        if mass_flow == 0:
            return 0.0
        return mass_flow * self.calculate_specific_work() / efficiency / 1e6

    def _drive_input_power(self):
        if self.drive_efficiency is None:
            raise ValueError(
                f"Compressor {self.compressor_index}: set drive_efficiency to calculate "
                "the drive's input power."
            )
        efficiency = _efficiency(self.drive_efficiency, "Compressor drive_efficiency")
        return self.calculate_shaft_power() / efficiency

    def calculate_electric_power(self):
        """Electric input power [MW] of an electric drive."""
        if self.drive not in ELECTRIC_DRIVES:
            raise ValueError(
                f"Compressor {self.compressor_index} has drive {self.drive!r}; "
                "electric power applies to electric drives only."
            )
        return self._drive_input_power()

    def calculate_fuel_power(self):
        """Fuel input power [MW, lower heating value] of a gas turbine or engine."""
        if self.drive not in FUEL_DRIVES:
            raise ValueError(
                f"Compressor {self.compressor_index} has drive {self.drive!r}; "
                f"fuel power applies to {FUEL_DRIVES} only."
            )
        return self._drive_input_power()

    def calculate_fuel_consumption(self, fuel_gas_mixture=None):
        """Fuel mass flow [kg/s] of a gas turbine or engine.

        The fuel is the inlet gas unless ``fuel_gas_mixture`` is given. Its
        lower heating value is evaluated from its composition at its
        combustion reference temperature. The fuel is not withdrawn from the
        network.
        """
        fuel_power = self.calculate_fuel_power()
        fuel = self.inlet.gas_mixture if fuel_gas_mixture is None else fuel_gas_mixture
        x = compression.checked_composition(fuel.eos_composition)
        lhv_molar, _ = CalculateHeatingValuesMolar_numba(x, reference_temp=fuel.T_ref_comb_degreeC)
        lhv = lhv_molar / MolarMassGERG_numba(x) * 1e3  # J/kg
        if not (math.isfinite(lhv) and lhv > 0):
            raise ValueError(
                f"Compressor {self.compressor_index}: fuel gas has no positive lower "
                f"heating value ({lhv!r} J/kg)."
            )
        return fuel_power * 1e6 / lhv

    def calculate_input_power(self):
        """Drive input power [MW]: electric power, or fuel power (LHV)."""
        if self.drive in ELECTRIC_DRIVES:
            return self.calculate_electric_power()
        return self.calculate_fuel_power()

    def calculate_power(self):
        """Shaft power [MW] (legacy name); stored in ``power_consumption_value``."""
        self.power_consumption_value = self.calculate_shaft_power()
        return self.power_consumption_value

    def power_consumption(self):
        """Legacy method name for backward compatibility."""
        return self.calculate_power()

    def calc_pipe_slope_correction(self):
        """Compressors don't have slope correction."""
        return 0

    def update_gas_mixture(self):
        """Update gas mixture based on flow direction."""
        if self.flow_rate is None or self.flow_rate >= 0:
            self.gas_mixture = self.inlet.gas_mixture
        else:
            self.gas_mixture = self.outlet.gas_mixture

    def calc_flow_rate(self):
        """Return the calculated flow rate."""
        return self.flow_rate if self.flow_rate is not None else 0.0

    def calculate_stable_flow_rate(self, tol=0.001):
        """
        Calculate stable flow rate for compressor.
        For compressors, this is typically determined by mass balance.
        """
        return self.calc_flow_rate()

    def calc_gas_mass_flow(self):
        """Calculate gas mass flow rate through the compressor."""
        q = self.calc_flow_rate()
        std_density = self.gas_mixture.standard_density if hasattr(self.gas_mixture, 'standard_density') else 0.8  # kg/sm3
        return q * std_density

    def calc_flow_velocity(self):
        """Calculate flow velocity - not applicable for compressors."""
        return 0.0
