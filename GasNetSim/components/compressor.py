#  #!/usr/bin/env python
#  -*- coding: utf-8 -*-
#  ******************************************************************************
#    Copyright (c) 2022.
#    Developed by Yifei Lu
#    Last change on 1/17/22, 11:21 AM
#    Last change by yifei
#   *****************************************************************************
import logging
import math

from scipy.integrate import quad
from scipy.optimize import root_scalar

from .gas_mixture.GERG2008.gerg2008_numba import PropertiesGERG_numba
from .node import *
from ..utils.exception import GasPropertyError


class ReverseFlowError(Exception):
    """Exception raised when reverse flow is detected in the compressor."""
    pass


POWER_MODELS = ("ideal_gas", "real_gas_approx", "real_gas_exact")


class Compressor:
    """
    Class to formulate compressor stations.

    ``power_model`` selects how the specific compression work is calculated.
    All models use inlet properties from GERG-2008 and divide the work by
    ``efficiency``:

    - ``"ideal_gas"``: ideal-gas relations. Isentropic work is
      c_p T_in (r^((k-1)/k) - 1) with k = c_p/c_v; isothermal work is
      R_s T_in ln(r).
    - ``"real_gas_approx"``: closed-form real-gas approximation with the
      inlet compressibility factor Z and isentropic exponent kappa.
      Isentropic work is Z R_s T_in kappa/(kappa-1) (r^((kappa-1)/kappa) - 1);
      isothermal work is Z R_s T_in ln(r).
    - ``"real_gas_exact"`` (default): GERG-2008 equation of state. Isentropic
      work is h(p_out, T_s) - h(p_in, T_in) with s(p_out, T_s) = s(p_in, T_in);
      isothermal work is the integral of dp / rho(p, T_in).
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
        power_model="real_gas_exact",
    ):
        self.compressor_index = compressor_index
        self.inlet = inlet
        self.outlet = outlet
        self.inlet_index = inlet.index
        self.outlet_index = outlet.index
        self.drive = drive
        self.compression_ratio = compression_ratio
        self.efficiency = efficiency

        if thermodynamic_process not in ("isentropic", "isothermal"):
            raise ValueError(
                "Only isentropic or isothermal process is currently supported."
            )
        self.thermodynamic_process = thermodynamic_process

        if power_model not in POWER_MODELS:
            raise ValueError(
                f"Unknown compressor power model {power_model!r}; "
                f"choose one of {POWER_MODELS}."
            )
        self.power_model = power_model

        self.refresh_gas_properties()

        self.mass_flow_rate = None
        self.flow_rate = None  # Standard volumetric flow rate [Sm3/s]
        self.power_consumption_value = 0.0

        self.standard_density = None

        self.outflow_composition = inlet.gas_mixture.eos_composition if hasattr(inlet.gas_mixture, 'eos_composition') else None

    @property
    def gas_mixture(self):
        """Return the gas mixture at the compressor inlet."""
        return self.inlet.gas_mixture

    def refresh_gas_properties(self):
        """Refresh thermodynamic properties from the current inlet state.

        Raises ``GasPropertyError`` if the mixture cannot supply cp/cv.
        """
        gas_mixture = self.inlet.gas_mixture
        if gas_mixture is None:
            raise GasPropertyError(
                f"Compressor {self.compressor_index}: inlet node has no gas "
                "mixture to read cp/cv from."
            )
        try:
            cp, cv = gas_mixture.heat_capacities()
        except GasPropertyError as exc:
            raise GasPropertyError(
                f"Compressor {self.compressor_index}: {exc}"
            ) from exc

        self.cp = cp
        self.cv = cv
        self.T1 = self.inlet.temperature
        self.n = cp / cv if self.thermodynamic_process == "isentropic" else 1

        # n is retained as the ideal-gas heat-capacity ratio.
        self.kappa = getattr(gas_mixture, "isentropic_exponent", None)
        self.Z = getattr(gas_mixture, "compressibility", None)
        self.R_specific = getattr(gas_mixture, "R_specific", None)

    def validate_flow_direction(self, flow_tolerance=1e-6):
        """Validate that gas flows from the inlet to the outlet.

        Negative flows within ``flow_tolerance`` [Sm3/s] are treated as
        numerical noise.
        """
        if self.flow_rate is not None and self.flow_rate < -flow_tolerance:
            raise ReverseFlowError(
                f"Compressor {self.compressor_index}: reverse flow "
                f"Q_c = {self.flow_rate:.6g} Sm3/s at a fixed compression "
                f"ratio {self.compression_ratio}; the converged state is not "
                "physical for this station."
            )

    def calculate_power(self):
        """
        Calculate the power consumption of the compressor.
        Returns power consumption in MW.

        The calculation uses the standard volumetric flow rate and properties
        evaluated at the inlet.
        """
        self.validate_flow_direction()
        if self.flow_rate is None or self.flow_rate <= 0:
            self.power_consumption_value = 0.0
            return self.power_consumption_value

        self.refresh_gas_properties()
        self.mass_flow_rate = self.calc_gas_mass_flow()

        mass_flow_rate = self.mass_flow_rate
        r = self.compression_ratio

        specific_work = self.calculate_specific_work(r)

        self.power_consumption_value = (
            mass_flow_rate * specific_work / self.efficiency / 1e6  # -> MW
        )

        return self.power_consumption_value

    def calculate_specific_work(self, r=None):
        """Return the reversible specific compression work [J/kg].

        Uses ``power_model`` and ``thermodynamic_process`` at the current
        inlet state. ``r`` defaults to ``compression_ratio``. The result
        excludes ``efficiency``.
        """
        if r is None:
            r = self.compression_ratio
        if r <= 0:
            raise ValueError(f"Compressor {self.compressor_index}: compression ratio must be positive.")
        if r == 1:
            return 0.0
        isothermal = self.thermodynamic_process == "isothermal"

        if self.power_model == "ideal_gas":
            if isothermal:
                self._require_properties(R_specific=self.R_specific)
                return self.R_specific * self.T1 * math.log(r)
            return self.cp * self.T1 * (r ** ((self.n - 1) / self.n) - 1)

        if self.power_model == "real_gas_approx":
            self._require_properties(Z=self.Z, R_specific=self.R_specific)
            if isothermal:
                return self.Z * self.R_specific * self.T1 * math.log(r)
            self._require_properties(kappa=self.kappa)
            k = self.kappa
            return (
                self.Z * self.R_specific * self.T1
                * k / (k - 1) * (r ** ((k - 1) / k) - 1)
            )

        return self._real_gas_exact_work(r, isothermal)

    def _require_properties(self, **properties):
        missing = [name for name, value in properties.items() if value is None]
        if missing:
            raise GasPropertyError(
                f"Compressor {self.compressor_index}: gas mixture supplied no "
                f"{', '.join(missing)} for power model {self.power_model!r}."
            )

    def _real_gas_exact_work(self, r, isothermal):
        """GERG-2008 compression work for a single gas phase [J/kg]."""
        gas_mixture = self.inlet.gas_mixture
        if getattr(gas_mixture, "method", "GERG-2008") != "GERG-2008":
            raise GasPropertyError(
                f"Compressor {self.compressor_index}: power model "
                "'real_gas_exact' requires the GERG-2008 equation of state."
            )
        composition = gas_mixture.eos_composition
        p_in = self.inlet.pressure
        if p_in is None or not p_in > 0:
            raise ValueError(
                f"Compressor {self.compressor_index}: inlet pressure must be positive."
            )
        p_out = p_in * r
        t_in = self.T1

        def properties(pressure_pa, temperature):
            # GERG-2008 routine: pressure in kPa; returns molar enthalpy and
            # entropy [J/mol, J/(mol K)], molar Cp [J/(mol K)], molar mass
            # [g/mol] and density [kg/m3].
            return PropertiesGERG_numba(T=temperature, P=pressure_pa / 1000.0, x=composition)

        if isothermal:
            work, _ = quad(lambda p: 1.0 / properties(p, t_in)[17], p_in, p_out)
            return work

        inlet = properties(p_in, t_in)
        s_in, h_in, molar_mass = inlet[8], inlet[7], inlet[0]

        def entropy_residual(temperature):
            state = properties(p_out, temperature)
            return state[8] - s_in, state[10] / temperature

        # Ideal-gas start value; the entropy equation fixes the real-gas T_s.
        guess = t_in * r ** ((self.n - 1) / self.n)
        solution = root_scalar(entropy_residual, method="newton", x0=guess, fprime=True)
        if not solution.converged:
            raise RuntimeError(
                f"Compressor {self.compressor_index}: isentropic outlet temperature did not converge."
            )
        h_out = properties(p_out, solution.root)[7]
        return (h_out - h_in) / (molar_mass / 1000.0)

    def power_consumption(self):
        """Legacy method name for backward compatibility."""
        return self.calculate_power()

    def calc_pipe_slope_correction(self):
        """Compressors don't have slope correction."""
        return 0
    
    def update_gas_mixture(self):
        """Retained for interface compatibility; the mixture follows the inlet."""
        pass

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
        """Calculate gas mass flow rate through the compressor [kg/s]."""
        rho_std = self.standard_density
        if rho_std is None:
            rho_std = self.gas_mixture.standard_density
        return self.calc_flow_rate() * rho_std

    def calc_flow_velocity(self):
        """Calculate flow velocity - not applicable for compressors."""
        return 0.0
