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

from .node import *
from ..utils.exception import GasPropertyError


class ReverseFlowError(Exception):
    """Exception raised when reverse flow is detected in the compressor."""
    pass


class Compressor:
    """
    Class to formulate compressor stations.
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

        if self.thermodynamic_process == "isothermal":
            # Isothermal compression uses the logarithmic pressure-ratio form.
            if self.Z is None or self.R_specific is None:
                raise GasPropertyError(
                    f"Compressor {self.compressor_index}: gas mixture supplied no "
                    f"compressibility or specific gas constant "
                    f"(Z={self.Z!r}, R_specific={self.R_specific!r})."
                )
            specific_work = self.Z * self.R_specific * self.T1 * math.log(r)
        else:
            # Single-stage isentropic approximation used for the published
            # West Africa hydrogen network results: c_p and n = c_p/c_v are
            # evaluated with GERG-2008 at the inlet state.
            specific_work = self.cp * self.T1 * (r ** ((self.n - 1) / self.n) - 1)

        self.power_consumption_value = (
            mass_flow_rate * specific_work / self.efficiency / 1e6  # -> MW
        )

        return self.power_consumption_value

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
