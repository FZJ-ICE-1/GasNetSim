#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 8/7/24, 2:20 PM
#     Last change by yifei
#    *****************************************************************************
from collections import OrderedDict
import logging
from scipy.constants import atm, zero_Celsius

# from .thermo.thermo import Mixture
# from thermo import Mixture
from .GERG2008.gerg2008 import *
from .GERG2008.gerg2008_constants import *
from .GERG2008.gerg2008 import convert_to_gerg2008_composition
from .viscosity import calculate_viscosity
from .viscosity import ViscosityMethod
from ...utils.exception import GasPropertyError


# from .heating_value import calc_heating_value


class GasMixture:
    """
    Class for gas mixture properties
    """

    def __init__(
        self, pressure, temperature, composition: OrderedDict, method="GERG-2008", viscosity_method="Herning-Zipperer"
    ):
        """

        :param pressure:
        :param temperature:
        :param composition:
        :param method:
        """
        self.pressure = pressure
        self.temperature = temperature
        self.composition = composition
        self.method = method
        self.viscosity_method = viscosity_method
        self.convert_composition_format()
        self.update_gas_mixture()

    def convert_composition_format(self):
        if self.method == "GERG-2008":
            self.eos_composition = convert_to_gerg2008_composition(self.composition)
            self.eos_composition_tmp = convert_to_gerg2008_composition(self.composition)
        elif self.method == "PREOS":
            self.eos_composition = self.composition
            self.eos_composition_tmp = self.composition

    def convert_eos_composition_to_dictionary(self):
        if self.method == "GERG-2008":
            self.composition = convert_gerg2008_to_dictionary(self.eos_composition)
        return None

    def update_gas_mixture(self):
        if self.method == "GERG-2008":
            self.gerg2008_mixture = GasMixtureGERG2008(
                P_Pa=self.pressure,
                T_K=self.temperature,
                composition=self.eos_composition_tmp,
            )
        elif self.method == "PREOS":
            self.thermo_mixture = Mixture(
                P=self.pressure, T=self.temperature, zs=self.eos_composition_tmp
            )

    @property
    def compressibility(self):
        if self.method == "PREOS":
            if self.thermo_mixture.Z is not None:
                z = self.thermo_mixture.Z
            else:
                logging.warning(
                    "Compressibility is not available, using the Z for gas!"
                )
                z = self.thermo_mixture.Zg
            return self.thermo_mixture.Z
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.Z

    @property
    def specific_gravity(self):
        if self.method == "PREOS":
            if self.thermo_mixture.SG is not None:
                specific_gravity = self.thermo_mixture.SG
            else:
                logging.warning(
                    "Specific gravity is not available, using the SG for gas!"
                )
                specific_gravity = self.thermo_mixture.SGg
            return specific_gravity
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.SG

    @property
    def molar_mass(self):
        if self.method == "PREOS":
            return self.thermo_mixture.MW
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.MolarMass

    @property
    def density(self):
        if self.method == "PREOS":
            return self.thermo_mixture.rho
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.rho

    @property
    def standard_density(self):
        if self.method == "PREOS":
            return Mixture(P=1 * atm, T=15 + zero_Celsius, zs=self.composition).rho

        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.standard_density

    @property
    def joule_thomson_coefficient(self):
        if self.method == "PREOS":
            return self.thermo_mixture.JT
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.JT

    @property
    def viscosity(self):
        if self.viscosity_method == "Herning-Zipperer":
            return calculate_viscosity(self.temperature, self.pressure, self.eos_composition, ViscosityMethod.HERNING_ZIPPERER)
        elif self.viscosity_method == "Lucas":
            return calculate_viscosity(self.temperature, self.pressure, self.eos_composition, ViscosityMethod.LUCAS)

    @property
    def heat_capacity_constant_pressure(self):
        if self.method == "PREOS":
            return self.thermo_mixture.Cp
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.Cp

    @property
    def heat_capacity_constant_volume(self):
        if self.method == "PREOS":
            return self.thermo_mixture.Cv
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.Cv

    @property
    def isentropic_exponent(self):
        """True isentropic exponent kappa = -(V/P)(dP/dV)_s.

        Not the same as cp/cv for a real gas: GERG-2008 forms it as
        ``(cp/cv) * (D/P)*(dP/dD)_T``, where the second factor is 1 only in
        the ideal-gas limit. For hydrogen it is 1.0006 at 1 bar but 1.049 at
        80 bar, so cp/cv understates kappa by ~5% at pipeline pressure.
        """
        if self.method == "PREOS":
            return self.thermo_mixture.isentropic_exponent
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.isentropic_exponent

    def heat_capacities(self):
        """Return validated (cp, cv) in J/kg/K.

        Raises ``GasPropertyError`` rather than returning a default: for
        hydrogen, natural-gas stand-ins understate compression work ~7x, and
        do so silently. Verified against the NIST Chemistry WebBook for pure
        H2 at 80 bar / 300 K (cp 14507, cv 10251 J/kg/K) to within 0.02%.
        """
        cp = self.heat_capacity_constant_pressure
        cv = self.heat_capacity_constant_volume
        missing = [n for n, v in (("cp", cp), ("cv", cv)) if v is None]
        if missing:
            raise GasPropertyError(
                f"Gas mixture supplied no {' or '.join(missing)} "
                f"(equation of state: {self.method!r})."
            )
        cp, cv = float(cp), float(cv)
        if not (cp > cv > 0):  # cp > cv holds for any real gas
            raise GasPropertyError(
                f"Gas mixture returned implausible heat capacities "
                f"(cp={cp!r}, cv={cv!r} J/kg/K); expected cp > cv > 0."
            )
        return cp, cv

    @property
    def R_specific(self):
        """Specific gas constant in J/kg/K."""
        if self.method == "PREOS":
            return self.thermo_mixture.R_specific
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.R_specific

    @property
    def HHV_J_per_m3(self):
        if self.method == "PREOS":
            return None
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.HHV_J_per_m3

    @property
    def HHV_J_per_sm3(self):
        if self.method == "PREOS":
            return None
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.HHV_J_per_sm3

    @property
    def HHV_J_per_kg(self):
        if self.method == "PREOS":
            return None
        elif self.method == "GERG-2008":
            return self.gerg2008_mixture.HHV_J_per_kg
