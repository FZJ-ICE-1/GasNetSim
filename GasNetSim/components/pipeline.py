#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 10/28/24, 12:46 AM
#     Last change by yifei
#    *****************************************************************************

from .node import Node
from .utils.pipeline_function.flow_rate import *

# from .utils.utils import *
from .utils.pipeline_function.friction_factor import *
from .utils.pipeline_function.outlet_temperature import *
from GasNetSim.components.gas_mixture.gas_mixture import *
from GasNetSim.components.gas_mixture import standard_conditions
from GasNetSim.components.gas_mixture.eos.gerg2008_numba import density_numba
from GasNetSim.components.gas_mixture.eos.gerg2008_constants import RGERG

# Standard (reference) temperature and pressure of the pipe law are those of
# the gas mixtures (standard_conditions), so that a pipe flow in sm3/s and a
# nodal flow converted with HHV_J_per_sm3 describe the same mass.

# Low-flow regularisation of the pipe law, see Pipeline.calc_flow_rate().
# Q = c * d / (d^2 + delta^2)^(1/4) with d = p1^2 - p2^2 - S equals the usual
# c * sign(d) * sqrt(|d|) to within a relative error of delta^2 / (4 d^2)
# for d != 0 and has a finite slope at zero flow. With x = |d| / delta,
# the absolute flow difference divided by c sqrt(delta) is
# sqrt(x) - x / (1 + x^2)^(1/4), which peaks at about 0.25438 for x = 0.27945.
#
# delta = ZERO_FLOW_SMOOTHING_RELATIVE * p_ref^2, with p_ref the network's
# largest reference pressure (Network.apply_zero_flow_smoothing). Since
# d ~ 2 p dp, this corresponds to a pressure drop of about
# ZERO_FLOW_SMOOTHING_RELATIVE * p_ref / 2: 0.0035 Pa at 70 bar, 5e-5 Pa at
# 1 bar. Scaling delta with p_ref^2 makes the regularisation independent of the
# pressure level. A fixed delta (formerly 1e9 Pa^2, ~70 Pa at 70 bar) is about
# 5 kPa at 1 bar and changed the flows of a 25 mbar distribution grid by more
# than its total demand. delta is fixed during a solve, so that the Jacobian
# is that of the law.
ZERO_FLOW_SMOOTHING_RELATIVE = 1.0e-9


def zero_flow_smoothing_pa2(reference_pressure):
    """Smoothing parameter delta [Pa^2] for a reference pressure [Pa]."""
    return ZERO_FLOW_SMOOTHING_RELATIVE * float(reference_pressure) ** 2
# Friction factors are evaluated at no less than this Reynolds number, see
# Pipeline.calculate_pipe_friction_factor().
TRANSITION_REYNOLDS_NUMBER = 2100
# An explicitly chosen laminar law (friction_factor_method="hagen-poiseuille")
# is evaluated at no less than this Reynolds number, so that f = 64/Re stays
# finite (f <= 64) at zero flow instead of collapsing the pipe's conductance.
MIN_LAMINAR_REYNOLDS_NUMBER = 1.0


class Pipeline:
    """
    Class for gas transmission pipelines
    """

    def __init__(
        self,
        pipeline_index: int,
        inlet: Node,
        outlet: Node,
        diameter,
        length,
        efficiency=0.85,
        roughness=0.000015,  # 0.015 mm
        ambient_temp=15 + zero_Celsius,
        ambient_pressure=1 * atm,
        heat_transfer_coefficient=3.69,
        valve=0,
        friction_factor_method="chen",
        conversion_factor=1.0,
        constant_friction_factor=None,
    ):
        """

        :param inlet: Gas pipe inlet node
        :param outlet: Gas pipe outlet node
        :param diameter: Pipe diameter [m]
        :param length: Pipe length [m]
        :param efficiency: Pipe transmission efficiency, default 0.85 (normal conditioned)
        :param ambient_temp: Pipe surrounding temperature [K]
        :param ambient_pressure: Pipe surrounding temperature [Pa]
        :param heat_transfer_coefficient: Overall heat transfer coefficient [W/(m² K)]
        """
        self.pipeline_index = pipeline_index
        self.inlet = inlet
        self.outlet = outlet
        self.inlet_index = inlet.index
        self.outlet_index = outlet.index
        self.diameter = diameter
        self.length = length
        self.efficiency = efficiency
        self.ambient_temp = ambient_temp
        self.ambient_pressure = ambient_pressure
        self.heat_transfer_coefficient = heat_transfer_coefficient
        self.flow_rate = None
        self.mass_flow_rate = None
        self.flow_velocity = self.calc_flow_velocity()
        self.roughness = roughness
        self.resistance = self.calculate_fictitious_resistance()
        self.valve = valve
        self.gas_mixture = self.inlet.gas_mixture
        self.friction_factor_method = friction_factor_method
        self.constant_friction_factor = constant_friction_factor
        self.conversion_factor = conversion_factor
        self.geometry = None

        # gas composition tracking
        self.composition_history = np.array([])
        self.batch_location_history = np.array([])
        self.outflow_composition = None
        # Flow direction (+1/-1) the batch state above is stored in;
        # outflow_composition is the gas ahead of the front-most batch in
        # that direction (see utils.batch_tracking / reorient_batches).
        self.batch_direction = None
        # Zero-flow smoothing parameter delta [Pa^2]; set by the network
        # (Network.apply_zero_flow_smoothing), else from this pipe's pressures
        # on first use (see zero_flow_smoothing).
        self.zero_flow_smoothing_pa2 = None

    def update_gas_mixture(self):
        if self.flow_rate is None or self.flow_rate >= 0:
            self.gas_mixture = self.inlet.gas_mixture
        else:
            self.gas_mixture = self.outlet.gas_mixture

    def calc_average_temperature(self):
        """
        Calculate average gas temperature inside pipe
        :return: Average gas temperature [K]
        """

        try:
            ambient_temp = self.ambient_temp
            t1 = self.inlet.temperature
            t2 = self.outlet.temperature
            if t1 == ambient_temp or t2 == ambient_temp:
                return self.inlet.temperature
            else:
                return ambient_temp + (t1 - t2) / math.log(
                    (t1 - ambient_temp) / (t2 - ambient_temp)
                )
        except (ZeroDivisionError, ValueError):
            return self.inlet.temperature

    def calc_average_pressure(self):
        """
        Calculate average gas pressure inside pipe
        :return: Average gas pressure
        """
        try:
            p1 = self.inlet.pressure
        except TypeError:
            return None
        try:
            p2 = self.outlet.pressure
        except TypeError:
            return None

        return 2.0 / 3.0 * ((p1 + p2) - (p1 * p2) / (p1 + p2))

    def calc_pipe_slope_correction(self):
        """
        Calculate the slope correction factor, which caused by the inclination of the pipe and adds up to the effect
        caused by the pressure difference
        :return: Slope correction factor
        """
        specific_gravity, z = self._slope_gas_properties()
        h1 = self.inlet.altitude
        h2 = self.outlet.altitude
        avg_pressure = self.calc_average_pressure()
        avg_temperature = self.calc_average_temperature()

        try:
            return (
                0.06835
                * specific_gravity
                * (h2 - h1)
                * avg_pressure**2
                / (z * avg_temperature)
            )
        except:
            print("Error calculating the slope correction!")

    def _slope_gas_properties(self):
        """Specific gravity and compressibility for the slope correction.

        The pipe's own gas mixture is that of its upstream node, so it switches
        when the flow reverses. On an inclined pipe that should carry no flow (a
        zero-demand dead end at a different height), the slope correction would
        then change with the sign of the flow it determines, and Newton-Raphson
        oscillates around a balance point that does not exist. The mean of the two
        end nodes' gases does not depend on the flow direction. Z of each is
        evaluated at the pipe's average state, as in the pipe law.
        """
        gas_in = self.inlet.gas_mixture
        gas_out = self.outlet.gas_mixture
        return (
            0.5 * (gas_in.specific_gravity + gas_out.specific_gravity),
            0.5 * (self.calc_average_compressibility(gas_in)
                   + self.calc_average_compressibility(gas_out)),
        )

    def calc_average_compressibility(self, gas_mixture=None):
        """Compressibility factor at the pipe's average pressure and temperature.

        The pipeline equation is derived with Z_avg = Z(p_avg, T_avg); a nodal
        Z is evaluated at the node's pressure instead. The composition is that
        of ``gas_mixture`` (default: the pipe's own, i.e. upstream, gas). Falls
        back to the mixture's own Z if the average state is not available or
        outside the EOS's range.
        """
        if gas_mixture is None:
            gas_mixture = self.gas_mixture
        p_avg = self.calc_average_pressure()
        if p_avg is None or not p_avg > 0:
            return gas_mixture.compressibility
        t_avg = self.calc_average_temperature()
        state = getattr(gas_mixture, "evaluated_state", None)
        composition = state[2] if state is not None else gas_mixture.eos_composition
        composition = np.asarray(composition, dtype=float)
        key = composition.tobytes()
        cache = getattr(self, "_z_avg_cache", None)
        if cache is None or cache[0] != (p_avg, t_avg):
            # One entry per average state, holding the (at most two) end-node
            # compositions, so an iterate needs at most two EOS evaluations.
            cache = self._z_avg_cache = ((p_avg, t_avg), {})
        z = cache[1].get(key)
        if z is None:
            p_kpa = p_avg / 1000.0
            molar_density = density_numba(p_kpa, t_avg, composition)
            z = p_kpa / (molar_density * RGERG * t_avg) if molar_density > 0 else math.nan
            if not math.isfinite(z) or z <= 0:
                z = gas_mixture.compressibility
            cache[1][key] = z
        return z

    def calc_slope_correction_pressure_derivative(self, is_inlet=True):
        """
        Derivative of slope correction with respect to inlet or outlet pressure.

        Including dS/dp in the Jacobian improves Newton-Raphson convergence for
        pipelines with significant elevation differences.

        :param is_inlet: True for dS/dp1, False for dS/dp2
        :return: dS/dp
        """
        h1 = self.inlet.altitude
        h2 = self.outlet.altitude
        if h1 == h2:
            return 0.0

        p1 = self.inlet.pressure
        p2 = self.outlet.pressure
        specific_gravity, z = self._slope_gas_properties()
        avg_temperature = self.calc_average_temperature()
        avg_pressure = self.calc_average_pressure()

        alpha = 0.06835 * specific_gravity * (h2 - h1) / (z * avg_temperature)
        p_sum = p1 + p2

        if is_inlet:
            dp_avg_dp = 2.0 / 3.0 * p1 * (p1 + 2.0 * p2) / p_sum**2
        else:
            dp_avg_dp = 2.0 / 3.0 * p2 * (p2 + 2.0 * p1) / p_sum**2

        return alpha * 2.0 * avg_pressure * dp_avg_dp

    def calc_flow_velocity(self):
        """
        Calculate flow velocity in m/s
        :return:
        """
        flow_rate = self.flow_rate
        pb = standard_conditions.STANDARD_PRESSURE
        tb = standard_conditions.STANDARD_TEMPERATURE
        if flow_rate is not None:
            cross_section = math.pi * (self.diameter / 2) ** 2
            # Actual volume flow at the pipe's average state: real gas there,
            # ideal gas at standard conditions (Z_st = 1, as in the pipe law).
            return (
                flow_rate
                * pb
                / tb
                * self.calc_average_temperature()
                * self.calc_average_compressibility()
                / self.calc_average_pressure()
                / cross_section
            )
        else:
            return None

    def calculate_reynolds_number(self):
        """
        Calculate the Reynolds number
        :return: Reynolds number
        """
        if self.flow_rate is not None:
            # Re = rho v D / mu = 4 m / (pi D mu): the mass flow is the same at
            # every state in the pipe, so this needs no density or velocity at
            # any particular pressure. Only the viscosity depends on the state.
            mass_flow = abs(self.flow_rate / self.conversion_factor) * self.gas_mixture.standard_density
            return 4.0 * mass_flow / (math.pi * self.diameter * self.gas_mixture.viscosity)
        else:
            # if the flow rate cannot be calculated yet, set the Reynolds number to be 1e7
            return 1e7

    def calculate_pipe_friction_factor(self):
        """
        Calculate pipe friction factor, inside fully turbulent flow field the friction factor can be simplified only
        related to pipe diameter. Some works choose a fix number as 0.01.
        :return: Pipe friction factor
        """
        # Friction factor models implemented in this tool, if not available, add new methods/models in the
        # friction_factor.py file
        implemented_methods = [
            "weymouth",
            "chen",
            "nikuradse",
            "colebrook-white",
            "hagen-poiseuille",
        ]

        # print(self.pipeline_index)
        method = self.friction_factor_method

        if method == "constant":
            return self.constant_friction_factor

        if method in implemented_methods:
            pass
        else:
            raise ValueError(
                f"Friction calculation method {method} is not defined! Choose on from "
                f"{implemented_methods} or implement you own in friction_factor.py"
            )

        if self.calculate_reynolds_number() is None:
            warnings.warn(
                "There is no Reynolds number available, using 0.01 for friction factor!"
            )
            return 0.01

        reynolds_number = self.calculate_reynolds_number()
        if method == "hagen-poiseuille" and reynolds_number < TRANSITION_REYNOLDS_NUMBER:
            return hagen_poiseuille(N_re=max(reynolds_number, MIN_LAMINAR_REYNOLDS_NUMBER))
        # Below the transition the laminar value 64/Re grows without bound as the
        # flow vanishes (it is infinite at zero flow). The pipe's conductance then
        # collapses and idle pipes, e.g. to zero-demand nodes, make the Newton
        # system singular. A transmission pipe that carries gas is turbulent, and an
        # idle one carries almost none either way, so the friction factor is held at
        # its value at the transition Reynolds number instead.
        reynolds_number = max(reynolds_number, TRANSITION_REYNOLDS_NUMBER)
        if method == "weymouth":
            return 0.0093902 / (self.diameter ** (1 / 3))
        elif method == "chen":
            return chen(
                epsilon=self.roughness,
                d=self.diameter,
                N_re=reynolds_number,
            )
        elif method == "nikuradse":
            return nikuradse(d=self.diameter, epsilon=self.roughness)
        elif method == "colebrook-white":
            return colebrook_white(
                epsilon=self.roughness,
                d=self.diameter,
                N_re=reynolds_number,
            )
        return hagen_poiseuille(N_re=reynolds_number)

    def calculate_fictitious_resistance(self):
        tb = standard_conditions.STANDARD_TEMPERATURE
        pb = standard_conditions.STANDARD_PRESSURE
        d = self.diameter
        length = self.length
        e = self.efficiency
        return pb * length**0.5 / (FLOW_EQUATION_CONSTANT * tb * d**2.5 * e)

    def calc_physical_char_gas_pipe(self):
        """
        Calculate physical characteristics of the gas pipe which is a combined term of all variables not impacted by
        the gas transmission state variables
        :return: Gas pipeline physical characteristics
        """

        tb = standard_conditions.STANDARD_TEMPERATURE  # Temperature base (0 degC by default)
        pb = standard_conditions.STANDARD_PRESSURE  # Pressure base (1 atm)
        d = self.diameter
        length = self.length
        # avg_temperature = self.calc_average_temperature()
        # z = self.gas_mixture.compressibility
        e = self.efficiency
        # f = self.calculate_pipe_friction_factor()
        # if f is None:
        #     f = 0.01
        # specific_gravity = self.gas_mixture.specific_gravity

        # if specific_gravity < 0:
        #     specific_gravity = 0.5
        #     logging.debug(self.gas_mixture.zs)
        #     logging.warning("Gas mixture specific gravity is smaller than 0, set it as default value 0.5.")

        return (FLOW_EQUATION_CONSTANT * tb / pb) * (d**2.5) * ((1 / length) ** 0.5) * e

    def calculate_coefficient_for_iteration(self):
        avg_temperature = self.calc_average_temperature()
        z = self.calc_average_compressibility()
        f = self.calculate_pipe_friction_factor()
        if f is None:
            f = 0.01
        specific_gravity = self.gas_mixture.specific_gravity

        if specific_gravity < 0:
            specific_gravity = 0.5
            logging.debug(self.gas_mixture.zs)
            logging.warning(
                "Gas mixture specific gravity is smaller than 0, set it as default value 0.5."
            )

        pipeline_physical_characteristic = self.calc_physical_char_gas_pipe()

        return (
            pipeline_physical_characteristic
            / (specific_gravity * avg_temperature * z * f) ** 0.5
        )

    def determine_flow_direction(self):
        """
        Determine the flow direction inside a pipeline
        :return: -1 or 1, respectively from inlet to outlet or contrariwise
        """
        p1 = self.inlet.pressure
        p2 = self.outlet.pressure
        slope_correction = self.calc_pipe_slope_correction()
        try:
            p1**2 - p2**2 - slope_correction
        except ValueError or TypeError:
            print(f"p1: {p1}, p2: {p2}")
        if p1**2 - p2**2 - slope_correction > 0:
            return 1
        elif p1**2 - p2**2 - slope_correction < 0:
            return -1
        else:
            print(f"Pipeline {self.inlet_index} has same pressure on both ends: {(p1, p2)}!")
            # raise ValueError('Got condition case 0.')
            return 0

    def zero_flow_smoothing(self):
        """Smoothing parameter delta [Pa^2] of the pipe law.

        Set by the network from its reference pressure. A pipe used on its own
        takes it from the larger of its end pressures at the first call and
        keeps it, so that the law does not change between evaluations.
        """
        if self.zero_flow_smoothing_pa2 is None:
            pressures = [abs(p) for p in (self.inlet.pressure, self.outlet.pressure) if p]
            if not pressures:
                raise ValueError("Zero-flow smoothing needs a pressure at either pipe end.")
            self.zero_flow_smoothing_pa2 = zero_flow_smoothing_pa2(max(pressures))
        return self.zero_flow_smoothing_pa2

    def calc_flow_rate(self):
        """
        Calculate the volumetric flow rate through the pipe
        :return: Volumetric flow rate [sm3/s]
        """
        p1 = self.inlet.pressure
        p2 = self.outlet.pressure

        slope_correction = self.calc_pipe_slope_correction()
        tmp = self.calculate_coefficient_for_iteration() * self.conversion_factor

        # sign(d) * sqrt(|d|), smoothed at zero flow (zero_flow_smoothing) so
        # that residual and Jacobian stay finite and consistent for idle pipes.
        drive = p1**2 - p2**2 - slope_correction
        delta = self.zero_flow_smoothing()
        self.flow_rate = tmp * drive * (drive**2 + delta**2) ** -0.25

        return self.flow_rate

    def calculate_stable_flow_rate(self):
        return calculate_stable_flow_rate(self)

    def flow_rate_first_order_derivative(self, is_inlet=True):
        p1 = self.inlet.pressure
        p2 = self.outlet.pressure
        slope_corr = self.calc_pipe_slope_correction()
        pipeline_coefficient = (
            self.calculate_coefficient_for_iteration() * self.conversion_factor
        )
        # Derivative of the smoothed law in calc_flow_rate(): 2 dQ/dd / c, which
        # equals |d|^(-1/2) away from zero flow and stays finite at d = 0.
        drive = p1**2 - p2**2 - slope_corr
        delta2 = self.zero_flow_smoothing() ** 2
        tmp = 2.0 * (drive**2 / 2.0 + delta2) / (drive**2 + delta2) ** 1.25
        dsc_dp = self.calc_slope_correction_pressure_derivative(is_inlet)

        if is_inlet:
            return pipeline_coefficient * (p1 - dsc_dp / 2) * tmp
        else:
            return pipeline_coefficient * (p2 + dsc_dp / 2) * tmp

    def calc_gas_mass_flow(self):
        """
        Calculate gas mass flow rate through the pipe
        :return: Mass flow rate [kg/s]
        """
        q = self.calc_flow_rate()
        gas_standard_rho = self.gas_mixture.standard_density
        return q * gas_standard_rho

    def calc_pipe_outlet_temp(self):
        """Return the discharge temperature [K] in the actual flow direction.

        At zero flow, return the surrounding temperature.
        """
        drive = calculate_energy_difference(
            self.inlet.pressure, self.outlet.pressure, self.calc_pipe_slope_correction()
        )
        if drive == 0:
            self.flow_rate = 0.0
            return self.ambient_temp

        # Select the gas before evaluating flow so the calculation also works
        # on a standalone pipe whose stored gas has yet to follow the flow.
        upstream = self.inlet if drive > 0 else self.outlet
        gas = upstream.gas_mixture
        self.gas_mixture = gas
        flow = self.calc_flow_rate()
        if flow == 0:
            return self.ambient_temp

        qm = abs(flow / self.conversion_factor) * gas.standard_density
        friction = self.calculate_pipe_friction_factor()
        cp = gas.heat_capacity_constant_pressure
        if friction is None or cp is None:
            return self.ambient_temp

        beta = calculate_beta_coefficient(
            ul=self.heat_transfer_coefficient, qm=qm, cp=cp, D=self.diameter
        )
        gamma = calculate_gamma_coefficient(
            mu_jt=gas.joule_thomson_coefficient,
            Z=gas.compressibility,
            R_specific=gas.R_specific,
            f=friction,
            qm=qm,
            p_avg=self.calc_average_pressure(),
            D=self.diameter,
        )
        return calculate_pipeline_outlet_temperature(
            beta=beta, gamma=gamma, Ts=self.ambient_temp, L=self.length,
            T1=upstream.temperature,
        )

    def get_mole_fraction(self):
        """
        Get mole fraction of the gas composition inside pipeline
        :return: Gas mole fraction
        """
        # mole_fraction = dict()
        # for i in range(len(self.gas_mixture.IDs)):
        #     gas = self.gas_mixture.IDs[i]
        #     try:
        #         mole_fraction[gas] = self.gas_mixture.zs[i]
        #     except TypeError:
        #         print(mole_fraction)
        # return mole_fraction
        return self.gas_mixture.composition


class _LumpedResistance:
    """Shared part of Resistance and LinearResistance: a connection without
    volume whose flow [sm3/s] follows from its end pressures through
    ``resistance``. The gas properties in the law are those of the upstream
    node's gas (update_gas_mixture)."""

    def __init__(self, inlet: Node, outlet: Node, resistance=1e6):
        if isinstance(resistance, bool) or not (
            isinstance(resistance, (int, float, np.integer, np.floating))
            and math.isfinite(resistance) and resistance > 0
        ):
            raise ValueError(f"Resistance must be a positive number, got {resistance!r}.")
        self.inlet = inlet
        self.outlet = outlet
        self.inlet_index = inlet.index
        self.outlet_index = outlet.index
        self.resistance = resistance
        self.flow_rate = None
        self.flow_velocity = None
        self.gas_mixture = self.inlet.gas_mixture

    def update_gas_mixture(self):
        if self.flow_rate is None or self.flow_rate >= 0:
            self.gas_mixture = self.inlet.gas_mixture
        else:
            self.gas_mixture = self.outlet.gas_mixture

    def calc_pipe_slope_correction(self):
        return 0

    def calculate_coefficient_for_iteration(self):
        avg_temperature = 288.15  # TODO temperature calculation for resistance
        z = self.gas_mixture.compressibility
        f = 0.01
        specific_gravity = self.gas_mixture.specific_gravity

        if specific_gravity < 0:
            specific_gravity = 0.5
            logging.debug(self.gas_mixture.zs)
            logging.warning(
                "Gas mixture specific gravity is smaller than 0, set it as default value 0.5."
            )

        return 1 / (specific_gravity * avg_temperature * z * f) ** 0.5 / self.resistance

    def determine_flow_direction(self):
        """1 from inlet to outlet, -1 the other way, 0 for equal pressures."""
        return int(np.sign(float(self.inlet.pressure) - float(self.outlet.pressure)))

    def _coefficient_at_drive(self, drive):
        """Use the current upstream gas even before a network has iterated.

        At equal pressures use the inlet gas, i.e. the forward one-sided
        derivative if the two gases have different coefficients.
        """
        self.gas_mixture = (self.inlet if drive >= 0 else self.outlet).gas_mixture
        return self.calculate_coefficient_for_iteration()

    def calculate_stable_flow_rate(self):
        """Flow rate [sm3/s] at the current pressures, stored in ``flow_rate``.
        The law has no flow-dependent coefficient, so no iteration is needed."""
        return self.calc_flow_rate()

    def calc_flow_velocity(self):
        """A lumped resistance has no cross-section, hence no velocity."""
        return None

    def calc_gas_mass_flow(self):
        """
        Calculate gas mass flow rate through the pipe
        :return: Mass flow rate [kg/s]
        """
        q = self.calc_flow_rate()
        return q * self.gas_mixture.standard_density

    def calc_pipe_outlet_temp(self):
        """

        :return:
        """
        # TODO: non-static method
        return 288.15


class Resistance(_LumpedResistance):
    """Q = c sign(d) sqrt(|d|), d = p1^2 - p2^2, c = 1 / sqrt(SG T Z f) / resistance,
    smoothed at zero flow like the pipe law (see ZERO_FLOW_SMOOTHING_RELATIVE)."""

    def __init__(self, inlet: Node, outlet: Node, resistance=1e6):
        super().__init__(inlet, outlet, resistance)
        # Zero-flow smoothing parameter delta [Pa^2]; set by the network
        # (Network.apply_zero_flow_smoothing), else from the end pressures.
        self.zero_flow_smoothing_pa2 = None

    def zero_flow_smoothing(self):
        """Smoothing parameter delta [Pa^2], as Pipeline.zero_flow_smoothing."""
        if self.zero_flow_smoothing_pa2 is None:
            pressures = [abs(p) for p in (self.inlet.pressure, self.outlet.pressure) if p]
            if not pressures:
                raise ValueError("Zero-flow smoothing needs a pressure at either end.")
            self.zero_flow_smoothing_pa2 = zero_flow_smoothing_pa2(max(pressures))
        return self.zero_flow_smoothing_pa2

    def calc_flow_rate(self):
        """
        Calculate the volumetric flow rate through the resistance
        :return: Volumetric flow rate [sm3/s]
        """
        # Square in floating point: d**2 easily overflows NumPy integers.
        drive = float(self.inlet.pressure)**2 - float(self.outlet.pressure)**2
        delta = self.zero_flow_smoothing()
        self.flow_rate = self._coefficient_at_drive(drive) * drive * (drive**2 + delta**2) ** -0.25
        return self.flow_rate

    def flow_rate_first_order_derivative(self, is_inlet=True):
        """dQ/dp_inlet (is_inlet) or -dQ/dp_outlet, both positive."""
        p1 = float(self.inlet.pressure)
        p2 = float(self.outlet.pressure)
        drive = p1**2 - p2**2
        coefficient = self._coefficient_at_drive(drive)
        delta2 = self.zero_flow_smoothing() ** 2
        tmp = 2.0 * (drive**2 / 2.0 + delta2) / (drive**2 + delta2) ** 1.25
        return coefficient * (p1 if is_inlet else p2) * tmp


class LinearResistance(_LumpedResistance):
    """Q = c (p1 - p2), c = 1 / sqrt(SG T Z f) / resistance."""

    def calc_flow_rate(self):
        """
        Calculate the volumetric flow rate through the resistance
        :return: Volumetric flow rate [sm3/s]
        """
        drive = float(self.inlet.pressure) - float(self.outlet.pressure)
        self.flow_rate = self._coefficient_at_drive(drive) * drive
        return self.flow_rate

    def flow_rate_first_order_derivative(self, is_inlet=True):
        """dQ/dp_inlet (is_inlet) or -dQ/dp_outlet, both equal to c."""
        if self.inlet.pressure is None or self.outlet.pressure is None:
            return self.calculate_coefficient_for_iteration()
        return self._coefficient_at_drive(float(self.inlet.pressure) - float(self.outlet.pressure))


class ShortPipe:
    def __init__(self, inlet: Node, outlet: Node):
        self.inlet = inlet
        self.outlet = outlet
        self.inlet_index = inlet.index
        self.outlet_index = outlet.index
        self.flow_rate = (
            -self.inlet.volumetric_flow
        )  # Short pipes are used to connect to supply nodes
        self.gas_mixture = self.inlet.gas_mixture
        self.outflow_composition = self.inlet.gas_mixture.eos_composition

    def update_gas_mixture(self):
        if self.flow_rate is None or self.flow_rate >= 0:
            self.gas_mixture = self.inlet.gas_mixture
        else:
            self.gas_mixture = self.outlet.gas_mixture

    def calc_pipe_slope_correction(self):
        return 0

    def calculate_coefficient_for_iteration(self):
        return 0

    def determine_flow_direction(self):
        """
        Determine the flow direction inside a pipeline
        :return: -1 or 1, respectively from inlet to outlet or contrariwise
        """
        p1 = self.inlet.pressure
        p2 = self.outlet.pressure
        slope_correction = 0  # TODO slope correction equals 0?

        try:
            p1**2 - p2**2 - slope_correction
        except ValueError or TypeError:
            print(f"p1: {p1}, p2: {p2}")
        if p1**2 - p2**2 - slope_correction > 0:
            return 1
        elif p1**2 - p2**2 - slope_correction < 0:
            return -1
        else:
            raise ValueError("Got condition case 0.")

    def calc_flow_rate(self):
        """
        Calculate the volumetric flow rate through the pipe
        :return: Volumetric flow rate [sm3/s]
        """

        return -self.inlet.volumetric_flow

    def calc_flow_velocity(self):
        return 0

    def calculate_stable_flow_rate(self):
        return self.calc_flow_rate()

    def calc_gas_mass_flow(self):
        """
        Calculate gas mass flow rate through the pipe
        :return: Mass flow rate [kg/s]
        """
        q = self.calc_flow_rate()
        return q * self.gas_mixture.standard_density

    def calc_pipe_outlet_temp(self):
        """

        :return:
        """
        # TODO: non-static method
        return 288.15
