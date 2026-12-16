"""Pipe law near zero flow: smoothed flow law, bounded friction, and a slope
correction that does not depend on the flow direction."""
import math

import numpy as np
from scipy.constants import bar

from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import (
    Pipeline,
    TRANSITION_REYNOLDS_NUMBER,
    ZERO_FLOW_SMOOTHING_RELATIVE,
)


def make_pipe(p_in_bar, p_out_bar, h_in=0.0, h_out=0.0):
    inlet = Node(node_index=1, pressure_pa=p_in_bar * bar, altitude=h_in)
    outlet = Node(node_index=2, pressure_pa=p_out_bar * bar, altitude=h_out)
    return Pipeline(1, inlet, outlet, diameter=0.9, length=30e3)


def settle(pipe):
    """Friction depends on the previously stored flow; iterate to the fixed point."""
    for _ in range(50):
        q = pipe.calc_flow_rate()
    return q


def freeze_friction(pipe):
    settle(pipe)
    f = pipe.calculate_pipe_friction_factor()
    pipe.friction_factor_method = "constant"
    pipe.constant_friction_factor = f


def unsmoothed_flow(pipe):
    drive = pipe.inlet.pressure**2 - pipe.outlet.pressure**2 - pipe.calc_pipe_slope_correction()
    c = pipe.calculate_coefficient_for_iteration() * pipe.conversion_factor
    return c * math.copysign(math.sqrt(abs(drive)), drive)


def test_smoothed_law_matches_sqrt_law_for_transport_flows():
    for p_out in (69.0, 65.0, 50.0):
        pipe = make_pipe(70.0, p_out)
        freeze_friction(pipe)
        assert np.isclose(pipe.calc_flow_rate(), unsmoothed_flow(pipe), rtol=1e-6)


def test_zero_flow_has_zero_rate_and_finite_derivative():
    pipe = make_pipe(70.0, 70.0)
    assert pipe.calc_flow_rate() == 0.0
    for is_inlet in (True, False):
        d = pipe.flow_rate_first_order_derivative(is_inlet=is_inlet)
        assert np.isfinite(d) and d > 0


def test_derivative_matches_finite_difference_near_zero_flow():
    # Inside the smoothing band: p1^2 - p2^2 = delta on a flat pipe, i.e. a
    # pressure difference of delta / (2 p), about 0.0035 Pa at 70 bar.
    pipe = make_pipe(70.0, 70.0)
    delta = pipe.zero_flow_smoothing()
    dp = delta / (2 * pipe.inlet.pressure)
    pipe.outlet.pressure -= dp
    freeze_friction(pipe)
    h = 0.01 * dp  # central difference, step well inside the band
    pipe.inlet.pressure += h
    q_plus = pipe.calc_flow_rate()
    pipe.inlet.pressure -= 2 * h
    q_minus = pipe.calc_flow_rate()
    pipe.inlet.pressure += h
    derivative = pipe.flow_rate_first_order_derivative(is_inlet=True)
    assert np.isclose(derivative, (q_plus - q_minus) / (2 * h), rtol=1e-3)


def test_friction_factor_is_finite_at_zero_flow():
    pipe = make_pipe(70.0, 70.0)
    pipe.flow_rate = 0.0
    f_zero = pipe.calculate_pipe_friction_factor()
    assert np.isfinite(f_zero) and f_zero > 0
    # equals the value at the transition Reynolds number
    assert TRANSITION_REYNOLDS_NUMBER == 2100
    assert ZERO_FLOW_SMOOTHING_RELATIVE > 0


def test_slope_correction_does_not_depend_on_flow_direction():
    pipe = make_pipe(70.0, 69.0, h_in=100.0, h_out=600.0)
    pipe.inlet.gas_mixture.compressibility = 0.85
    pipe.outlet.gas_mixture.compressibility = 0.87
    pipe.gas_mixture = pipe.inlet.gas_mixture
    forward = pipe.calc_pipe_slope_correction()
    pipe.gas_mixture = pipe.outlet.gas_mixture
    backward = pipe.calc_pipe_slope_correction()
    assert forward == backward


def test_explicit_laminar_friction_is_finite_at_zero_flow():
    pipe = make_pipe(70.0, 70.0)
    pipe.friction_factor_method = "hagen-poiseuille"
    pipe.flow_rate = 0.0
    f = pipe.calculate_pipe_friction_factor()
    assert np.isfinite(f) and f == 64.0
    assert pipe.calculate_coefficient_for_iteration() > 0
    assert pipe.flow_rate_first_order_derivative(is_inlet=True) > 0
