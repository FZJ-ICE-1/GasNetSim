#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 9/4/24, 10:18 AM
#     Last change by yifei
#    *****************************************************************************
import numpy as np
import pandas as pd
from numpy.testing import assert_almost_equal
from scipy.constants import bar
from tqdm import tqdm

from GasNetSim.components.node import Node
from GasNetSim.components.pipeline import Pipeline
from GasNetSim.components.gas_mixture import calculate_gas_mixture
from GasNetSim.components.utils.pipeline_function.outlet_temperature import *


def test_pipeline_outlet_temperature_calculation():

    # test_nodes = {1: Node(node_index=1, pressure_pa=50 * bar, temperature=300, node_type='reference'),
    #               2: Node(node_index=2, pressure_pa=48 * bar, temperature=300, node_type='reference')}
    # test_pipeline = Pipeline(test_nodes[1], test_nodes[2], diameter=0.5, length=500*1e3)

    gas_mixture = calculate_gas_mixture(
        temperature=300,
        pressure=50 * bar,
        composition={"methane": 0.9, "hydrogen": 0.1},
    )
    heat_transfer_coefficient = 3.69 * 10
    mass_flow_rate = 55  # kg/s
    Cp = gas_mixture.heat_capacity_constant_pressure
    diameter = 0.5
    JT = gas_mixture.joule_thomson_coefficient
    Z = gas_mixture.compressibility
    R_specific = gas_mixture.R_specific
    friction_factor = 0.01
    average_pressure = 50 * bar
    beta = calculate_beta_coefficient(
        heat_transfer_coefficient, mass_flow_rate, Cp, diameter
    )
    gamma = calculate_gamma_coefficient(
        JT, Z, R_specific, friction_factor, mass_flow_rate, average_pressure, diameter
    )
    T_outlet = calculate_pipeline_outlet_temperature(beta, gamma, 288.15, 150000, 300)

    dx = 1000
    position = np.arange(0, 150000 + dx, dx)
    Xs_EF = np.zeros(len(position))  # Euler forward
    Xs_EB = np.zeros(len(position))  # Euler backward
    Xs_TR = np.zeros(len(position))  # Trapizoid rule

    Xs_EF[0] = Xs_EB[0] = Xs_TR[0] = 300

    a = -(gamma + beta)
    b = beta * 288.15
    for i in range(1, 151):
        Xs_EF[i] = Xs_EF[i - 1] + dx * (a * Xs_EF[i - 1] + b)
        Xs_EB[i] = 1 / (1 - dx * a) * (Xs_EB[i - 1] + dx * b)
        Xs_TR[i] = (1 + dx * a / 2) / (1 - dx * a / 2) * Xs_TR[i - 1] + (dx * b) / (
            1 - dx * a / 2
        )

    assert_almost_equal(T_outlet, Xs_EF[-1])
    assert_almost_equal(T_outlet, Xs_EB[-1])
    assert_almost_equal(T_outlet, Xs_TR[-1])


def test_joule_thomson_term_increases_temperature_decay_rate():
    beta = 2e-5
    gamma = 1e-5
    surrounding_temperature = 280.0
    inlet_temperature = 300.0
    length = 50_000.0

    outlet_temperature = calculate_pipeline_outlet_temperature(
        beta, gamma, surrounding_temperature, length, inlet_temperature
    )

    decay = np.exp(-(beta + gamma) * length)
    expected = (
        beta * surrounding_temperature / (beta + gamma) * (1 - decay)
        + inlet_temperature * decay
    )
    assert_almost_equal(outlet_temperature, expected)
    assert_almost_equal(
        calculate_steady_state_outlet_temperature(
            beta, gamma, surrounding_temperature
        ),
        beta * surrounding_temperature / (beta + gamma),
    )


if __name__ == "__main__":
    pipeline_temperature_profile = list()

    network_nodes = {
        1: Node(
            node_index=1, pressure_pa=50 * bar, temperature=300, node_type="reference"
        ),
        2: Node(node_index=2, flow=20),
    }

    for length in tqdm(range(100)):

        network_pipes = {
            1: Pipeline(
                network_nodes[1],
                network_nodes[2],
                diameter=0.5,
                length=(length + 1) * 1e3,
            )
        }
        gas_network = Network(network_nodes, network_pipes)
        try:
            gas_network.simulation()
        except RuntimeError:
            logging.error(
                f"Simulation does not converge for pipeline length {length + 1} km!"
            )
        t = network_pipes[1].calc_pipe_outlet_temp()
        pipeline_temperature_profile.append(t)

    plt.figure()
    plt.plot(pd.Series(pipeline_temperature_profile))
    plt.xlabel("Pipeline length [km]")
    plt.ylabel("Temperature [K]")
    plt.title("Temperature profile alongside the pipeline")
    plt.show()


# The Joule-Thomson coefficient, and with it gamma, is negative for gases that
# warm on expansion (hydrogen at ambient temperature), so beta + gamma can be
# zero or negative. Check the closed form against the ODE it solves,
# dT/dx = -beta (T - Ts) - gamma T.

import pytest
from scipy.integrate import solve_ivp


def _integrate_outlet_temperature(beta, gamma, Ts, L, T1):
    solution = solve_ivp(
        lambda x, T: -beta * (T - Ts) - gamma * T, (0.0, L), [T1], rtol=1e-11, atol=1e-11
    )
    return solution.y[0, -1]


def _outlet_temperature_pipe(inlet, outlet, **kwargs):
    return Pipeline(
        1, inlet, outlet, diameter=0.5, length=5000.0,
        friction_factor_method="constant", constant_friction_factor=0.01,
        **kwargs,
    )


def _outlet_temperature_endpoints(pressure_drop=bar, downstream_gas="methane"):
    upstream = Node(
        1, pressure_pa=50 * bar, temperature=315.0, gas_composition={"methane": 1.0}
    )
    downstream = Node(
        2, pressure_pa=50 * bar - pressure_drop, temperature=295.0,
        gas_composition={downstream_gas: 1.0},
    )
    return upstream, downstream


def _integrate_pipe_temperature(pipe, upstream, flow, heat_transfer_coefficient):
    gas = upstream.gas_mixture
    mass_flow = abs(flow / pipe.conversion_factor) * gas.standard_density
    beta = calculate_beta_coefficient(
        heat_transfer_coefficient, mass_flow, gas.heat_capacity_constant_pressure,
        pipe.diameter,
    )
    gamma = calculate_gamma_coefficient(
        gas.joule_thomson_coefficient, gas.compressibility, gas.R_specific, 0.01,
        mass_flow, pipe.calc_average_pressure(), pipe.diameter,
    )
    return _integrate_outlet_temperature(
        beta, gamma, pipe.ambient_temp, pipe.length, upstream.temperature
    )


@pytest.mark.parametrize(
    "downstream_gas, conversion_factor", [("methane", 1.0), ("hydrogen", 2.5)]
)
def test_pipe_outlet_temperature_uses_upstream_end(downstream_gas, conversion_factor):
    upstream, downstream = _outlet_temperature_endpoints(downstream_gas=downstream_gas)
    forward = _outlet_temperature_pipe(upstream, downstream, conversion_factor=conversion_factor)
    reverse = _outlet_temperature_pipe(downstream, upstream, conversion_factor=conversion_factor)
    flow = forward.calc_flow_rate()
    expected = _integrate_pipe_temperature(forward, upstream, flow, 3.69)

    assert expected == pytest.approx(308.623, abs=0.001)
    assert forward.calc_pipe_outlet_temp() == pytest.approx(expected, abs=1e-8)
    # A fresh reverse pipe initially holds the stored inlet's gas.
    assert reverse.calc_pipe_outlet_temp() == pytest.approx(expected, abs=1e-8)
    assert reverse.flow_rate == pytest.approx(-flow)


def test_idle_pipe_outlet_temperature_is_ambient():
    a, b = _outlet_temperature_endpoints(pressure_drop=0)
    pipe = _outlet_temperature_pipe(b, a, ambient_temp=281.15)

    assert pipe.calc_pipe_outlet_temp() == pipe.ambient_temp
    assert pipe.flow_rate == 0.0


def test_pipe_outlet_temperature_approaches_ambient_as_flow_vanishes():
    temperature_differences = []
    for pressure_drop in (bar, 0.01 * bar, 0.0001 * bar):
        upstream, downstream = _outlet_temperature_endpoints(pressure_drop)
        pipe = _outlet_temperature_pipe(downstream, upstream)
        temperature_differences.append(abs(pipe.calc_pipe_outlet_temp() - pipe.ambient_temp))

    first, second, third = temperature_differences
    assert first > second > third
    assert third < 1e-5


@pytest.mark.parametrize("heat_transfer_coefficient", [0.0, 50.0])
def test_pipe_outlet_temperature_uses_heat_transfer_coefficient(heat_transfer_coefficient):
    upstream, downstream = _outlet_temperature_endpoints()
    pipe = _outlet_temperature_pipe(
        upstream, downstream, heat_transfer_coefficient=heat_transfer_coefficient
    )
    flow = pipe.calc_flow_rate()
    expected = _integrate_pipe_temperature(pipe, upstream, flow, heat_transfer_coefficient)

    assert pipe.calc_pipe_outlet_temp() == pytest.approx(expected, abs=1e-8)


def _hydrogen_pipe_coefficients():
    """beta and gamma of a hydrogen pipe at 300 K and 50 bar (mu_JT < 0)."""
    hydrogen = calculate_gas_mixture(50 * bar, 300.0, {"hydrogen": 1.0})
    mass_flow, diameter = 50.0, 0.5
    beta = calculate_beta_coefficient(
        ul=2.0, qm=mass_flow, cp=hydrogen.heat_capacity_constant_pressure, D=diameter
    )
    gamma = calculate_gamma_coefficient(
        mu_jt=hydrogen.joule_thomson_coefficient,
        Z=hydrogen.compressibility,
        R_specific=hydrogen.R_specific,
        f=0.01,
        qm=mass_flow,
        p_avg=50 * bar,
        D=diameter,
    )
    return hydrogen, beta, gamma


def test_hydrogen_has_negative_gamma_and_warms_by_joule_thomson():
    hydrogen, beta, gamma = _hydrogen_pipe_coefficients()
    assert hydrogen.joule_thomson_coefficient < 0
    assert gamma < 0
    Ts, L, T1 = 280.0, 100_000.0, 300.0
    with_jt = calculate_pipeline_outlet_temperature(beta, gamma, Ts, L, T1)
    without_jt = calculate_pipeline_outlet_temperature(beta, 0.0, Ts, L, T1)
    assert with_jt > without_jt
    assert with_jt == pytest.approx(_integrate_outlet_temperature(beta, gamma, Ts, L, T1), rel=1e-9)


@pytest.mark.parametrize("decay_sign", [1, 0, -1])
def test_outlet_temperature_matches_ode_for_any_sign_of_beta_plus_gamma(decay_sign):
    _, beta, gamma = _hydrogen_pipe_coefficients()
    # Same negative gamma, beta chosen so that beta + gamma > 0, = 0 or < 0.
    beta = -gamma * (1 + 0.5 * decay_sign)
    assert np.sign(beta + gamma) == decay_sign
    Ts, L, T1 = 280.0, 100_000.0, 300.0
    expected = _integrate_outlet_temperature(beta, gamma, Ts, L, T1)
    assert calculate_pipeline_outlet_temperature(beta, gamma, Ts, L, T1) == pytest.approx(expected, rel=1e-9)


def test_outlet_temperature_is_continuous_at_zero_decay():
    beta, Ts, L, T1 = 2e-5, 280.0, 50_000.0, 300.0
    limit = T1 + beta * Ts * L  # beta + gamma = 0: dT/dx = beta Ts
    assert calculate_pipeline_outlet_temperature(beta, -beta, Ts, L, T1) == pytest.approx(limit, rel=1e-15)
    for offset in (1e-18, -1e-18, 1e-13, -1e-13):
        near = calculate_pipeline_outlet_temperature(beta, -beta + offset, Ts, L, T1)
        assert near == pytest.approx(limit, rel=1e-6)


def test_steady_state_requires_positive_decay():
    assert calculate_steady_state_outlet_temperature(2e-5, 1e-5, 280.0) == pytest.approx(2e-5 * 280.0 / 3e-5)
    for gamma in (-2e-5, -3e-5):
        with pytest.raises(ValueError):
            calculate_steady_state_outlet_temperature(2e-5, gamma, 280.0)
