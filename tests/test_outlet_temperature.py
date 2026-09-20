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
