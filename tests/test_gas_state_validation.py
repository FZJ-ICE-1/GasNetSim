"""calculate_gas_mixture rejects states outside the EOS domain.

Previously a negative pressure returned Z = 1 and density 0, NaN pressures
or temperatures returned NaN properties, and zero pressure divided by zero.
"""
import math

import pytest

from GasNetSim.components.gas_mixture import calculate_gas_mixture
from GasNetSim.components.gas_mixture.typical_mixture_composition import NATURAL_GAS_gri30
from GasNetSim.utils.exception import GasStateError


@pytest.mark.parametrize("pressure, temperature", [
    (-1e5, 288.15), (0.0, 288.15), (math.nan, 288.15), (math.inf, 288.15),
    (5e6, 0.0), (5e6, -10.0), (5e6, math.nan),
])
def test_invalid_state_raises_gas_state_error(pressure, temperature):
    with pytest.raises(GasStateError):
        calculate_gas_mixture(pressure, temperature, NATURAL_GAS_gri30)


def test_gas_state_error_is_a_value_error():
    # run_time_series treats ValueError as a failed (not converged) step.
    assert issubclass(GasStateError, ValueError)


def test_missing_state_is_a_type_error():
    with pytest.raises(TypeError):
        calculate_gas_mixture(None, 288.15, NATURAL_GAS_gri30)


def test_valid_state_is_accepted():
    mixture = calculate_gas_mixture(5e6, 288.15, NATURAL_GAS_gri30)
    assert 0 < mixture.compressibility < 1 and mixture.density > 0
