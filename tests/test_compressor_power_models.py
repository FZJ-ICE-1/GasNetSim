"""Compressor power models: ideal gas, closed-form real gas and GERG-2008."""

import math

import pandas as pd
import pytest

from GasNetSim.components.compressor import POWER_MODELS, Compressor
from GasNetSim.components.node import Node
from GasNetSim.components.utils.create_network import read_compressors

T_IN = 288.15


def make_compressor(composition, p_in, ratio, process="isentropic", model="real_gas_exact"):
    inlet = Node(1, pressure_pa=p_in, temperature=T_IN, gas_composition=composition)
    outlet = Node(2, pressure_pa=p_in * ratio, temperature=T_IN, gas_composition=composition)
    return Compressor(
        1, inlet, outlet, compression_ratio=ratio, efficiency=0.8,
        thermodynamic_process=process, power_model=model,
    )


def test_default_and_invalid_model():
    assert make_compressor({"methane": 1.0}, 50e5, 1.4).power_model == "real_gas_exact"
    with pytest.raises(ValueError, match="power model"):
        make_compressor({"methane": 1.0}, 50e5, 1.4, model="gerg")


def test_ideal_gas_model_is_the_published_heat_capacity_ratio_formula():
    # This formula reproduces tag luGreenHydrogenPipeline2026.
    comp = make_compressor({"hydrogen": 1.0}, 80e5, 1.25, model="ideal_gas")
    k = comp.cp / comp.cv
    expected = comp.cp * T_IN * (1.25 ** ((k - 1) / k) - 1)
    assert comp.calculate_specific_work() == pytest.approx(expected, rel=1e-14)


def test_ideal_gas_isothermal_work():
    comp = make_compressor({"methane": 1.0}, 50e5, 1.4, process="isothermal", model="ideal_gas")
    expected = comp.R_specific * T_IN * math.log(1.4)
    assert comp.calculate_specific_work() == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("composition", [{"hydrogen": 1.0}, {"methane": 1.0}])
@pytest.mark.parametrize("p_in, ratio", [(80e5, 1.25), (50e5, 2.0)])
def test_closed_form_real_gas_matches_gerg_to_100_bar(composition, p_in, ratio):
    approx = make_compressor(composition, p_in, ratio, model="real_gas_approx").calculate_specific_work()
    exact = make_compressor(composition, p_in, ratio).calculate_specific_work()
    assert approx == pytest.approx(exact, rel=5e-3)


def test_ideal_gas_formula_overestimates_dense_methane():
    # Real-gas c_p and c_p/c_v at 50 bar do not satisfy c_p - c_v = R_s.
    ideal = make_compressor({"methane": 1.0}, 50e5, 2.0, model="ideal_gas").calculate_specific_work()
    exact = make_compressor({"methane": 1.0}, 50e5, 2.0).calculate_specific_work()
    assert ideal > 1.5 * exact


def test_exact_isothermal_work_has_ideal_gas_limit():
    comp = make_compressor({"methane": 1.0}, 1e3, 2.0, process="isothermal")
    expected = comp.R_specific * T_IN * math.log(2.0)
    assert comp.calculate_specific_work() == pytest.approx(expected, rel=1e-4)


def test_isothermal_work_is_below_isentropic_work():
    for model in POWER_MODELS:
        isothermal = make_compressor({"methane": 1.0}, 50e5, 1.4, "isothermal", model).calculate_specific_work()
        isentropic = make_compressor({"methane": 1.0}, 50e5, 1.4, "isentropic", model).calculate_specific_work()
        assert isothermal < isentropic


def test_power_uses_model_efficiency_and_mass_flow():
    comp = make_compressor({"methane": 1.0}, 50e5, 1.4)
    comp.flow_rate = 100.0
    comp.standard_density = 0.7
    expected = 100.0 * 0.7 * comp.calculate_specific_work() / 0.8 / 1e6
    assert comp.calculate_power() == pytest.approx(expected, rel=1e-12)
    assert comp.power_consumption() == comp.power_consumption_value


def test_csv_power_model_column(tmp_path):
    nodes = {i: Node(i, pressure_pa=50e5, temperature=T_IN, gas_composition={"methane": 1.0}) for i in (1, 2, 3)}
    columns = ["compressor_index", "inlet", "outlet", "compression_ratio", "efficiency", "thermodynamic_process", "drive"]
    rows = [[1, 1, 2, 1.2, 0.85, "isentropic", "electric"], [2, 2, 3, 1.2, 0.85, "isentropic", "electric"]]
    path = tmp_path / "compressors.csv"
    pd.DataFrame(rows, columns=columns).to_csv(path, sep=";", index=False)
    assert {c.power_model for c in read_compressors(path, nodes).values()} == {"real_gas_exact"}
    pd.DataFrame([r + [m] for r, m in zip(rows, ["ideal_gas", ""])], columns=columns + ["power_model"]).to_csv(path, sep=";", index=False)
    models = {i: c.power_model for i, c in read_compressors(path, nodes).items()}
    assert models == {1: "ideal_gas", 2: "real_gas_exact"}
