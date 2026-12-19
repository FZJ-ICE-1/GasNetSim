"""Compression work, shaft power and drive energy of compressors.

Reference values of the real-gas work come from CoolProp, an implementation
independent of GasNetSim's GERG-2008 code. CoolProp is used only to produce
the numbers below; it is not a dependency.
"""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from GasNetSim.components.gas_mixture import compression
from GasNetSim.components.compressor import POWER_MODELS, Compressor, ReverseFlowError
from GasNetSim.components.gas_mixture import calculate_gas_mixture
from GasNetSim.components.gas_mixture.eos.gerg2008_constants import RGERG
from GasNetSim.components.gas_mixture.typical_mixture_composition import NATURAL_GAS_gri30
from GasNetSim.components.node import Node
from GasNetSim.components.utils.create_network import read_compressors
from GasNetSim.utils.exception import GasStateError

from test_compressor_hydraulics import series

GASES = {
    "CH4": {"methane": 1.0},
    "H2": {"hydrogen": 1.0},
    "NATURAL_GAS_gri30": NATURAL_GAS_gri30,
    "CH4_80_H2_20": {"methane": 0.8, "hydrogen": 0.2},
}

# CoolProp 8.1.0, HEOS backend (mixtures with its default GERG-2008 mixing
# rules): gas, p1 [Pa], p2 [Pa], T1 [K], T2s [K], reversible isentropic and
# isothermal work [J/kg].
COOLPROP_REFERENCES = [
    ("CH4", 5.0e6, 6.0e6, 300.0, 313.97659583756956, 26696.013573196717, 25864.909497306333),
    ("CH4", 4.0e6, 8.0e6, 288.15, 342.0092942188311, 104700.25656331715, 92382.44418714475),
    ("H2", 5.0e6, 10.0e6, 300.0, 365.97734229092924, 986977.8069784883, 894454.7294683345),
    ("NATURAL_GAS_gri30", 5.0e6, 7.0e6, 288.15, 313.4003406821649, 44798.427333055064, 41982.555539176916),
    ("CH4", 1.0e4, 2.0e4, 300.0, 350.8555483483472, 116739.01781316381, 107745.01281764498),
    ("CH4_80_H2_20", 5.0e6, 10.0e6, 300.0, 356.6049566367066, 137783.03171933873, 123109.83998607867),
    ("CH4", 8.0e6, 16.0e6, 280.0, 333.73049411876264, 94726.3392090922, 79721.16309232666),
]


def composition(gas):
    return Node(1, pressure_pa=5e6, temperature=300.0, gas_composition=GASES[gas]).gas_mixture.eos_composition


def station(gas="CH4", p1=5e6, p2=6e6, temperature=300.0, flow=10.0, **kwargs):
    inlet = Node(1, pressure_pa=p1, temperature=temperature, gas_composition=GASES[gas])
    outlet = Node(2, pressure_pa=p2, temperature=temperature, gas_composition=GASES[gas])
    compressor = Compressor(1, inlet, outlet, compression_ratio=p2 / p1, **kwargs)
    compressor.flow_rate = flow
    return compressor


# --- Real-gas work against CoolProp -------------------------------------------------

@pytest.mark.parametrize("gas, p1, p2, t1, t2s, isentropic, isothermal", COOLPROP_REFERENCES)
def test_exact_work_matches_coolprop(gas, p1, p2, t1, t2s, isentropic, isothermal):
    x = composition(gas)
    assert compression.isentropic_work(p1, t1, p2, x) == pytest.approx(isentropic, rel=5e-4)
    assert compression.isothermal_work(p1, t1, p2, x) == pytest.approx(isothermal, rel=5e-4)
    # The two equations of state put T2s up to 0.06 K apart (blend); what
    # GasNetSim must satisfy is its own entropy balance.
    temperature = compression.isentropic_outlet_temperature(p1, t1, p2, x)
    assert temperature == pytest.approx(t2s, abs=0.1)
    inlet, outlet = compression.gas_state(p1, t1, x), compression.gas_state(p2, temperature, x)
    assert abs(outlet.entropy - inlet.entropy) * temperature / outlet.cp_molar < 1e-6


@pytest.mark.parametrize("gas, p1, p2, t1, t2s, isentropic, isothermal", COOLPROP_REFERENCES)
def test_compressor_reports_the_reference_work(gas, p1, p2, t1, t2s, isentropic, isothermal):
    for process, expected in (("isentropic", isentropic), ("isothermal", isothermal)):
        compressor = station(gas, p1, p2, t1, thermodynamic_process=process)
        assert compressor.calculate_specific_work() == pytest.approx(expected, rel=5e-4)


def test_isothermal_gibbs_difference_equals_the_integral_of_dp_over_rho():
    x, p1, p2, t1 = composition("NATURAL_GAS_gri30"), 5e6, 7e6, 288.15
    integral, _ = quad(lambda p: 1.0 / compression.gas_state(p, t1, x).density, p1, p2)
    assert compression.isothermal_work(p1, t1, p2, x) == pytest.approx(integral, rel=1e-8)


def test_calorically_perfect_gas_has_the_closed_form_work(monkeypatch):
    # Independent check of the entropy solve and the per-mole to per-kg units.
    cp, gas_constant, molar_mass = 2200.0, 500.0, 0.016

    def perfect_gas(pressure, temperature, x):
        enthalpy = cp * molar_mass * temperature
        entropy = molar_mass * (cp * math.log(temperature) - gas_constant * math.log(pressure))
        return compression.GasState(
            pressure=pressure, temperature=temperature, molar_mass=molar_mass,
            density=pressure / (gas_constant * temperature), Z=1.0, enthalpy=enthalpy,
            entropy=entropy, gibbs_energy=enthalpy - temperature * entropy,
            cp_molar=cp * molar_mass, cv_molar=(cp - gas_constant) * molar_mass,
            isentropic_exponent=cp / (cp - gas_constant),
        )

    monkeypatch.setattr(compression, "gas_state", perfect_gas)
    x, p1, p2, t1 = composition("CH4"), 5e6, 9e6, 300.0
    assert compression.isentropic_work(p1, t1, p2, x) == pytest.approx(
        cp * t1 * ((p2 / p1) ** (gas_constant / cp) - 1), rel=1e-10)
    assert compression.isentropic_outlet_temperature(p1, t1, p2, x) == pytest.approx(
        t1 * (p2 / p1) ** (gas_constant / cp), rel=1e-10)
    assert compression.isothermal_work(p1, t1, p2, x) == pytest.approx(
        gas_constant * t1 * math.log(p2 / p1), rel=1e-10)


@pytest.mark.parametrize("work", [compression.isentropic_work, compression.isothermal_work])
def test_pressure_ratio_one_and_just_above(work):
    x, p1, t1 = composition("CH4"), 5e6, 300.0
    rho1 = compression.gas_state(p1, t1, x).density
    assert work(p1, t1, p1, x) == 0.0
    for rise in (1e-9, 1e-7, 1e-6, 1e-5):
        p2 = p1 * (1 + rise)
        value = work(p1, t1, p2, x)
        assert value > 0
        # Leading term (p2 - p1) / rho1; the next one is of relative order rise.
        assert value == pytest.approx((p2 - p1) / rho1, rel=max(10 * rise, 1e-6))


def test_expansion_is_refused():
    x = composition("CH4")
    for work in (compression.isentropic_work, compression.isothermal_work):
        with pytest.raises(ValueError, match="expansion"):
            work(6e6, 300.0, 5e6, x)


def test_failed_density_solve_is_a_gas_state_error(monkeypatch):
    # GERG-2008 returns the ideal-gas density with ierr = 1 when it fails; the
    # properties would then be finite but wrong.
    x = composition("CH4")

    def failing(pressure, temperature, x, flag=0):
        return 1, "Calculation failed to converge", pressure / RGERG / temperature

    monkeypatch.setattr(compression, "DensityGERG_numba", failing)
    with pytest.raises(GasStateError, match="density not found"):
        compression.gas_state(5e6, 300.0, x)


@pytest.mark.parametrize("pressure, temperature", [(0.0, 300.0), (5e6, -1.0), (math.nan, 300.0), (5e6, math.inf)])
def test_invalid_state_is_a_gas_state_error(pressure, temperature):
    with pytest.raises(GasStateError):
        compression.gas_state(pressure, temperature, composition("CH4"))


def test_ideal_gas_heat_capacity_is_the_zero_density_limit():
    x, temperature = composition("NATURAL_GAS_gri30"), 300.0
    dilute = compression.gas_state(1.0, temperature, x)
    assert compression.ideal_gas_heat_capacity(temperature, x) == pytest.approx(
        dilute.cp_molar / dilute.molar_mass, rel=1e-6)


# --- Power models ---------------------------------------------------------------------

def test_default_and_invalid_power_model():
    assert station().power_model == "real_gas_exact"
    with pytest.raises(ValueError, match="power model"):
        station(power_model="gerg")


def test_ideal_gas_model_uses_ideal_gas_heat_capacity():
    compressor = station("H2", 80e5, 100e5, 288.15, power_model="ideal_gas")
    x = compressor.inlet.gas_mixture.eos_composition
    cp0 = compression.ideal_gas_heat_capacity(288.15, x)
    r_specific = RGERG / compression.gas_state(80e5, 288.15, x).molar_mass
    expected = cp0 * 288.15 * (1.25 ** (r_specific / cp0) - 1)
    assert compressor.calculate_specific_work() == pytest.approx(expected, rel=1e-12)
    compressor.thermodynamic_process = "isothermal"
    assert compressor.calculate_specific_work() == pytest.approx(r_specific * 288.15 * math.log(1.25), rel=1e-12)


def test_ideal_gas_model_has_the_ideal_gas_error_for_dense_methane():
    # feature/compressor's ideal_gas used the real-gas c_p and c_p/c_v here and
    # gave +64 % at 40 -> 80 bar; the ideal-gas limit is 7 % high.
    exact = station("CH4", 40e5, 80e5, 288.15).calculate_specific_work()
    ideal = station("CH4", 40e5, 80e5, 288.15, power_model="ideal_gas").calculate_specific_work()
    assert 1.0 < ideal / exact < 1.1


@pytest.mark.parametrize("process", ["isentropic", "isothermal"])
def test_models_agree_at_low_pressure(process):
    works = [station("CH4", 1e4, 2e4, power_model=m, thermodynamic_process=process).calculate_specific_work()
             for m in POWER_MODELS]
    assert max(works) / min(works) - 1 < 5e-3


@pytest.mark.parametrize("gas", ["H2", "CH4"])
@pytest.mark.parametrize("p1, ratio", [(80e5, 1.25), (50e5, 2.0)])
def test_isentropic_approximation_is_close_to_exact(gas, p1, ratio):
    # Within 0.5 % for isentropic compression up to 100 bar. The isothermal
    # approximation (inlet Z only) is coarser: 3.5 % for methane, 40 -> 80 bar.
    approx = station(gas, p1, p1 * ratio, power_model="real_gas_approx").calculate_specific_work()
    exact = station(gas, p1, p1 * ratio).calculate_specific_work()
    assert approx == pytest.approx(exact, rel=5e-3)


def test_approximation_has_the_isothermal_limit_for_kappa_one(monkeypatch):
    compressor = station(power_model="real_gas_approx")
    state = compression.gas_state(5e6, 300.0, compressor.inlet.gas_mixture.eos_composition)
    monkeypatch.setattr(compression, "gas_state", lambda p, t, x: compression.GasState(
        **{**state.__dict__, "isentropic_exponent": 1.0}))
    assert compressor.calculate_specific_work() == pytest.approx(
        state.Z * state.R_specific * 300.0 * math.log(1.2), rel=1e-12)


@pytest.mark.parametrize("model", POWER_MODELS)
def test_isothermal_work_is_below_isentropic_work(model):
    isothermal = station(power_model=model, thermodynamic_process="isothermal").calculate_specific_work()
    isentropic = station(power_model=model).calculate_specific_work()
    assert 0 < isothermal < isentropic


@pytest.mark.parametrize("model", POWER_MODELS)
def test_specific_work_tracks_changed_inlet(model):
    compressor = station(power_model=model)
    reference = station("H2", temperature=330.0, power_model=model)
    compressor.inlet.temperature = reference.inlet.temperature
    compressor.inlet.gas_mixture = reference.inlet.gas_mixture
    assert compressor.calculate_specific_work() == pytest.approx(reference.calculate_specific_work(), rel=1e-9)


def test_specific_work_ratio_override():
    compressor = station()
    assert compressor.calculate_specific_work(r=1.2) == pytest.approx(compressor.calculate_specific_work(), rel=1e-12)
    assert compressor.calculate_specific_work(r=1.0) == 0.0
    for bad in (0.9, 0.0, -1.0, math.nan, math.inf, True, "1.2"):
        with pytest.raises(ValueError):
            compressor.calculate_specific_work(r=bad)


def test_non_gerg_gas_is_refused():
    compressor = station()
    compressor.inlet.gas_mixture.method = "other"
    with pytest.raises(ValueError, match="GERG-2008"):
        compressor.calculate_specific_work()


# --- Shaft power and flow ------------------------------------------------------------

def test_shaft_power_is_mass_flow_times_work_over_efficiency():
    compressor = station(efficiency=0.8)
    mass_flow = 10.0 * compressor.inlet.gas_mixture.standard_density
    expected = mass_flow * compressor.calculate_specific_work() / 0.8 / 1e6
    assert compressor.calculate_shaft_power() == pytest.approx(expected, rel=1e-12)
    assert compressor.calculate_power() == compressor.power_consumption() == compressor.power_consumption_value


def test_reporting_uses_actual_pressures():
    compressor = station()
    before = compressor.calculate_power()
    compressor.compression_ratio = 1.5
    assert compressor.calculate_power() == pytest.approx(before, rel=1e-10)
    compressor.outlet.pressure = compressor.inlet.pressure
    assert compressor.calculate_power() == 0.0


def test_volume_flow_takes_precedence_over_mass_flow():
    compressor = station()
    expected = compressor.calculate_shaft_power()
    compressor.mass_flow_rate = 1e3  # ignored while flow_rate is set
    assert compressor.calculate_shaft_power() == pytest.approx(expected, rel=1e-12)
    compressor.flow_rate = 0.0
    assert compressor.calculate_shaft_power() == 0.0
    compressor.flow_rate = None
    compressor.mass_flow_rate = 10.0 * compressor.inlet.gas_mixture.standard_density
    assert compressor.calculate_shaft_power() == pytest.approx(expected, rel=1e-12)
    compressor.mass_flow_rate = None
    assert compressor.calculate_shaft_power() == 0.0


def test_flow_noise_within_tolerance_is_no_flow():
    compressor = station(flow=-5e-4)
    assert compressor.calculate_shaft_power() == 0.0
    compressor.flow_rate = -2e-3
    with pytest.raises(ReverseFlowError):
        compressor.calculate_shaft_power()
    compressor.flow_rate, compressor.mass_flow_rate = None, -1e-9
    with pytest.raises(ReverseFlowError):
        compressor.calculate_shaft_power()
    for bad in (math.nan, math.inf):
        compressor.flow_rate = bad
        with pytest.raises(ValueError):
            compressor.calculate_shaft_power()


def test_expansion_is_not_reported_as_negative_power():
    compressor = station(p1=6e6, p2=5e6)
    with pytest.raises(ValueError, match="expansion"):
        compressor.calculate_shaft_power()


def test_energy_methods_do_not_change_the_network_state():
    compressor = station(drive="gas_turbine", drive_efficiency=0.35)
    compressor.mass_flow_rate = 7.0
    state = (compressor.inlet.pressure, compressor.outlet.pressure, compressor.inlet.temperature,
             compressor.flow_rate, compressor.mass_flow_rate, compressor.compression_ratio)
    x = compressor.inlet.gas_mixture.eos_composition.copy()
    compressor.calculate_shaft_power()
    compressor.calculate_input_power()
    compressor.calculate_fuel_consumption()
    assert (compressor.inlet.pressure, compressor.outlet.pressure, compressor.inlet.temperature,
            compressor.flow_rate, compressor.mass_flow_rate, compressor.compression_ratio) == state
    np.testing.assert_array_equal(compressor.inlet.gas_mixture.eos_composition, x)
    assert compressor.power_consumption_value == 0.0  # only the legacy methods store it


# --- Drives ------------------------------------------------------------------------

@pytest.mark.parametrize("drive, efficiency", [("electric", 0.95), ("gas_turbine", 0.35), ("gas_engine", 0.42)])
def test_drive_input_power(drive, efficiency):
    compressor = station(drive=drive, drive_efficiency=efficiency)
    shaft = compressor.calculate_shaft_power()
    assert compressor.calculate_input_power() == pytest.approx(shaft / efficiency, rel=1e-12)
    if drive == "electric":
        assert compressor.calculate_electric_power() == compressor.calculate_input_power()
        for method in (compressor.calculate_fuel_power, compressor.calculate_fuel_consumption):
            with pytest.raises(ValueError, match="electric"):
                method()
    else:
        assert compressor.calculate_fuel_power() == compressor.calculate_input_power()
        with pytest.raises(ValueError, match="electric drives only"):
            compressor.calculate_electric_power()


def test_fuel_consumption_uses_the_lower_heating_value():
    compressor = station(drive="gas_turbine", drive_efficiency=0.35)
    fuel_rate = compressor.calculate_fuel_consumption()
    lhv = compressor.inlet.gas_mixture.LHV_J_per_kg
    assert lhv == pytest.approx(50.0e6, rel=2e-3)  # methane, 25 degC
    assert fuel_rate * lhv == pytest.approx(compressor.calculate_fuel_power() * 1e6, rel=1e-9)
    hydrogen = calculate_gas_mixture(1e5, 288.15, {"hydrogen": 1.0})
    assert compressor.calculate_fuel_consumption(hydrogen) * hydrogen.LHV_J_per_kg == pytest.approx(
        compressor.calculate_fuel_power() * 1e6, rel=1e-9)


def test_fuel_without_heating_value_is_refused():
    compressor = station(drive="gas_engine", drive_efficiency=0.4)
    with pytest.raises(ValueError, match="heating value"):
        compressor.calculate_fuel_consumption(calculate_gas_mixture(1e5, 288.15, {"nitrogen": 1.0}))


def test_drive_input_needs_drive_efficiency():
    compressor = station()
    assert compressor.calculate_shaft_power() > 0
    with pytest.raises(ValueError, match="drive_efficiency"):
        compressor.calculate_input_power()


@pytest.mark.parametrize("kwargs", [
    {"drive": "steam"}, {"efficiency": 0.0}, {"efficiency": 1.2}, {"efficiency": math.nan},
    {"drive_efficiency": 0.0}, {"drive_efficiency": 1.5}, {"drive_efficiency": "0.9"},
    {"thermodynamic_process": "polytropic"},
])
def test_invalid_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        station(**kwargs)


def test_positional_arguments_keep_their_order():
    inlet = Node(1, pressure_pa=5e6, temperature=300.0, gas_composition=GASES["CH4"])
    outlet = Node(2, pressure_pa=6e6, temperature=300.0, gas_composition=GASES["CH4"])
    compressor = Compressor(1, inlet, outlet, "gas_turbine", 1.2, "isothermal", 0.8, 42.0)
    assert (compressor.drive, compressor.compression_ratio, compressor.thermodynamic_process,
            compressor.efficiency, compressor.gas_density) == ("gas_turbine", 1.2, "isothermal", 0.8, 42.0)


def test_legacy_attributes_follow_the_inlet():
    compressor = station("H2", temperature=300.0)
    state = compression.gas_state(5e6, 300.0, compressor.inlet.gas_mixture.eos_composition)
    assert compressor.T1 == 300.0
    assert compressor.cp == pytest.approx(state.cp_molar / state.molar_mass, rel=1e-12)
    assert compressor.n == pytest.approx(compressor.cp / compressor.cv, rel=1e-12)
    compressor.inlet.temperature = 320.0
    assert compressor.T1 == 320.0
    assert compressor.cp != pytest.approx(state.cp_molar / state.molar_mass, rel=1e-6)
    assert station(thermodynamic_process="isothermal").n == 1


# --- Input files and networks ------------------------------------------------------

def test_csv_power_model_and_drive_efficiency(tmp_path):
    nodes = {i: Node(i, pressure_pa=50e5, temperature=288.15, gas_composition=GASES["CH4"]) for i in (1, 2, 3)}
    path = tmp_path / "compressors.csv"
    path.write_text(
        "compressor_index;inlet;outlet;drive;power_model;drive_efficiency\n"
        "1;1;2;gas_turbine;ideal_gas;0.35\n"
        "2;2;3;;;\n"
    )
    compressors = read_compressors(path, nodes)
    assert (compressors[1].drive, compressors[1].power_model, compressors[1].drive_efficiency) == (
        "gas_turbine", "ideal_gas", 0.35)
    assert (compressors[2].drive, compressors[2].power_model, compressors[2].drive_efficiency) == (
        "electric", "real_gas_exact", None)
    pd.DataFrame({"compressor_index": [1], "inlet": [1], "outlet": [2]}).to_csv(path, sep=";", index=False)
    assert read_compressors(path, nodes)[1].power_model == "real_gas_exact"


@pytest.mark.parametrize("column, value", [("power_model", "gerg"), ("drive_efficiency", "1.5"),
                                           ("drive_efficiency", "high"), ("drive", "steam")])
def test_csv_invalid_energy_settings(tmp_path, column, value):
    nodes = {i: Node(i, pressure_pa=50e5, temperature=288.15, gas_composition=GASES["CH4"]) for i in (1, 2)}
    path = tmp_path / "compressors.csv"
    path.write_text(f"compressor_index;inlet;outlet;{column}\n1;1;2;{value}\n")
    with pytest.raises(ValueError, match="line 2"):
        read_compressors(path, nodes)


def test_power_after_a_network_solve_uses_the_solved_state():
    network = series()
    network.simulation(tol=1e-3)
    for compressor in network.compressors.values():
        assert compressor.reverse_flow_tolerance == 1e-3
        assert compressor.flow_rate > 0
        ratio = compressor.outlet.pressure / compressor.inlet.pressure
        assert ratio == pytest.approx(compressor.compression_ratio, rel=1e-12)
        power = compressor.calculate_power()
        expected = (compressor.flow_rate * compressor.inlet.gas_mixture.standard_density
                    * compressor.calculate_specific_work(r=compressor.compression_ratio) / compressor.efficiency / 1e6)
        assert power == pytest.approx(expected, rel=1e-9)
        compressor.compression_ratio *= 1.1  # a later setting, not the solved state
        assert compressor.calculate_power() == pytest.approx(power, rel=1e-12)


@pytest.mark.parametrize("name, value", [
    ("efficiency", -0.8), ("efficiency", 0), ("efficiency", math.nan),
    ("drive_efficiency", -0.35), ("drive_efficiency", 35),
    ("drive_efficiency", math.inf), ("power_model", "real_gas_excat"),
    ("thermodynamic_process", "isothemal"),
])
def test_reporting_rejects_invalid_setting_changes(name, value):
    c = station(drive="gas_turbine", drive_efficiency=0.35)
    with pytest.raises(ValueError):
        setattr(c, name, value)
        c.calculate_fuel_consumption()


@pytest.mark.parametrize("pressure, temperature", [(101325.0, 0.0), (1e5, 15.0)])
def test_reporting_after_in_place_inlet_change(pressure, temperature):
    def make(gas):
        c = station(gas, drive="gas_engine", drive_efficiency=0.4)
        c.inlet.gas_mixture = calculate_gas_mixture(
            5e6, 300.0, GASES[gas], p_ref_dens_Pa=pressure, T_ref_dens_degreeC=temperature,
        )
        return c

    c, ref = make("CH4"), make("H2")
    gas = c.inlet.gas_mixture
    old_density = gas.standard_density
    gas.eos_composition[:] = ref.inlet.gas_mixture.eos_composition
    assert c.calculate_specific_work() == pytest.approx(ref.calculate_specific_work())
    assert c.calculate_shaft_power() == pytest.approx(ref.calculate_shaft_power(), rel=1e-10)
    assert c.calculate_fuel_consumption() == pytest.approx(ref.calculate_fuel_consumption(), rel=1e-10)
    assert gas.standard_density == old_density  # reporting leaves the network alone


@pytest.mark.parametrize("density", [math.nan, math.inf, 0.0, -1.0])
def test_invalid_standard_density_cannot_produce_shaft_power(density):
    c = station()
    c.inlet.gas_mixture.standard_density = density
    with pytest.raises(GasStateError):
        c.calculate_shaft_power()


@pytest.mark.parametrize("bad", ["negative", "sum", "length"])
@pytest.mark.parametrize("as_fuel", [False, True])
def test_composition_checked_for_compressed_and_fuel_gas(bad, as_fuel):
    c = station(drive="gas_engine", drive_efficiency=0.4)
    gas = station().inlet.gas_mixture if as_fuel else c.inlet.gas_mixture
    if bad == "negative":
        gas.eos_composition[:2] = [1.1, -0.1]
    elif bad == "sum":
        gas.eos_composition[0] = 0.9
    else:
        gas.eos_composition = np.append(gas.eos_composition, 0.0)
    with pytest.raises(GasStateError):
        if as_fuel:
            c.calculate_fuel_consumption(gas)
        else:
            c.calculate_specific_work()


def test_nondefault_solve_tolerance_reaches_power_reporting():
    network = series()
    network.simulation(tol=1e-5)
    c = network.compressors[1]
    assert c.reverse_flow_tolerance == 1e-5
    c.flow_rate = -5e-5
    with pytest.raises(ReverseFlowError):
        c.calculate_shaft_power()
