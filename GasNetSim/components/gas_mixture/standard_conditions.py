"""Reference conditions of every standard cubic metre (sm3) in GasNetSim.

One set of conditions is used everywhere a volume at standard conditions
appears: nodal volumetric flows, the energy <-> volume conversion
(``GasMixture.HHV_J_per_sm3``), ``GasMixture.standard_density`` and the pipe
law (``Pipeline``), whose flow constant contains T_st / p_st. If these differ,
the pipe law transports a different mass than the nodal flows describe.

Defaults are the German / EU gas-transport convention, 25 degC combustion and
0 degC, 1.01325 bar metering (Regulation (EU) 2015/703, Art. 13; DVGW G 260).
ISO 13443 uses 15 degC, 1.01325 bar. To use other conditions, call
``set_standard_conditions`` before any network or gas mixture is created:
mixtures already computed keep the conditions they were computed at.

Standard volumes are ideal-gas volumes (Z_st = 1).
"""
from scipy.constants import atm, zero_Celsius

STANDARD_TEMPERATURE = zero_Celsius  # K, volume reference (0 degC)
STANDARD_PRESSURE = atm  # Pa, volume reference (1.01325 bar)
COMBUSTION_REFERENCE_TEMPERATURE_DEGC = 25.0  # heating values


def set_standard_conditions(temperature=None, pressure=None, combustion_temperature_degC=None):
    """Change the reference conditions (temperature and pressure in K and Pa)."""
    global STANDARD_TEMPERATURE, STANDARD_PRESSURE, COMBUSTION_REFERENCE_TEMPERATURE_DEGC
    if temperature is not None:
        STANDARD_TEMPERATURE = float(temperature)
    if pressure is not None:
        STANDARD_PRESSURE = float(pressure)
    if combustion_temperature_degC is not None:
        COMBUSTION_REFERENCE_TEMPERATURE_DEGC = float(combustion_temperature_degC)
