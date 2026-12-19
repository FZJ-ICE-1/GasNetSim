# Development Guide

This guide provides development information for contributors working on the GasNetSim project.

## Development Commands

### Installation & Setup
```bash
# Install in editable mode
pip install -e .
pip install -r requirements.txt

# Or using Poetry (preferred)
poetry install
poetry shell
```

### Testing
```bash
# Run all tests
pytest tests/

# Run specific test files
pytest tests/test_network.py
pytest tests/test_gerg2008_eos.py
pytest tests/test_timeseries.py
```

### Code Quality
```bash
# Format code (automatically enforced)
black .

# Setup/run pre-commit hooks
pre-commit install
pre-commit run --all-files
```

### Build & Dependencies
```bash
# Export requirements.txt from pyproject.toml (done automatically by pre-commit)
poetry export -f requirements.txt --output requirements.txt --without-hashes
```

## Architecture Overview

**GasNetSim** is a gas network steady-state simulation package with hydrogen injection analysis capabilities.

### Core Components (`GasNetSim/components/`)

- **Network** (`network.py`) - Main simulation engine using sparse matrix operations, optional CUDA support; stores nodes and components in ascending ID order, the order of the simulation index
- **Node** (`node.py`) - Network nodes (demand/supply/junction) with gas composition and geographic data
- **Pipeline** (`pipeline.py`) - Gas transmission pipelines with flow calculations and batch tracking; the pipe law is smoothed at zero flow on a scale proportional to the network's reference pressure (`ZERO_FLOW_SMOOTHING_RELATIVE`)
- **Gas Mixture** (`gas_mixture/`) - Advanced property calculations via GERG-2008 equation of state
  - GERG-2008 implementation with Numba optimization for performance
  - Viscosity methods (Lohrenz-Bray-Clark, the default; Herning-Zipperer; Lucas)
  - Reference (standard) conditions in `gas_mixture/standard_conditions.py`, shared by gas mixtures and the pipe law; each mixture records the ones it was calculated with (`reference_conditions()`)
  - States outside the EOS domain (non-positive or non-finite pressure or temperature) raise `GasStateError`
  - Heating value calculations
- **Utils** (`utils/`) - Network creation from CSV, CUDA support, plotting functions

### Simulation Engine (`simulation/`)
- **Time Series** (`timeseries.py`) - Dynamic simulations with profile-based demand modeling
- **Formulations** (`formulations/`) - Pressure-flow (default for pipeline-only networks) and nodal pressure problems, composition tracking
- **Strategies** (`strategies/`) - Direct and staggered coupling of hydraulics and composition
- **Results** (`results.py`) - Array-based time-series results labelled with node and pipeline IDs, chunked output in Excel, CSV, JSON, HDF5, npz or Parquet

### Key Dependencies
- **Scientific**: NumPy, SciPy, Pandas, Matplotlib
- **Specialized**: Cantera (chemical properties), NetworkX (graph operations)
- **Performance**: Numba (JIT compilation), optional CuPy (GPU acceleration)
- **Geospatial**: GeoPandas, Shapely (network visualization)

## Network Definition Pattern

Networks are typically defined using CSV files:
- `*_nodes.csv` - Node definitions with coordinates, types, and properties
- `*_pipelines.csv` - Pipeline connections with physical properties
- `*_resistance.csv` - Network resistance data (optional)

Example usage:
```python
import GasNetSim as gns
from pathlib import Path

network = gns.create_network_from_csv(Path("./"))
network.simulation(use_cuda=False, tol=0.0001)
```

### Compressor energy

The network solve holds each compressor's outlet at `compression_ratio`
times its inlet pressure and finds its flow. Power and fuel are reported
afterwards, on request; the simulation does not call these methods, and they
change nothing in the network (no fuel is withdrawn).

```python
network.simulation()
compressor = network.compressors[1]
compressor.drive_efficiency = 0.95          # motor: shaft power / electric power

compressor.calculate_specific_work()        # J/kg, reversible
compressor.calculate_shaft_power()          # MW
compressor.calculate_electric_power()       # MW

compressor.drive = "gas_turbine"
compressor.drive_efficiency = 0.35          # shaft power / fuel power (LHV)
compressor.calculate_fuel_power()           # MW
compressor.calculate_fuel_consumption()     # kg/s of inlet gas
```

- The methods use the actual end-node pressures, the inlet node's temperature
  and gas, and the compressor's flow (`flow_rate` in sm3/s times the inlet
  standard density, or `mass_flow_rate` in kg/s when `flow_rate` is None).
- `power_model` selects the reversible specific work, from GERG-2008 at the
  inlet state:
  - `real_gas_exact` (default): isentropic enthalpy rise, or isothermal Gibbs
    energy rise.
  - `real_gas_approx`: closed form with the inlet compressibility factor and
    isentropic exponent. Across the seven reference cases, the largest
    absolute relative errors against the exact model were 0.87% for
    isentropic and 5.65% for isothermal work. Both occurred for methane
    compressed from 80 to 160 bar at 280 K.
  - `ideal_gas`: ideal-gas heat capacity at the inlet temperature, held
    constant; about 10 % above the exact work for natural gas at 50 bar.
- `efficiency` is the overall compressor efficiency, reversible gas power
  over shaft power, including mechanical losses (isentropic or isothermal
  efficiency, by `thermodynamic_process`). Shaft power = mass flow * specific
  work / efficiency.
- `drive_efficiency` has no default; drive input power needs it. Electric
  power applies to `drive="electric"` only, fuel power and consumption to
  `gas_turbine` and `gas_engine` only.
- Single gas phase and fixed composition. The outlet temperature is not
  calculated or passed to the network.

## Testing Approach

- **Validation tests** comparing against reference implementations
- **Performance benchmarks** (Numba vs standard implementations) 
- **Property calculation accuracy** tests for GERG-2008 and heating values
- **Network simulation** tests using example networks (Irish13, German_resistance)
- **Jupyter notebooks** for visual validation in tests/ directory

## Recent Improvements

**Sparse Index Mapping Support (2025):**
- Fixed IndexError crashes when networks have non-consecutive node indices (e.g., [1, 5, 10, 15])
- Added index mapping system in Network class to handle sparse → dense matrix index conversion
- Updated all matrix operations to use proper indexing
- Maintained backward compatibility with existing networks
- Comprehensive test coverage for sparse indexing scenarios

## Current Development Areas

Based on recent commits and git status:
- GERG-2008 equation of state improvements
- Time series simulation capabilities  
- Pipeline modeling enhancements
- Tutorial development and documentation