# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## UNRELEASED

### Changed
- Add modular `Problem`/`Solver` interfaces for simulation internals
- Add an optional `staggered` coupling strategy for composition-sensitive cases (`coupling_strategy="staggered"`)

### Fixed
- A fresh install could not import pyarrow: GasNetSim requires NumPy below 2, but pyarrow 26 and later need NumPy 2 (without declaring it), so Parquet input and output failed with `ImportError: pyarrow requires NumPy 2.0 or newer`. pyarrow is now limited to `<26` until GasNetSim supports NumPy 2.
- Batch tracking admitted the gas entering a pipe during a time step with zero
  length, so each pipe delayed a change in composition by one time step. The
  admitted gas now fills the distance it travels in the step.
- Batch tracking took the gas ahead of a pipe's front-most batch from the
  downstream node's current composition, a mix of everything arriving there.
  Pipes now keep their own (`outflow_composition`), and the batch state of the
  start of a time step, including it, is restored before every evaluation.
- A flow reversal read a pipe's batch state as if it had been stored for the
  new direction. The state is now re-expressed for the new direction
  (`batch_tracking(..., previous_direction=)`, `Pipeline.batch_direction`).
- The staggered coupling strategy took the batch snapshot inside its outer
  loop, so the batches advanced once per outer iteration instead of once per
  time step. The snapshot is now taken once per time step.
- A pipe without a batch state was filled with its discharge-end node's gas as
  other pipes, or earlier solver evaluations of the same step, had already
  changed it, so the result depended on the order of processing and on the
  coupling strategy. It is now filled with the gas its end nodes held at the
  start of the time step (captured in the batch snapshot).
- Known limitation: in a chain of pipes, the gas a pipe discharges by the end
  of a step is admitted to the next pipe as if it had entered over the whole
  step. A composition change can therefore cross several pipes that are short
  compared with the distance travelled per step too early (previously, each
  pipe delayed it by one step). For eight 100 m pipes and 150 m per step, a
  one-step hydrogen pulse reaches the end in step 0 instead of step 5.


## v0.2.2

### Fixed

- Fixed node and pipeline indexing
- Added an if-condition for `no_mixing` in `gas_composition_tracking()`

## v0.2.1

### Changed

- Use caches for gas mixture properties calculation to accelerate imports
- Update tutorials/02_gas_mixture_properties.ipynb to show the import speed improvement

## v0.2.0 - 2025-12-27

### Added

- Tutorials implemented using Binder
- Function to create network using files
- Use `networkx` for topological sort of pipelines and nodes
- Different reference temperature values for gas mixture heating value calculation (15 or 25 degrees Celsius)
- Reference pressure, temperature and composition for gas mixture initialization
- pre-commit hooks for automatically updating requirements.txt
- Compressor model and corresponding examples and tests

### Changed

- Changed the packaging tool from `setuptools` / `poetry` to `uv`
- Changed reference temperature for GasMixture class (wrt. density and combustion properties)
- Changed run_time_series() to use profiles instead of profile file path
- Improved results saving of time series simulations (support different output file formats)
- Simulation solver uses individual indexing system for nodes and pipelines

### Deprecated

- Renamed create_network_from_csv() to create_network_from_folder() for clarity and add FutureWarning

## v0.1.0

### Added

- Added support for parallel pipelines
- Test for pipeline outlet temperature calculation function
- Test and validation with original [C++ implementation](https://github.com/usnistgov/AGA8/tree/master/AGA8CODE/C) of
  GERG-2008 EOS
- Added support of heating value calculation for GERG2008 gas mixture class
- Tests and validations for the implementation of the heating values calculation
- Tests and validations of gas mixture properties calculation using the _thermo_ package and the GERG-2008 EOS

### Changed

- Change `Cantera` dependency to `v3.0.0`
- Fixed pipeline outlet temperature calculation
- Fixed GERG-2008 implementation
- Set default gas mixture EOS for simulation to GERG-2008

### Removed

- Local adapted implementation of `thermo` package