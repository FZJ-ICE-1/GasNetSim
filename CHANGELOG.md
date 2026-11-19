# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## UNRELEASED

### Changed
- Add modular `Problem`/`Solver` interfaces for simulation internals
- Add an optional `staggered` coupling strategy for composition-sensitive cases (`coupling_strategy="staggered"`)
- The direct strategy uses the pressure-flow formulation (`formulation="pressure_flow"`, nodal pressures and pipe flows as unknowns) by default. `formulation=None`, the new default, falls back to the nodal formulation (`"pressure"`) for networks with connections other than pipelines and with `use_cuda` or `sparse_matrix`; the staggered strategy always uses the nodal formulation. Pass `formulation="pressure"` to use the earlier nodal formulation; this does not reproduce earlier numerical results, because the physical calculations listed under *Fixed* changed as well.
- The default viscosity method is the density-dependent Lohrenz-Bray-Clark correlation (`viscosity_method="LBC"`, using the GERG-2008 density) instead of Herning-Zipperer. Pass `viscosity_method="Herning-Zipperer"` to `calculate_gas_mixture` to keep the earlier method.
- `run_time_series` returns numpy arrays instead of nested lists (`GasNetSim.simulation.results`). Gas compositions are `(time step x node x component)` arrays in `composition_dtype` (float32 by default) with the component names in `results["components"]`, instead of one dictionary per node and step. The result also holds `"converged"` (one flag per step), `"time_steps"` and `"files"`. New options: `output_format="npz"` or `"parquet"`, the `"nodal_hydrogen_fraction"` result key, and `chunk` (a number of steps, `"day"`, `"week"` or `"month"`), which writes a part file per chunk; the result arrays are then not returned, and the data are read from the files listed in `results["files"]`.
- Add `batch_outflow` to `Network.simulation` (and through it `run_snapshot` / `run_time_series`), kept as `network.batch_outflow`: the gas a pipe delivers to its downstream node per batch-tracking step. `"end_of_step"` (default, previous behaviour) delivers the gas at the discharge end after the step, i.e. the last batch that crossed it, so the delivered composition jumps when a batch head crosses the outlet and only the last of several batches leaving in one step is counted. `"time_averaged"` delivers the length-weighted mean of all gas that crossed the discharge end during the step (`averaged_batch_outflow`); it is continuous in the flow and counts every batch. The batches retained in the pipe are the same in both. On the German hydrogen-injection network, an hour whose end-of-step outflow switched between 31 and 51 mol-% H2 for a 0.04 sm3/s flow change made Newton cycle (residual alternating 2.26/2.34 sm3/s for 1000 iterations); with `"time_averaged"` it converges in 8 iterations.

### Fixed
- With `simple_mixing`, a returned state is checked against the mixing balance (each node holds the flow-weighted mix of its inflows and supply, tolerance 1e-6 mole fraction; `result.mixing_residual_max`). When the converged flow directions form a loop, the composition tracker kept the node order of an earlier iterate and returned compositions that did not belong to the flows (up to 8 mol-% at 32 nodes on the German network with elevations); such a state is now rejected.
- Reject a solution with non-positive absolute pressure at any node. The pipe laws contain only squared pressures, so such a root satisfies the equations; it was accepted, and in `run_time_series` it became the warm start of every later step, which then failed in GERG-2008 (ZeroDivisionError) for the rest of the run. It is now reported as a failed step and not reused.
- The pressure-flow formulation kept the pipe velocities of its initial guess during the solve, so batch tracking moved batches with them (on Irish13, batches in two pipes crossed the whole pipe in one step instead of staying at the inlet). The velocities now follow each iterate's flows and pressures, as in the nodal formulation.
- Use tracked compositions in direct-solve pipe laws and demand conversions, which changes pressures and flows when gas composition changes.
- Check solver and returned-network residuals before accepting a simulation, including the final balance of staggered coupling; the returned network must satisfy the requested tolerance itself.
- Pass method-appropriate iteration limits to SciPy root solvers.
- `Problem.jacobian` returns dF/dx in every formulation (they returned -dF/dx, the convention of `NewtonRaphsonSolver`), and `NewtonRaphsonSolver` solves J dx = -F. `ScipySolver` passed the reversed Jacobian to `scipy.optimize.root`: "lm" reported success at the initial point of Irish13 (residual 310 sm3/s) and "hybr" did not converge.
- The residual is a function of the unknowns. Each evaluation built on the state the previous one left behind (demand targets converted with the previous iterate's gas, compositions tracked from the previous iterate's, and a flow-friction iteration stopped at 0.1 %), so F(x) changed by up to 8.9 sm3/s depending on what had been evaluated before, on a network with two supplies of different gas and an energy demand. Every evaluation now starts from the start-of-step state and settles friction factor, flow direction, composition and demands at x; a state that does not settle raises instead of being accepted. `initial_state` no longer seeds compositions in a separate pass.
- `ScipySolver` reports convergence when max|F| <= tol, as `NewtonRaphsonSolver` does. It passed the residual tolerance as SciPy's `tol`, which for "hybr" and "lm" is a relative change of x; it now uses `scipy_tol` (default 1e-12) for that.
- Staggered coupling ends every outer iteration with a frozen-composition pressure step, so it returns a balanced network, and starts every composition step from the start-of-step state (batch tracking with injections previously did not converge).
- Start composition tracking from the gas present at the start of the step rather than from the seeded compositions, which changes direct `no_mixing` and `batch_tracking` results when compositions vary.
- Default `composition_relaxation_factor` of staggered coupling is 1.0 (no damping): it converged in 3-6 outer iterations on the H2 injection example, against 11-12 with the former 0.5.
- Recompute nodal gas mixtures during a solve only where pressure or composition changed since their last evaluation (composition changes up to 1e-10 are ignored), about 40-55% fewer EOS evaluations.
- The pipe law used 15 degC as standard temperature while nodal flows, `HHV_J_per_sm3` and `standard_density` used 0 degC (since 5bf60a1, Nov 2024), so pipes carried 5.2% less mass than energy demands required and friction pressure drops were about 11% too small. Both now use one set of reference conditions (`gas_mixture/standard_conditions.py`, default 25 degC combustion / 0 degC, 1.01325 bar; `set_standard_conditions()` to change it before building a network). Volumetric inputs are read at these conditions.
- Gas supplied at a junction node (negative nodal flow) is mixed with the pipe inflows in composition tracking; it was ignored, so a supply node took on, and passed on, the undiluted inflow. Supplies are converted between energy and volume with the heating value of the supplied gas (`Node.supply_gas_mixture`) instead of the gas present at the node.
- The pipe law and slope correction use the compressibility factor at the pipe's average pressure and temperature instead of the upstream node's.
- The Reynolds number is computed from the mass flow, 4 m / (pi D mu); it used an ideal-gas velocity with the real-gas density at the upstream node (about 20% too high). The flow velocity (batch tracking) includes Z at the average state (it was about 15% too high).
- `run_time_series` also records a time step as failed (NaN, `converged` False) on `ValueError` (flow-direction cycle, EOS out of range) and `ArithmeticError`; these previously stopped the whole run. Other exceptions still stop it. The error log no longer keeps a copy of the network per failed step.

### Upgrading
- Results of earlier versions are not reproduced by any option: standard conditions, compressibility, Reynolds number, viscosity and composition tracking changed (see *Fixed*).
- Read compositions by component name rather than from per-node dictionaries:

  ```python
  results = gns.run_time_series(network, profiles, results_to_save=["nodal_gas_composition"])
  h2 = results["components"].index("hydrogen")
  hydrogen = results["nodal_gas_composition"][:, :, h2]  # time step x node
  ok = np.asarray(results["converged"])                  # False for failed steps (NaN rows)
  ```
- With `chunk`, load the part files listed in `results["files"]` (for example with `np.load` for `"npz"`).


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
