# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## UNRELEASED

### Added
- Compressor energy reporting (`GasNetSim/components/gas_mixture/compression.py`, `Compressor`): `calculate_specific_work` (J/kg), `calculate_shaft_power`, `calculate_input_power`, `calculate_electric_power`, `calculate_fuel_power` (MW; fuel on a lower-heating-value basis) and `calculate_fuel_consumption` (kg/s). They use the state at the time of the call: actual end-node pressures, the inlet node's temperature and gas, and the flow. They are not called by the simulation, change no network state and do not withdraw fuel from the network. `power_model` (keyword) selects the specific work: `real_gas_exact` (default; GERG-2008 enthalpy rise at the isentropic outlet temperature, or the Gibbs energy rise at the inlet temperature for isothermal compression), `real_gas_approx` (closed form with the inlet compressibility factor and real-gas isentropic exponent) or `ideal_gas` (ideal-gas heat capacity at the inlet temperature, held constant). The exact model agrees with CoolProp within 0.012 % for methane, hydrogen, natural gas and a methane-hydrogen blend up to 160 bar. The largest deviations of the approximate model from the exact model across the seven reference cases were −0.865% for isentropic work and +5.65% for isothermal work (methane from 80 to 160 bar at 280 K). `efficiency` is the overall isentropic or isothermal efficiency from gas to shaft; `drive_efficiency` (keyword, no default) is the motor efficiency or, for `gas_turbine` and `gas_engine`, shaft power over fuel power, and is required for drive input. Electric and fuel calculations refuse a drive they do not apply to. Compressor CSV files accept optional `power_model` and `drive_efficiency` columns.

### Changed
- Add modular `Problem`/`Solver` interfaces for simulation internals
- Add an optional `staggered` coupling strategy for composition-sensitive cases (`coupling_strategy="staggered"`)
- The direct strategy uses the pressure-flow formulation (`formulation="pressure_flow"`, nodal pressures and pipe flows as unknowns) by default. `formulation=None`, the new default, falls back to the nodal formulation (`"pressure"`) for networks with connections other than pipelines and compressors and with `use_cuda` or `sparse_matrix`; the staggered strategy always uses the nodal formulation. Pass `formulation="pressure"` to use the earlier nodal formulation; this does not reproduce earlier numerical results, because the physical calculations listed under *Fixed* changed as well.
- The default viscosity method is the density-dependent Lohrenz-Bray-Clark correlation (`viscosity_method="LBC"`, using the GERG-2008 density) instead of Herning-Zipperer. Pass `viscosity_method="Herning-Zipperer"` to `calculate_gas_mixture` to keep the earlier method.
- `run_time_series` returns numpy arrays instead of nested lists (`GasNetSim.simulation.results`). Gas compositions are `(time step x node x component)` arrays in `composition_dtype` (float32 by default) with the component names in `results["components"]`, instead of one dictionary per node and step. The result also holds `"converged"` (one flag per step), `"time_steps"` and `"files"`. New options: `output_format="npz"` or `"parquet"`, the `"nodal_hydrogen_fraction"` result key, and `chunk` (a number of steps, `"day"`, `"week"` or `"month"`), which writes a part file per chunk; the result arrays are then not returned, and the data are read from the files listed in `results["files"]`.
- Add `batch_outflow` to `Network.simulation` (and through it `run_snapshot` / `run_time_series`), kept as `network.batch_outflow`: the gas a pipe delivers to its downstream node per batch-tracking step. `"end_of_step"` (default, previous behaviour) delivers the gas at the discharge end after the step, i.e. the last batch that crossed it, so the delivered composition jumps when a batch head crosses the outlet and only the last of several batches leaving in one step is counted. `"time_averaged"` delivers the length-weighted mean of all gas that crossed the discharge end during the step (`averaged_batch_outflow`); it is continuous in the flow and counts every batch. The batches retained in the pipe are the same in both. On the German hydrogen-injection network, an hour whose end-of-step outflow switched between 31 and 51 mol-% H2 for a 0.04 sm3/s flow change made Newton cycle (residual alternating 2.26/2.34 sm3/s for 1000 iterations); with `"time_averaged"` it converges in 8 iterations.
- Network maps use an offline Natural Earth background by default (issue #5). `plot_network_pipeline_flow_results(backend="auto")` previously downloaded CARTO or OpenStreetMap tiles, and CARTO now requires an API key; it now uses your shapefile if `shapefile_path` exists and otherwise the new `"naturalearth"` backend, and never requests online tiles. GasNetSim includes Natural Earth 1:50m countries (5.1.1) and lakes (5.0.0) as `GasNetSim/data/naturalearth/ne_50m.gpkg` (public domain, 2.2 MB), with sources and checksums in `naturalearth.json` and a rebuild script in `tools/`. The `"cartopy"` backend draws the same data instead of `cartopy.feature`, which downloads on first use. Change the colours with `basemap_style`. See `docs/basemaps.md`.
- `backend="contextily"` still downloads tiles, from a single provider: `basemap_provider` (e.g. OpenStreetMap), otherwise CARTO Positron when `CARTO_API_KEY` is set. It no longer tries CARTO and then OpenStreetMap and its tile servers in turn: without a source, or if the tiles cannot be loaded, it warns and draws the Natural Earth background. Tile requests identify GasNetSim in their User-Agent instead of Contextily's random one, and only standard OpenStreetMap Mapnik tiles are cached in a persistent directory (`GASNETSIM_TILE_CACHE`, default the user cache directory), as OpenStreetMap's tile usage policy asks. CARTO sources receive the key (`get_carto_basemap`, `configure_carto_basemap`; `CartoKeyError` without one), only over HTTPS and never in the persistent cache; tile failures warn without URLs or keys, and the plot no longer prints the provider URL.
- Unavailable backends (Cartopy, Contextily, a missing shapefile) fall back to `"naturalearth"` instead of `"basic"`, keeping the other plot options; an unknown `backend` raises `ValueError`.
- Compressors are solved as part of the network equations (`GasNetSim/simulation/formulations/compressor_groups.py`). Nodes linked by compressors share one pressure unknown, p_i = factor_i * p_anchor, so p_outlet = r * p_inlet holds exactly at every iterate and no pressure residual (Pa) has to share a tolerance with the flow residuals (sm3/s). The pressure-flow formulation has the compressor flows as unknowns, entering the balances of their end nodes; the nodal formulation sums the balances of each linked group, in which the compressor flows cancel, and finds the flows from the individual balances. Both give the same solution, and the default formulation now includes networks with compressors. A compressor between a fixed-pressure node and a junction fixes the junction's pressure (p_reference / r, or r * p_reference).
- A solution that needs gas to flow backwards through a compressor (flow below `-tol`) is rejected with `ReverseFlowError`, now a `RuntimeError`, so `run_time_series` records the step as failed. Compressors in parallel or in a closed loop, a group of compressors linked to more than one fixed-pressure node, and a non-positive compression ratio raise `ValueError`: the flows are then undetermined.
- `Compressor` refuses an unknown `drive` (allowed: `electric`, `gas_turbine`, `gas_engine`) and an `efficiency` outside (0, 1] with `ValueError`. `cp`, `cv`, `n` and `T1` are read-only properties of the current inlet state (GERG-2008 heat capacities in J/(kg K), `n` = cp/cv, or 1 for isothermal compression) instead of values fixed when the compressor was created; the energy calculations do not use them. A compressor flow below zero but within the solve's tolerance, accepted as forward by the network solve, is reported as no flow; a larger reverse flow raises `ReverseFlowError` from the energy methods.
- Removed `Compressor.update_flow_rate` and `Compressor.calculate_incoming_flows_and_derivatives`, the earlier compressor model (see *Fixed*). `Network.update_compressor_parameters` only refreshes the compressors' end nodes and gas; it no longer sets their flows or any pressure.
- `create_network_from_folder` tells the files apart by the end of their names (`<network>_nodes.csv`, `..._compressors.csv`, also singular, or without underscore as in `1nodes.csv`); a name that ends otherwise is matched by the one component keyword it contains, as before. Two files for one component, or a name with the keywords of several, raise `ValueError`. The folder path may be a string.
- Support NumPy 2: the requirement is `numpy>=1.19.2,<3` (was `<2`), and the lock file resolves NumPy 2 (2.0.2 on Python 3.9, 2.2.6 on 3.10, 2.3.5 on 3.11 and 3.12). NumPy 1 remains supported and tested in CI (`test:numpy1`), as does an installation with the newest allowed dependencies (`test:fresh-install`). pyarrow stays `<26` for NumPy 1 users.

### Fixed
- `Pipeline.calc_pipe_outlet_temp()` uses the actual upstream temperature and gas properties for reverse flow and returns the surrounding temperature at zero flow (#12). It also uses the configured `heat_transfer_coefficient`, which defaults to 3.69 W/(m² K).
- Networks in which a node is reached only through a compressor did not solve: two compressors in series, or a compressor with demands on both sides, failed with `TypeError` before the first iteration, because the initial pressures were not carried across compressors. The default initialization (`resistance_weighted`) now carries them with the ratio, and raises `ValueError` naming any node no connection reaches. It also no longer changes a reference pressure: a given pressure equal to that of a neighbouring reference node (e.g. a warm start of 60 bar next to a 60 bar reference) made it replace the reference pressure with a lower guess, and the solve then converged with the wrong boundary condition (a 60 bar reference solved at 30 bar, with 102 sm3/s instead of 0 through the pipe to it). A network whose pressures are all fixed by references and compressor ratios, such as a compressor between a reference and a demand with no other connection, failed; it now solves with no pressure unknowns. The compressor model itself set each compressor's flow to the mean of its end-node balances over the adjoining pipelines only, ignoring other compressors, and then overwrote the outlet pressure with r * p_inlet after the step, outside the Newton system.
- Networks with resistances or linear resistances could not be simulated (#9): `Resistance` and `LinearResistance` lacked `calc_flow_velocity` and `calculate_stable_flow_rate`, which the solve calls, and raised `ValueError` when their end pressures were equal, a valid state (an idle resistance). Equal pressures now give zero flow. The square-root law of `Resistance` is smoothed at zero flow like the pipe law, with the network's smoothing parameter, so its derivative stays finite (it was infinite at equal pressures); away from zero flow the law is unchanged. Linear resistances were never refreshed with the network, so one with reverse flow kept the gas of its inlet; they are now refreshed with the resistances and use the upstream gas, which a resistance also picks by itself whenever its flow or derivative is evaluated. Linear resistances now appear in the connection matrix, and integer (NumPy) pressures no longer overflow the square law. A resistance has no velocity (`calc_flow_velocity` returns None), and its value must be a positive number. `examples/Irish13_resistance` now converges (17 iterations). Networks without resistances give identical results.
- `sparse_matrix=True` failed for every network (#10). The sparse zero matrix was built with an invalid constructor, entries were set with chained indexing (`m[i][j]`), `np.delete` was applied to a sparse matrix, the sparse row sums were n x 1 matrices that broadcast in the nodal balance, Newton solved with `np.linalg.solve`, and the sparse connection matrix was returned empty. The connection, mapping and Jacobian matrices are now assembled from their entries (sparse as CSR), sparse Newton steps use `scipy.sparse.linalg.spsolve`, and a singular sparse Jacobian raises `numpy.linalg.LinAlgError` like a dense one instead of giving NaN. The sparse nodal formulation gives the results of the dense one (`formulation="pressure"`); dense results are unchanged. `pressure_flow` stays dense only, and CUDA is unchanged. `ScipySolver` methods `hybr` and `lm` need a dense Jacobian: `Network.simulation` and `run_time_series` now reject them with `sparse_matrix=True` (`NotImplementedError`) before solving.
- `Compressor.calculate_power` looked up `cp` and `cv` under names the gas mixture does not use and so always used the constants 2142 and 1648 J/(kg K), whatever the gas: the isentropic power was 89 % too low for hydrogen from 50 to 100 bar (111 instead of 987 kJ/kg) and 3 % too high for methane from 50 to 60 bar. It also used the nominal ratio and the inlet temperature at creation, and the isothermal process gave the isentropic formula with exponent 1, i.e. zero power. It now returns the shaft power of the energy calculations above (`real_gas_exact` by default).
- `create_network_from_folder` passed every file whose name contained "compressor" to the compressor reader, including the nodes and pipelines files of a network named after compressors such as `examples/minimal_network_with_compressor`. The reader printed the error and returned no compressors, and whether the network kept its compressors depended on the order in which the file system listed the files. `read_compressors` now raises `ValueError` with the file and line for a missing column, an unknown node, a duplicate ID, a non-numeric value, a non-integer node or compressor ID (`2.9` was truncated to node 2; `2.0` is accepted), a ratio that is not a positive number (including an explicit `NaN`), an efficiency outside (0, 1] or an unknown thermodynamic process; an empty cell still takes the default, where it printed the error and returned the compressors read before it. Linear resistance files (`..._linearR.csv`) were read but never passed to the network; they are now.
- Excel exports named two worksheets beyond Excel's 31-character limit: "Pipeline Batch Hydrogen Fraction" (32) and "Pipeline Outflow Hydrogen Fraction" (34). openpyxl only warned, and Excel may report the workbook as damaged; with XlsxWriter installed, the export failed with `InvalidWorksheetName`. These worksheets are now "Pipeline Batch H2 Fraction" and "Pipeline Outflow H2 Fraction", in `run_time_series`, `save_time_series_results_to_file` and `save_to_excel`. Result keys, CSV file names and other formats are unchanged.
- With NumPy 2, CSV and Excel exports of `pipeline_batch_locations` and `pipeline_batch_hydrogen_fraction` wrote cells such as `[np.float64(42.39)]`, because NumPy 2 includes the type in the scalar repr (NEP 51). The cells now hold plain lists such as `[42.39]`, as with NumPy 1, and float32 values keep their short form (`0.1`, not `0.10000000149011612`). In-memory results and NPZ/Parquet output are unchanged.
- CARTO tiles failed with xyzservices 2026.9 and later, which define CARTO providers as `...png?key={apikey}` with the placeholder "<insert your API key here>": the placeholder was taken for an existing key, so `CARTO_API_KEY` was never added, tile requests failed and the plot fell back to Natural Earth, and a missing key raised no `CartoKeyError`. The key now replaces the placeholder; a provider whose `apikey` is filled (`providers.CartoDB.Positron(apikey=...)`) keeps it.
- A fresh install with NumPy 1 could not import pyarrow: pyarrow 26 and later need NumPy 2 at import time (without declaring it), so Parquet input and output failed with `ImportError: pyarrow requires NumPy 2.0 or newer`. pyarrow is limited to `<26` so that installations with NumPy 1, which GasNetSim still supports, keep working.
- `plot_network_pipeline_flow_results(backend="cartopy")` with a `cartopy_projection` other than PlateCarree did not draw the pipelines: their longitude/latitude coordinates were read as projection coordinates. With projected input coordinates (`crs` other than 4326) it failed (`Axis limits cannot be NaN or Inf`); they are now converted to longitude/latitude.
- `run_time_series` ignored the profile of a node with an integer ID when the profile column was labelled with the string of that ID, as pandas reads CSV headers, and kept the node's initial demand without warning in every step. A column whose label is the string of an integer node ID now supplies that node; an exact match takes priority, and two columns for one node raise `ValueError` before solving.
- The manual recording helpers `save_time_series_results` and `save_failed_time_step` did not record component IDs or convergence flags, so `save_time_series_results_to_file` labelled the columns of sparse or unsorted networks by position and marked failed steps as converged. They now add `node_ids`, `pipeline_ids` and `converged` to the result dictionary, and raise `ValueError` if the network's IDs change between steps or the recorded lists differ in length. Passing `results.keys()` as the keys to save still works.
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
- `run_time_series` records a time step as failed (NaN, `converged` False) on `RuntimeError` (not converged), `ValueError` (flow-direction cycle, gas state outside the EOS domain, singular Jacobian) and `ArithmeticError`; `ValueError` and `ArithmeticError` previously stopped the whole run. `TypeError` is no longer caught: it was, because the numba GERG-2008 code raised it for negative pressures, and it hid programming errors as NaN rows. Like `KeyError` and `AttributeError` it now stops the run. The error log no longer keeps a copy of the network per failed step.
- `run_time_series` checks the simulation options (tracking method, formulation, coupling strategy, batch outflow, profile type, unknown keywords) before the first step and raises; an invalid option was recorded as a failed result row for every step. Only the solve is treated as a step failure: an error while recording or writing results (e.g. a chunk file) now stops the run, where it was recorded as a failed step after the step's row had been kept, giving two rows for one time step. The option checks are shared with `Network.simulation` (`check_simulation_options`), which now also rejects `coupling_max_iter < 1` for the staggered strategy; an explicit `formulation="pressure_flow"` the network or options exclude (non-pipeline connections, CUDA, sparse matrix) raises `NotImplementedError` before the first time step.
- `run_time_series` holds the quantity of the profile at each profiled node: with `profile_type="energy"` the node's energy demand is met with the gas it receives. Nodes read from file are volumetric, and an energy profile was converted to a volume once with the gas present before the solve and held, so a node reached by hydrogen received less energy (73 % of the request at a node with 40 % hydrogen in `examples/Irish13_h2_injections`).
- `calculate_gas_mixture` raises `GasStateError` (a `ValueError`, `GasNetSim.utils.exception`) unless pressure and temperature are finite and positive. A negative pressure returned Z = 1 and density 0, NaN propagated into all properties, and zero pressure divided by zero. A missing pressure or temperature (`None`) raises `TypeError`.
- Results no longer depend on the order in which nodes are given. The simulation numbers nodes by sorted ID, but vectors over nodes were built in the dictionary's insertion order: a network whose nodes were not in ascending ID order either did not converge or, with equal demands, converged with node data exchanged (temperatures swapped, a pressure off by 1.4 kPa on a 20 km chain). `Network` now stores nodes, pipelines and the other component dictionaries in ascending ID order.
- The zero-flow smoothing of the pipe law, Q = c d / (d^2 + delta^2)^(1/4), scales with the pressure level: delta = `ZERO_FLOW_SMOOTHING_RELATIVE` (1e-9) times the square of the largest reference pressure (`Network.apply_zero_flow_smoothing`, fixed during a solve). The fixed delta = 1e9 Pa^2 corresponded to about 70 Pa at 70 bar but 5 kPa at 1 bar: measured against the exact law, a 25 mbar meshed grid violated its nodal balance by 66 % of its total demand, a 4 bar grid by 4.6 %, a meshed 70 bar grid by 0.3 %, Irish13 by 0.01 %. All are now within the solver tolerance.
- A gas mixture keeps its reference conditions when recalculated (`update_gas_mixture`, `Node.update_gas_mixture`, `Network.update_node_parameters`): `GasMixture` records `T_ref_dens_degreeC`, `T_ref_comb_degreeC` and `p_ref_dens_Pa` (`reference_conditions()`). Recalculation used the defaults, so a mixture calculated at 15 degC changed its standard density and per-sm3 heating values by 5.5 %, and changing the global standard pressure to 1 bar changed existing mixtures by 1.3 % when they were refreshed.
- `GasMixture.WI_J_per_sm3`, the superior Wobbe index (HHV_J_per_sm3 / sqrt(SG)): the result key `nodal_WI_MJ_per_sm3` raised `AttributeError`.
- Time-series results carry the node and pipeline IDs: `results["node_ids"]` and `results["pipeline_ids"]` give the column order, files name their columns `node_<ID>` / `pipeline_<ID>`, and npz files store the ID arrays. Columns were numbered 1..n in iteration order, so with sparse IDs (1, 3, 5, 10) node 10 was written as `node_4`.
- `specific_gas_constant` / `R_specific` is in J/(kg K); it was 1000 times too small (J/(g K)), as GERG-2008 molar masses are in g/mol.
- The pipe outlet temperature follows dT/dx = -beta (T - Ts) - gamma T, with gamma of the sign of the Joule-Thomson coefficient; it used beta - gamma, which reversed the Joule-Thomson effect. For gases that warm on expansion (hydrogen at ambient temperature) beta + gamma can be zero or negative; the outlet temperature is now continuous there, and the steady-state temperature raises `ValueError` where none exists.
- Restore simulations after the `GasMixture` restructuring: `Network` and `PressureProblem` called the removed `convert_eos_composition_to_dictionary()` / `update_gas_mixture()` methods (module functions `sync_composition_from_eos()` and `update_gas_mixture()` instead).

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
- With `batch_outflow="time_averaged"`, the gas delivered during a step after
  a flow reversal is computed from the batch state re-expressed for the new
  direction, so it is the gas at the physical discharge end. The per-end
  boundary compositions (`Pipeline._boundary_outflow_compositions`) are
  replaced by the stored gas ahead of the front and `Pipeline.batch_direction`.
- Composition tracking with flow loops. When flow directions formed a cycle,
  the tracker raised `FlowCycleError` on a first evaluation, and otherwise
  kept the node order of an earlier iterate, which could leave out a pipe
  whose flow had restarted and silently return compositions that ignore it
  (Codex's four-node loop: 100 % instead of 50 % hydrogen). The tracker now
  solves the mixing equations directly: each connection delivers
  `A + w * x_upstream` (batch pipes: start-of-step inventory plus the share of
  gas entering and leaving within the step), and the node compositions are
  solved per strongly connected component of the connections with `w > 0`.
  A hydraulic loop is a simultaneous system only where gas circulates within
  the step. Gas circulating without any feed keeps its start-of-step gas
  (its equations leave the composition open; round-off can hide the
  singularity from the linear solver, which returned zero compositions), and
  a solution that is not a valid mixture raises `ValueError`. Results without
  loops are unchanged (German network, 6 h: H2 within 5e-11); a step costs
  about 10 % more time.
- Idle dead ends (junctions without demand or supply at the end of a pipe,
  and branches of them) are taken out of the Newton system of the pressure
  formulation: their pipe flows are set to zero and their pressures follow
  from the neighbour's through the pipe law at zero flow (hydrostatic on
  inclined pipes). The Jacobian is the Schur complement, i.e. the exact
  derivative with the dead ends' balances satisfied. Solved as unknowns,
  round-off flows of either sign switched the gas at an inclined dead end
  and with it the elevation term; a four-node case with methane in an uphill
  dead end did not converge in 300 iterations and now converges. The
  pressure-flow formulation keeps them.
- Known limitation: in a chain of pipes, the gas a pipe discharges by the end
  of a step is admitted to the next pipe as if it had entered over the whole
  step. A composition change can therefore cross several pipes that are short
  compared with the distance travelled per step too early (previously, each
  pipe delayed it by one step). For eight 100 m pipes and 150 m per step, a
  one-step hydrogen pulse reaches the end in step 0 instead of step 5. With
  `batch_outflow="time_averaged"` the centre of such a pulse arrives on time,
  but it is spread over about one more step per pipe, which moves threshold
  crossings earlier and lowers peaks (same example: first step above 1 % H2
  is 2 instead of 5, peak 27 % instead of 67 %).

### Upgrading
- Excel workbooks name the pipeline hydrogen-fraction worksheets "Pipeline Batch H2 Fraction" and "Pipeline Outflow H2 Fraction"; read them with these names (`pd.read_excel(path, sheet_name=...)`).
- Batch-tracking results change (arrival times, threshold crossings, retained inventory). Code calling `batch_tracking()` directly must keep the returned gas ahead of the front and pass the last nonzero storage direction as `previous_direction`; snapshots of the batch state are made with `snapshot_batch_state()`.
- Results of earlier versions are not reproduced by any option: standard conditions, compressibility, Reynolds number, viscosity, composition tracking, the zero-flow smoothing, `R_specific` and the pipe outlet temperature changed (see *Fixed*).
- `network.nodes` (and the component dictionaries) are in ascending ID order, whatever order they were given in.
- Result columns are labelled with IDs (`node_<ID>`, `pipeline_<ID>`); networks with IDs 1..n keep their labels. Use `results["node_ids"]` / `results["pipeline_ids"]` to map array columns to components.
- `ZERO_FLOW_SMOOTHING_PA2` is replaced by `ZERO_FLOW_SMOOTHING_RELATIVE`; a pipe's delta is `pipe.zero_flow_smoothing()`.
- Time series with `profile_type="energy"` now meet the energy demands where the gas composition changes; volumetric flows, pressures and compositions change accordingly. `run_time_series` sets each profiled node's `flow_type` to the profile type.
- Code that relied on `run_time_series` turning a `TypeError` into a failed step now stops; an EOS evaluation outside its domain raises `GasStateError` (a `ValueError`), which still fails only that step.
- Downstream code that patched `GasMixture.convert_eos_composition_to_dictionary` / `update_gas_mixture` back in can drop the patch.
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
