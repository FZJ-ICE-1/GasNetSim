#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2025.
#     Developed by Yifei Lu
#     Last change on 1/5/25, 11:15 PM
#     Last change by yifei
#    *****************************************************************************
import numpy as np
import pandas as pd
from pathlib import Path
import logging
import copy
import inspect
import os
from tqdm import tqdm
from typing import Dict, List

from ..components.network import Network, check_simulation_options
from .results import (
    ResultRecorder,
    check_result_configuration,
    component_ids,
    extract_step,
    failed_step,
    steps_per_chunk,
    write_results,
)
from ..components.utils.utils import plot_network_demand_distribution
from ..components.utils.cuda_support import *

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.WARNING)

VALID_RESULT_KEYS = [
    "nodal_pressure",
    "nodal_gas_composition",
    "nodal_HHV_MJ_per_sm3",
    "nodal_WI_MJ_per_sm3",
    "nodal_volume_flow_sm3_per_s",
    "nodal_energy_flow_MW",
    "pipeline_flowrate",
    "pipeline_batch_locations",
    "pipeline_batch_hydrogen_fraction",
    "pipeline_outflow_hydrogen_fraction",
    "nodal_hydrogen_fraction",
]


# Exceptions that end one time step without a solution: non-convergence
# (RuntimeError), a flow-direction cycle or a gas state outside the EOS domain,
# e.g. an iterate with negative pressure (ValueError, including GasStateError
# and numpy's LinAlgError for a singular Jacobian), and arithmetic failures
# (ArithmeticError). The step is stored as NaN and the run continues. Anything
# else, e.g. TypeError, KeyError or AttributeError, is a programming or input
# error and stops the run. (TypeError was caught because the EOS raised it for
# negative pressures; calculate_gas_mixture now raises GasStateError.)
STEP_FAILURE_ERRORS = (RuntimeError, ValueError, ArithmeticError)


def read_profiles(file_path, sep=";"):
    """
    Read profiles from a CSV file and handle potential issues like index columns or non-integer column names.
    :param file_path: Path to the CSV file.
    :param sep: Separator used in the CSV file (default is ';').
    :return: DataFrame with profile data.
    """
    try:
        profiles = pd.read_csv(Path(file_path), sep=sep)

        # Handle potential index column (e.g., "Unnamed: 0")
        if "Unnamed: 0" in profiles.columns:
            profiles = profiles.set_index("Unnamed: 0")

        # Convert non-time column names to integers, if possible
        profiles.columns = [
            int(col) if col != "time" else col for col in profiles.columns
        ]

        logger.info(f"Successfully read profiles from {file_path}.")
        return profiles

    except FileNotFoundError:
        raise FileNotFoundError(f"The file at '{file_path}' was not found.")
    except pd.errors.EmptyDataError:
        raise ValueError(f"The file at '{file_path}' contains no data.")
    except pd.errors.ParserError as e:
        raise ValueError(f"Failed to parse the CSV file at '{file_path}': {str(e)}")
    except ValueError as e:
        raise ValueError(f"Column name conversion failed: {str(e)}")


def print_progress_bar(
        iteration, total, prefix="", suffix="", decimals=1, length=100, fill="█"
):
    """
    Call in a loop to create terminal progress bar.
    the code is mentioned in : https://stackoverflow.com/questions/3173320/text-progress-bar-in-the-console
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + "-" * (length - filled_length)
    # logger.info('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix))
    print("\r%s |%s| %s%% %s" % (prefix, bar, percent, suffix), end="")
    # Print New Line on Complete
    if iteration == total:
        print("\n")


def check_profiles(profiles):
    """
    Validate and preprocess the profiles DataFrame.
    :param profiles: DataFrame containing profile data.
    :return: Processed profiles DataFrame.
    """
    if "time" in profiles.columns:
        # Handle 'time' column if present
        if profiles["time"].dtype == int:
            # Convert integer-based time to datetime
            profiles["time"] = pd.to_datetime(
                profiles["time"], unit="s", origin=pd.Timestamp("1970-01-01")
            )
            logger.info("Converted integer 'time' column to datetime format.")
        elif pd.api.types.is_datetime64_any_dtype(profiles["time"]):
            logger.info("Time column is already in datetime format.")
        else:
            raise ValueError("The 'time' column must be either integer or datetime.")

        # Set 'time' as the index for time-based operations
        profiles = profiles.set_index("time")
        logger.info("Set 'time' column as index.")
    else:
        logger.info("'time' column is not present. Proceeding without time index.")

    return profiles


def run_snapshot(
        network,
        tol=0.01,
        max_iter=100,
        use_cuda=False,
        tracking_method="simple_mixing",
        time_step=3600,
        underrelaxation_factor=2.0,
        **simulation_kwargs,
):
    # plot_network_demand_distribution(network)
    if use_cuda:
        is_cuda_available()
    network = network.simulation(
        tol=tol,
        max_iter=max_iter,
        use_cuda=use_cuda,
        tracking_method=tracking_method,
        time_step=time_step,
        underrelaxation_factor=underrelaxation_factor,
        **simulation_kwargs,
    )
    return network


def check_time_series_options(network, **simulation_options):
    """Raise for options Network.simulation would reject on every step:
    TypeError for an unknown keyword, ValueError for an invalid option value,
    NotImplementedError for a formulation the network or options exclude."""
    from .formulations.pressure_flow_problem import PressureFlowProblem

    try:
        inspect.signature(Network.simulation).bind(None, **simulation_options)
    except TypeError as e:
        raise TypeError(f"Invalid simulation option: {e}") from None
    check_simulation_options(**{
        key: simulation_options[key]
        for key in ("tracking_method", "coupling_strategy", "formulation",
                    "batch_outflow", "problem", "coupling_max_iter")
        if key in simulation_options
    })
    if (simulation_options.get("formulation") == "pressure_flow"
            and simulation_options.get("problem") is None):
        reason = PressureFlowProblem.unsupported_reason(
            network,
            simulation_options.get("use_cuda", False),
            simulation_options.get("sparse_matrix", False),
        )
        if reason:
            raise NotImplementedError(reason)


def not_converged(time_step, ts_variables):
    logger.error(f"CalculationNotConverged at time step {time_step}.")
    if not ts_variables["continue_on_divergence"]:
        raise ts_variables["errors"][0]


def update_network_topology(network):
    full_network = copy.deepcopy(network)  # make a copy of the fully connected network
    network_nodes = full_network.nodes
    network_pipes = full_network.pipelines
    network_resistances = full_network.resistances

    # Check which nodes need to be removed
    removed_nodes = dict()
    remaining_nodes = dict()
    for i, node in list(network_nodes.items()):
        if node.flow == 0:
            removed_nodes[i] = node
        else:
            remaining_nodes[i - len(removed_nodes)] = node

    # Check which pipelines need to be removed
    removed_pipes = dict()
    remaining_pipes = dict()
    for i, pipe in list(network_resistances.items()):
        if (pipe.inlet_index in removed_nodes.keys()) or (
                pipe.outlet_index in removed_nodes.keys()
        ):
            pipe.valve = 1
        else:
            pipe.valve = 0
        if pipe.valve == 1:
            removed_pipes[i] = pipe
        else:
            pipe.inlet_index = list(remaining_nodes.keys())[
                list(remaining_nodes.values()).index(pipe.inlet)
            ]
            pipe.outlet_index = list(remaining_nodes.keys())[
                list(remaining_nodes.values()).index(pipe.outlet)
            ]
            remaining_pipes[i - len(removed_pipes)] = pipe

    return Network(nodes=remaining_nodes, pipelines=None, resistances=remaining_pipes)


def run_time_series(
        network,
        profiles,
        sep=";",
        profile_type="energy",
        tolerance=0.01,
        max_iter=100,
        time_step=3600,  # 1 hour
        tracking_method="simple_mixing",
        underrelaxation_factor=2.0,
        save_to_file=True,
        output_format="excel",
        output_filename="time_series_results",
        results_to_save=["nodal_pressure", "pipeline_flowrate", "nodal_gas_composition"],
        use_cuda=False,
        log_errors=True,
        chunk=None,
        composition_dtype=np.float32,
        memory_warning_gb=2.0,
        **simulation_kwargs,
):
    """
    Run time series simulation for the network and save results in specified format.

    Results are numpy arrays (compositions in ``composition_dtype``, stored as
    step x node x GERG-2008 component; see GasNetSim.simulation.results).

    :param output_format: "excel", "csv", "json", "hdf5", "npz" or "parquet".
    :param chunk: None keeps all steps in memory and writes once at the end; an
        integer number of steps, or "day", "week" or "month", writes a part file
        after each chunk and frees its memory (requires save_to_file).
    :param composition_dtype: dtype of compositions and hydrogen fractions.
    :param memory_warning_gb: warn if the results held in memory would exceed this.
    :param log_errors: If True, collect failed time steps in the error log.
    :return: dict with the result arrays (without chunking), "converged" flags per
        step, "time_steps", "components" (if compositions are saved) and "files".
    """
    # Validate results_to_save before running the simulation
    validate_results_to_save(results_to_save)

    # Ensure profiles are not empty
    if profiles.empty:
        raise ValueError("Profiles data is empty. Please provide valid profile data.")
    if profile_type not in ("volumetric", "energy"):
        raise ValueError(f"Unknown profile type {profile_type}!")
    # pandas reads CSV headers as strings. Give exact IDs priority and
    # accept the canonical string spelling of an integer ID as a fallback.
    csv_ids = {str(i): i for i in network.nodes if isinstance(i, (int, np.integer))}
    columns = [c if c in network.nodes else csv_ids.get(c, c) for c in profiles.columns]
    seen = set()
    for col in columns:
        if col in network.nodes and col in seen:
            raise ValueError(f"Multiple profile columns for node {col!r}.")
        seen.add(col)
    profiles = profiles.set_axis(columns, axis="columns")

    # Configuration errors are raised here, not recorded as failed time steps.
    check_time_series_options(
        network,
        tol=tolerance, max_iter=max_iter, use_cuda=use_cuda,
        tracking_method=tracking_method, time_step=time_step,
        underrelaxation_factor=underrelaxation_factor, **simulation_kwargs,
    )

    # Initialize
    full_network = copy.deepcopy(network)
    chunk_steps = steps_per_chunk(chunk, time_step)
    check_result_configuration(
        full_network, results_to_save, len(profiles.index), output_format, save_to_file,
        chunk_steps, composition_dtype=composition_dtype, memory_warning_gb=memory_warning_gb,
    )
    recorder = ResultRecorder(
        full_network, results_to_save, profiles.index, output_format=output_format,
        output_filename=output_filename, save_to_file=save_to_file,
        chunk_steps=chunk_steps, composition_dtype=composition_dtype,
    )

    # # Read profiles
    # if file is not None:
    #     profiles = read_profiles(file, sep=sep)
    #     time_steps = profiles.index
    # else:
    #     time_steps = range(5)  # Test with 5 fictitious time steps
    time_steps = profiles.index

    # Log errors
    error_log = []

    pressure_prev = None

    full_network = copy.deepcopy(network)  # first time step

    # full_network always holds the last *converged* state. Each time step is
    # solved on a copy, because a failed solve leaves its network in a partial
    # state; that copy is accepted only on success. Failed steps are written as
    # NaN rows and flagged in results["converged"], so they can never be read
    # as results, and the next step warm-starts from the last good state.

    for t in tqdm(time_steps):
        work = copy.deepcopy(full_network)
        work.pressure_prev = pressure_prev  # Nodal pressure values at previous time step

        if pressure_prev is None:
            work.run_initialization = True
        else:
            work.run_initialization = False
            work.assign_pressure_values(pressure_prev)

        for i in work.nodes.keys():
            if i in work.reference_nodes:
                work.nodes[i].volumetric_flow = None
                work.nodes[i].energy_flow = None
            elif i in profiles.columns:  # Only apply profiles to nodes that have profile data
                # The profile's quantity is the one held during the solve: an
                # energy demand is re-converted with the gas the node receives.
                work.nodes[i].flow_type = profile_type
                if profile_type == "volumetric":
                    work.nodes[i].volumetric_flow = profiles.loc[t][i]
                    work.nodes[i].convert_volumetric_to_energy_flow()
                elif profile_type == "energy":
                    work.nodes[i].energy_flow = profiles.loc[t][i]
                    work.nodes[i].convert_energy_to_volumetric_flow()
                else:
                    raise ValueError(f"Unknown profile type {profile_type}!")
            # If node is not a reference node and has no profile data, keep existing flow values
        # Only the solve is guarded: an error while recording or writing
        # results is not a failed step and propagates, so that every time
        # step gets exactly one result row.
        try:
            solved = run_snapshot(
                network=work,
                tracking_method=tracking_method,
                tol=tolerance,
                max_iter=max_iter,
                time_step=time_step,
                underrelaxation_factor=underrelaxation_factor,
                use_cuda=use_cuda,
                **simulation_kwargs,
            )
        except STEP_FAILURE_ERRORS as e:
            logger.error("Time step %s failed: %s: %s", t, type(e).__name__, e)
            if log_errors:
                # Only what the log file needs; keeping a copy of the failed
                # network per step would hold a full network per failure.
                error_log.append((t, type(e).__name__, str(e)))
            recorder.record_failed(t)
            continue
        full_network = solved
        pressure_prev = full_network.save_pressure_values()
        recorder.record(full_network, t)

    results = recorder.finish()

    if log_errors and error_log:
        error_log_filename = f"{output_filename}_error_log.txt"
        with open(error_log_filename, "w") as f:
            f.write(f"Error Log - {len(error_log)} errors occurred\n")
            f.write("=" * 80 + "\n\n")
            for idx, (step, error_type, message) in enumerate(error_log, 1):
                f.write(f"Error {idx}:\n")
                f.write(f"  Exception: {error_type}: {message}\n")
                f.write(f"  Time step: {step}\n")
                f.write("-" * 80 + "\n")
        print(f"Error log saved to {error_log_filename}")

    return results


def validate_results_to_save(results_to_save):
    """
    Validate the keys in results_to_save against VALID_RESULT_KEYS.
    :param results_to_save: List of result keys to save.
    :raises ValueError: If any key in results_to_save is invalid.
    """
    unrecognized_keys = [key for key in results_to_save if key not in VALID_RESULT_KEYS]
    if unrecognized_keys:
        raise ValueError(
            f"Unrecognized keys in results_to_save: {unrecognized_keys}. "
            f"Allowed keys are: {VALID_RESULT_KEYS}"
        )


def _append_result_step(network, results, results_to_save, *, converged):
    """Keep the per-step helpers aligned with ResultRecorder's ID and status metadata."""
    # Callers may pass results.keys(), a live view that includes our
    # metadata from the second step onward.
    metadata = {"node_ids", "pipeline_ids", "converged"}
    keys = [k for k in results_to_save if k not in metadata or k not in results]
    validate_results_to_save(keys)
    node_ids, pipeline_ids = component_ids(network)
    for name, ids in (("node_ids", node_ids), ("pipeline_ids", pipeline_ids)):
        if name in results and list(results[name]) != ids:
            raise ValueError(f"{name} changed while recording time-series results.")

    # Old callers may already have successful rows without explicit flags.
    count = len(results[keys[0]]) if keys else len(results.get("converged", []))
    if any(len(results[key]) != count for key in keys):
        raise ValueError("Inconsistent row counts in time-series results.")
    if "converged" in results and len(results["converged"]) != count:
        raise ValueError("Expected one convergence flag per recorded time step.")

    extract = extract_step if converged else failed_step
    row = {key: extract(network, key) for key in keys}
    results.setdefault("node_ids", node_ids)
    results.setdefault("pipeline_ids", pipeline_ids)
    if "converged" not in results:
        results["converged"] = [True] * count
    for key, values in row.items():
        results[key].append(values)
    results["converged"].append(converged)
    return results


def save_failed_time_step(network, results, results_to_save):
    """Append placeholders, component IDs and a False convergence flag."""
    return _append_result_step(network, results, results_to_save, converged=False)


def save_time_series_results(network, results, results_to_save):
    """Append one successful step and maintain node_ids, pipeline_ids and converged.

    The result dictionary also holds metadata alongside the lists of values.
    """
    return _append_result_step(network, results, results_to_save, converged=True)


def save_time_series_results_to_file(
        results: Dict[str, List],
        time_steps: List[int],
        output_format: str = "excel",
        output_filename: str = "time_series_results",
):
    """
    Write results (lists or arrays per key) to a file in the specified format.
    :param output_format: "excel", "csv", "json", "hdf5", "npz" or "parquet".
    """
    data = {k: v for k, v in results.items() if k in VALID_RESULT_KEYS}
    converged = results.get("converged", [True] * len(time_steps))
    return write_results(data, time_steps, converged, output_format, output_filename,
                         results.get("node_ids"), results.get("pipeline_ids"))


def save_to_excel(dataframes: Dict[str, pd.DataFrame], output_filename: str):
    with pd.ExcelWriter(f"{output_filename}.xlsx") as writer:
        for sheet_name, df in dataframes.items():
            df.to_excel(writer, sheet_name=sheet_name)
    print(f"Results saved to {output_filename}.xlsx")


def save_to_csv(dataframes: Dict[str, pd.DataFrame], output_filename: str):
    for sheet_name, df in dataframes.items():
        df.to_csv(os.path.join(output_filename, f"{sheet_name}.csv"))
    print(f"Results saved to directory: {output_filename}")


def save_to_hdf5(dataframes: Dict[str, pd.DataFrame], output_filename: str):
    with pd.HDFStore(f"{output_filename}.h5") as store:
        for sheet_name, df in dataframes.items():
            store.put(sheet_name, df, format="table")
    print(f"Results saved to {output_filename}.h5")


def save_to_json(dataframes: Dict[str, pd.DataFrame], output_filename: str):
    for sheet_name, df in dataframes.items():
        df.to_json(os.path.join(output_filename, f"{sheet_name}.json"), orient="split")
    print(f"Results saved to directory: {output_filename}")
