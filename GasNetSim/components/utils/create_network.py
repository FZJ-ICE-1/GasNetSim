#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 12/19/24, 10:24 AM
#     Last change by yifei
#    *****************************************************************************
from collections import OrderedDict
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
from scipy.constants import atm

from ..network import Network
from ..node import Node
from ..pipeline import Pipeline, Resistance, ShortPipe, LinearResistance
from ..compressor import Compressor
from ..gas_mixture.typical_mixture_composition import COMMON_GAS_COMPOSITIONS
from ...utils.exception import *

AVAILABLE_GAS_NAMES = ", ".join(COMMON_GAS_COMPOSITIONS.keys())

def get_builtin_gas_composition(name):
    if name not in COMMON_GAS_COMPOSITIONS:
        raise ValueError(
            f"The gas mixture '{name}' is not implemented.\n"
            f"Available gas mixtures: {AVAILABLE_GAS_NAMES}\n"
            f"If you want to use a specific gas mixture composition, please assign it as a OrderedDict or implement it separately."
        )
    return COMMON_GAS_COMPOSITIONS[name]


def convert_gas_composition(gas_composition: str) -> OrderedDict:
    try:
        return OrderedDict(eval(gas_composition))
    except (SyntaxError, ValueError):
        raise ValueError(
            f"Invalid gas composition provided: {gas_composition}."
            f"Please provide a valid built-in name or a correctly formatted dictionary string."
        )


def read_nodes(path_to_file: Path, base_composition=None) -> dict[int, Node]:
    """
    Read nodes from a CSV file and create Node objects.

    :param path_to_file: Path to the CSV file containing nodes information.
    :return: A dictionary of node indices to Node objects.
    """
    nodes = {}
    df_node = pd.read_csv(path_to_file, delimiter=";")
    df_node = df_node.replace({np.nan: None})

    if base_composition is None:
        # Infer the default from the first reference node so demand nodes start
        # with gas properties consistent with the actual upstream supply.
        for _, row in df_node.iterrows():
            if (
                row.get("node_type") == "reference"
                and row["gas_composition"] is not None
            ):
                gas_composition_str = row["gas_composition"]
                if "{" not in gas_composition_str and "}" not in gas_composition_str:
                    base_composition = get_builtin_gas_composition(
                        gas_composition_str
                    )
                else:
                    base_composition = convert_gas_composition(gas_composition_str)
                break
        if base_composition is None:
            base_composition = COMMON_GAS_COMPOSITIONS["NATURAL_GAS_gri30"]

    for _, row in df_node.iterrows():
        # Convert gauge pressure to absolute pressure
        gauge_pressure_pa = row["pressure_pa"]
        absolute_pressure_pa = gauge_pressure_pa + atm if gauge_pressure_pa is not None else None

        if row["gas_composition"] is not None:
            gas_composition_str = row["gas_composition"]

            if "{" not in gas_composition_str and "}" not in gas_composition_str:
                # Assume it's a built-in gas composition name
                row["gas_composition"] = get_builtin_gas_composition(gas_composition_str)
            else:
                # Assume it's a string representation of a dictionary of gas composition
                row["gas_composition"] = convert_gas_composition(row["gas_composition"])
        else:
            row["gas_composition"] = base_composition

        nodes[row["node_index"]] = Node(
            node_index=row["node_index"],
            pressure_pa=absolute_pressure_pa,
            volumetric_flow=row["flow_sm3_per_s"],
            energy_flow=row["flow_MW"],
            temperature=row["temperature_k"],
            altitude=row["altitude_m"],
            gas_composition=row["gas_composition"],
            node_type=row["node_type"],
            flow_type=row["flow_type"],
            longitude=row.get("longitude"),
            latitude=row.get("latitude"),
        )
    return nodes


def read_pipelines(
    path_to_file: Path, network_nodes: dict, conversion_factor=1.0
) -> dict:
    """

    :param path_to_file:
    :param network_nodes:
    :return:
    """
    pipelines = dict()
    df_pipe = pd.read_csv(path_to_file, delimiter=";")
    df_pipe = df_pipe.replace({np.nan: None})

    for row_index, row in df_pipe.iterrows():
        friction_method = row.get("friction_method", "chen") or "chen"
        pipelines[row["pipeline_index"]] = Pipeline(
            pipeline_index=row["pipeline_index"],
            inlet=network_nodes[row["inlet_index"]],
            outlet=network_nodes[row["outlet_index"]],
            diameter=row["diameter_m"],
            length=row["length_m"],
            friction_factor_method=friction_method,
            conversion_factor=conversion_factor,
        )
    return pipelines


def read_compressors(path_to_file: Path, network_nodes: dict) -> dict:
    """
    Read compressors from a CSV file and create Compressor objects.

    Required columns: compressor_index, inlet, outlet. Optional columns, with
    the default for a missing column or an empty cell: compression_ratio
    (1.1), efficiency (0.85), thermodynamic_process ("isentropic"), drive
    ("electric"), power_model ("real_gas_exact") and drive_efficiency (none:
    drive input power then cannot be calculated).

    :param path_to_file: Path to the CSV file containing compressor information.
    :param network_nodes: Dictionary of existing network nodes.
    :return: A dictionary of compressor indices to Compressor objects.
    """
    compressors = dict()

    # Preserve IDs exactly and distinguish empty cells from an explicit NaN.
    df_compressors = pd.read_csv(path_to_file, delimiter=";", dtype=str, keep_default_na=False)
    missing = [c for c in ("compressor_index", "inlet", "outlet") if c not in df_compressors.columns]
    if missing:
        raise ValueError(
            f"Compressor file {path_to_file} lacks the column(s) {missing}; "
            f"it has {list(df_compressors.columns)}."
        )

    def value(row, column, default):
        v = row.get(column, "").strip()
        return default if not v else v

    def integer_id(row, column):
        # Accept integer-valued decimal IDs from spreadsheets, never truncate.
        raw = row[column].strip()
        whole, dot, fraction = raw.partition(".")
        if dot and fraction.strip("0"):
            raise ValueError(f"{column} must be an integer, got {raw!r}")
        return int(whole)

    for position, row in df_compressors.iterrows():
        # Line in the file: header is line 1.
        where = f"{path_to_file}, line {position + 2}"
        try:
            compressor_index = integer_id(row, "compressor_index")
            inlet_index = integer_id(row, "inlet")
            outlet_index = integer_id(row, "outlet")
            compression_ratio = float(value(row, "compression_ratio", 1.1))
            efficiency = float(value(row, "efficiency", 0.85))
            thermodynamic_process = value(row, "thermodynamic_process", "isentropic")
            drive = value(row, "drive", "electric")
            power_model = value(row, "power_model", "real_gas_exact")
            drive_efficiency = value(row, "drive_efficiency", None)
            if drive_efficiency is not None:
                drive_efficiency = float(drive_efficiency)
        except (TypeError, ValueError) as e:
            raise ValueError(f"Invalid compressor in {where}: {e}") from e
        for role, node_index in (("inlet", inlet_index), ("outlet", outlet_index)):
            if node_index not in network_nodes:
                raise ValueError(
                    f"Compressor {compressor_index} in {where}: {role} node "
                    f"{node_index} is not in the nodes file."
                )
        if compressor_index in compressors:
            raise ValueError(
                f"Compressor {compressor_index} in {where} is defined twice."
            )
        if not np.isfinite(compression_ratio) or compression_ratio <= 0:
            raise ValueError(
                f"Compressor {compressor_index} in {where}: compression ratio "
                f"{compression_ratio} must be a positive number."
            )

        if not (0 < efficiency <= 1):
            raise ValueError(
                f"Compressor {compressor_index} in {where}: efficiency "
                f"{efficiency} must be in (0, 1]."
            )

        try:
            compressors[compressor_index] = Compressor(
                compressor_index=compressor_index,
                inlet=network_nodes[inlet_index],
                outlet=network_nodes[outlet_index],
                compression_ratio=compression_ratio,
                efficiency=efficiency,
                thermodynamic_process=thermodynamic_process,
                drive=drive,
                power_model=power_model,
                drive_efficiency=drive_efficiency,
            )
        except ValueError as e:
            raise ValueError(f"Compressor {compressor_index} in {where}: {e}") from e

    return compressors


def read_resistances(path_to_file: Path, network_nodes: dict) -> dict:
    """

    :param path_to_file:
    :param network_nodes:
    :return:
    """
    resistances = dict()
    df_resistance = pd.read_csv(path_to_file, delimiter=";")
    df_resistance = df_resistance.replace({np.nan: None})

    for row_index, row in df_resistance.iterrows():
        resistances[row["resistance_index"]] = Resistance(
            inlet=network_nodes[row["inlet_index"]],
            outlet=network_nodes[row["outlet_index"]],
            resistance=row["resistance"],
        )
    return resistances


def read_linear_resistances(path_to_file: Path, network_nodes: dict) -> dict:
    """

    :param path_to_file:
    :param network_nodes:
    :return:
    """
    resistances = dict()
    df_linear_resistance = pd.read_csv(path_to_file, delimiter=";")
    df_linear_resistance = df_linear_resistance.replace({np.nan: None})

    for row_index, row in df_linear_resistance.iterrows():
        resistances[row["linear_resistance_index"]] = LinearResistance(
            inlet=network_nodes[row["inlet_index"]],
            outlet=network_nodes[row["outlet_index"]],
            resistance=row["linear_resistance"],
        )
    return resistances


def read_shortpipes(path_to_file: Path, network_nodes: dict) -> dict:
    """

    :param path_to_file:
    :param network_nodes:
    :return:
    """
    shortpipes = dict()
    df_shortpipes = pd.read_csv(path_to_file, delimiter=";")
    df_shortpipes = df_shortpipes.replace({np.nan: None})

    for row_index, row in df_shortpipes.iterrows():
        shortpipes[row["shortpipe_index"]] = ShortPipe(
            inlet=network_nodes[row["inlet_index"]],
            outlet=network_nodes[row["outlet_index"]],
        )
    return shortpipes


import warnings


def create_network_from_csv(
    path_to_folder: Path,
    conversion_factor=1.0,
    base_composition=None,
    **network_kwargs,
) -> Network:
    """
    Create a Network object from CSV files located in the specified folder.

    :param path_to_folder: Path to the folder containing the CSV files.
    :param conversion_factor: Conversion factor for pipeline data.
    :return: A Network object.
    """
    warnings.warn(
        "create_network_from_csv() is deprecated and will be removed in a future version. "
        "Please use create_network_from_folder() instead.",
        FutureWarning,
        stacklevel=2,
    )
    return create_network_from_folder(
        path_to_folder,
        conversion_factor,
        base_composition,
        **network_kwargs,
    )


# Keywords naming the component in a network folder's CSV file names, e.g.
# "<network>_compressors.csv"; longest first, so that "linear_resistance" is
# found before "resistance".
FOLDER_COMPONENT_KEYWORDS = sorted(
    [
        ("nodes", "node"),
        ("pipelines", "pipeline"),
        ("compressors", "compressor"),
        ("resistances", "resistance"),
        ("linear_resistances", "linear_resistance"),
        ("linear_resistances", "linearr"),
        ("shortpipes", "shortpipe"),
    ],
    key=lambda item: -len(item[1]),
)


def folder_file_component(stem):
    """The network component a CSV file in a network folder holds, or None.

    The name's ending decides ("..._nodes", "..._compressors", also without the
    plural "s" or the underscore), so that the name of the network itself does
    not count: every file of "minimal_network_with_compressor" contains
    "compressor". A name that ends otherwise is matched by the one keyword it
    contains; a name with several is ambiguous.
    """
    name = stem.lower()
    for component, keyword in FOLDER_COMPONENT_KEYWORDS:
        if name.endswith(keyword) or name.endswith(keyword + "s"):
            return component
    found = {component for component, keyword in FOLDER_COMPONENT_KEYWORDS if keyword in name}
    if len(found) > 1:
        raise ValueError(
            f"Cannot tell which component the file {stem!r} holds: its name "
            f"contains the keywords of {sorted(found)}. End the name with one "
            "of them, e.g. '<network>_nodes.csv'."
        )
    return found.pop() if found else None


def folder_component_files(path_to_folder: Path) -> dict:
    """{component: file} for the CSV files in a network folder."""
    files = {}
    for file in sorted(path_to_folder.glob("*.csv")):
        component = folder_file_component(file.stem)
        if component is None:
            continue
        if component in files:
            raise ValueError(
                f"Both {files[component].name} and {file.name} in "
                f"{path_to_folder} look like the {component} file."
            )
        files[component] = file
    return files


def create_network_from_folder(
    path_to_folder: Path,
    conversion_factor=1.0,
    base_composition=None,
    **network_kwargs,
) -> Network:
    """
    Create a Network object from CSV files located in the specified folder.

    :param path_to_folder: Path to the folder containing the CSV files.
    :param conversion_factor: Conversion factor for pipeline data.
    :return: A Network object.
    """
    files = folder_component_files(Path(path_to_folder))
    nodes_file = files.get("nodes")

    if nodes_file is None:
        raise FileNotFoundError("Nodes file is required to create the network.")

    nodes = read_nodes(nodes_file, base_composition=base_composition)

    # Initialize network components
    network_components = {
        "nodes": nodes,
        "pipelines": None,
        "compressors": None,
        "resistances": None,
        "shortpipes": None,
        "linear_resistances": None,
    }

    # Mapping of component names to their corresponding read functions
    read_functions = {
        "pipelines": read_pipelines,
        "compressors": read_compressors,
        "resistances": read_resistances,
        "linear_resistances": read_linear_resistances,
        "shortpipes": read_shortpipes,
    }

    # Read other components if provided
    for component, read_function in read_functions.items():
        file = files.get(component)
        if file is None:
            continue
        if component == "pipelines":
            network_components[component] = read_function(file, nodes, conversion_factor)
        else:
            network_components[component] = read_function(file, nodes)

    # Create and return the Network object
    return Network(
        nodes=network_components["nodes"],
        pipelines=network_components["pipelines"],
        compressors=network_components["compressors"],
        resistances=network_components["resistances"],
        linear_resistances=network_components["linear_resistances"],
        shortpipes=network_components["shortpipes"],
        **network_kwargs,
    )


def create_network_from_files(
    component_files: dict[str, Path],
    conversion_factor=1.0,
    **network_kwargs,
) -> Network:
    """
    Create a Network object from specified component CSV files.

    :param component_files: A dictionary mapping component names (e.g., 'nodes', 'pipelines') to file paths.
    :param conversion_factor: Conversion factor for pipeline data.
    :return: A Network object.
    """
    # Ensure nodes file is provided
    nodes_file = component_files.get("nodes")
    if nodes_file is None:
        raise ValueError("Nodes file is required to create the network.")

    # Read nodes
    nodes = read_nodes(nodes_file)

    # Initialize network components
    network_components = {
        "nodes": nodes,
        "pipelines": None,
        "compressors": None,
        "resistances": None,
        "shortpipes": None,
        "linear_resistances": None,
    }

    # Mapping of component names to their corresponding read functions
    read_functions = {
        "pipelines": read_pipelines,
        "compressors": read_compressors,
        "resistances": read_resistances,
        "linear_resistances": read_linear_resistances,
        "shortpipes": read_shortpipes,
    }

    # Read other components if provided
    for component_name, read_function in read_functions.items():
        if component_name in component_files:
            if component_name == "pipelines":
                network_components[component_name] = read_function(
                    component_files[component_name], nodes, conversion_factor
                )
            else:
                network_components[component_name] = read_function(
                    component_files[component_name], nodes
                )

    # Create and return the Network object
    return Network(
        nodes=network_components["nodes"],
        pipelines=network_components["pipelines"],
        compressors=network_components["compressors"],
        resistances=network_components["resistances"],
        linear_resistances=network_components["linear_resistances"],
        shortpipes=network_components["shortpipes"],
        **network_kwargs,
    )
