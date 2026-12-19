"""Reading a network folder and its compressor file."""
import shutil
from pathlib import Path

import pytest

import GasNetSim as gns
from GasNetSim.components.utils.create_network import (
    folder_file_component,
    read_compressors,
    read_nodes,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
MINIMAL_COMPRESSOR = EXAMPLES / "minimal_network_with_compressor"
NODES_FILE = MINIMAL_COMPRESSOR / "minimal_network_with_compressor_nodes.csv"
HEADER = "compressor_index;inlet;outlet;compression_ratio;efficiency;thermodynamic_process"


@pytest.mark.parametrize("stem, component", [
    ("minimal_network_with_compressor_nodes", "nodes"),
    ("minimal_network_with_compressor_pipelines", "pipelines"),
    ("minimal_network_with_compressor_compressors", "compressors"),
    ("Irish13_h2_injection_shortpipes", "shortpipes"),
    ("German_resistance", "resistances"),
    ("net_linearR", "linear_resistances"),
    ("net_linear_resistances", "linear_resistances"),
    ("1nodes", "nodes"),
    ("pipelines", "pipelines"),
    ("profiles", None),
])
def test_file_component_comes_from_the_name_ending(stem, component):
    assert folder_file_component(stem) == component


def test_ambiguous_file_name_is_refused():
    with pytest.raises(ValueError, match="Cannot tell"):
        folder_file_component("nodes_and_pipelines_2024")


def test_folder_named_after_a_component(tmp_path):
    # Every file of this example contains "compressor"; the nodes file was
    # also handed to read_compressors, which failed and, depending on the
    # order of the files, left the network without compressors.
    folder = tmp_path / "minimal_network_with_compressor"
    shutil.copytree(MINIMAL_COMPRESSOR, folder)
    network = gns.create_network_from_folder(folder)
    assert sorted(network.compressors) == [1]
    assert len(network.nodes) == 4 and len(network.pipelines) == 3


def test_two_files_for_one_component_are_refused(tmp_path):
    folder = tmp_path / "net"
    shutil.copytree(MINIMAL_COMPRESSOR, folder)
    shutil.copy(NODES_FILE, folder / "copy_nodes.csv")
    with pytest.raises(ValueError, match="look like the nodes file"):
        gns.create_network_from_folder(folder)


def test_linear_resistances_are_read_from_a_folder(tmp_path):
    folder = tmp_path / "net"
    shutil.copytree(MINIMAL_COMPRESSOR, folder)
    (folder / "net_linearR.csv").write_text(
        "linear_resistance_index;inlet_index;outlet_index;linear_resistance\n7;2;4;1000\n"
    )
    network = gns.create_network_from_folder(folder)
    assert list(network.linear_resistances) == [7]


def write_compressors(tmp_path, *rows, header=HEADER):
    path = tmp_path / "compressors.csv"
    path.write_text("\n".join((header,) + rows) + "\n")
    return path


@pytest.fixture
def nodes():
    return read_nodes(NODES_FILE)


def test_valid_compressor_file(tmp_path, nodes):
    path = write_compressors(tmp_path, "1;2;3;1.3;0.8;isothermal", "5;3;4;;;")
    compressors = read_compressors(path, nodes)
    assert compressors[1].compression_ratio == 1.3
    assert compressors[1].efficiency == 0.8
    assert compressors[5].compression_ratio == 1.1  # defaults for empty cells
    assert compressors[5].efficiency == 0.85


def test_optional_columns_may_be_absent(tmp_path, nodes):
    path = write_compressors(tmp_path, "1;2;3", header="compressor_index;inlet;outlet")
    assert read_compressors(path, nodes)[1].compression_ratio == 1.1


@pytest.mark.parametrize("rows, header, message", [
    (("1;2;3",), "compressor_index;inlet", r"lacks the column\(s\) \['outlet'\]"),
    (("1;2;99;1.2;0.85;isentropic",), HEADER, "outlet node 99 is not in the nodes file"),
    (("1;2;3;1.2;0.85;isentropic", "1;3;4;1.2;0.85;isentropic"), HEADER, "defined twice"),
    (("1;2;3;-1;0.85;isentropic",), HEADER, "must be a positive number"),
    (("1;2;3;fast;0.85;isentropic",), HEADER, "line 2"),
    (("1;2;3;1.2;0.85;adiabatic",), HEADER, "Compressor 1 in .*line 2"),
])
def test_invalid_compressor_file_is_refused(tmp_path, nodes, rows, header, message):
    path = write_compressors(tmp_path, *rows, header=header)
    with pytest.raises(ValueError, match=message):
        read_compressors(path, nodes)


@pytest.mark.parametrize("row", [
    "1;2.9;3;1.2;0.85;isentropic",
    "1;2;3.1;1.2;0.85;isentropic",
    "1.5;2;3;1.2;0.85;isentropic",
    "1;2;3;NaN;0.85;isentropic",
    "1;2;3;1.2;0;isentropic",
    "1;2;3;1.2;1.1;isentropic",
    "1;2;3;1.2;inf;isentropic",
    "1;2;3;1.2;NaN;isentropic",
])
def test_invalid_numeric_compressor_fields(tmp_path, nodes, row):
    with pytest.raises(ValueError, match=r"compressors\.csv, line 2"):
        read_compressors(write_compressors(tmp_path, row), nodes)


def test_integral_decimal_ids_and_blank_defaults(tmp_path, nodes):
    path = write_compressors(tmp_path, "1.0;2.0;3.0;;;")
    c = read_compressors(path, nodes)[1]
    assert (c.inlet_index, c.outlet_index) == (2, 3)
    assert (c.compression_ratio, c.efficiency) == (1.1, 0.85)
