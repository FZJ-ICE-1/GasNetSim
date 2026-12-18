"""Recording and writing time-series results.

Results are kept as numpy arrays: nodal and pipeline quantities in float64, gas
compositions and hydrogen fractions in ``composition_dtype`` (float32 by
default; mole fractions need no more). Compositions are stored as
(time step x node x component) arrays in GERG-2008 component order, not as one
dictionary per node and step, which takes about 30 times more memory.

How results are written is configurable:

- ``output_format``: "excel", "csv", "json", "hdf5", "npz" or "parquet";
- ``chunk``: None keeps all steps in memory and writes once at the end; an
  integer number of steps, or "day", "week" or "month", writes a part file after
  every chunk and frees the memory it used. Writing costs well under a
  millisecond per step, so chunking is about memory and crash safety, not speed.

Before a run, ``check_result_configuration`` estimates the size of the results
and warns when the configuration does not fit it (see ResultSizeWarning).
"""

import os
import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from GasNetSim.components.gas_mixture.eos.gerg2008_numba import (
    convert_to_gerg2008_composition,
    gerg_gas_spices,
)

GERG_COMPONENTS = [str(s) for s in gerg_gas_spices]
HYDROGEN_INDEX = GERG_COMPONENTS.index("hydrogen")

NODAL_FLOAT_KEYS = {
    "nodal_pressure",
    "nodal_HHV_MJ_per_sm3",
    "nodal_WI_MJ_per_sm3",
    "nodal_volume_flow_sm3_per_s",
    "nodal_energy_flow_MW",
}
PIPELINE_FLOAT_KEYS = {"pipeline_flowrate"}
# Stored in composition_dtype.
COMPOSITION_KEYS = {
    "nodal_gas_composition",
    "nodal_hydrogen_fraction",
    "pipeline_outflow_hydrogen_fraction",
}
# Per-pipe lists of varying length; kept as Python lists (not arrays).
RAGGED_KEYS = {"pipeline_batch_locations", "pipeline_batch_hydrogen_fraction"}

EXCEL_MAX_ROWS = 1_048_576
EXCEL_MAX_COLUMNS = 16_384
FORMATS = {"excel", "csv", "json", "hdf5", "npz", "parquet"}


class ResultSizeWarning(UserWarning):
    """The chosen result configuration is likely to be slow, large or ineffective."""


# ----------------------------------------------------------------------
# Extraction of one time step
# ----------------------------------------------------------------------

def _gerg_composition(node) -> np.ndarray:
    comp = getattr(node.gas_mixture, "eos_composition", None)
    comp = None if comp is None else np.asarray(comp, dtype=float)
    if comp is None or comp.shape != (len(GERG_COMPONENTS),):
        comp = convert_to_gerg2008_composition(node.gas_mixture.composition)
    return comp


def component_ids(network):
    """Node and pipeline IDs in result-column order (ascending ID)."""
    node_ids = list(network.nodes)
    pipeline_ids = list(network.pipelines) if network.pipelines is not None else []
    return node_ids, pipeline_ids


def _id_array(ids) -> np.ndarray:
    """IDs as a numpy array that np.load reads without pickling."""
    arr = np.asarray(ids)
    return arr if arr.dtype != object else np.asarray([str(i) for i in ids])


def extract_step(network, key: str, composition_dtype=np.float32, node_ids=None, pipeline_ids=None):
    """Values of one result key for the current network state, one column per
    node or pipeline in the order of ``node_ids`` / ``pipeline_ids`` (default:
    component_ids(network))."""
    if node_ids is None or pipeline_ids is None:
        default_nodes, default_pipes = component_ids(network)
        node_ids = default_nodes if node_ids is None else node_ids
        pipeline_ids = default_pipes if pipeline_ids is None else pipeline_ids
    nodes = [network.nodes[i] for i in node_ids]
    pipes = [network.pipelines[i] for i in pipeline_ids]
    if key == "nodal_pressure":
        return np.array([n.pressure for n in nodes], dtype=float)
    if key == "nodal_HHV_MJ_per_sm3":
        return np.array([n.gas_mixture.HHV_J_per_sm3 / 1e6 for n in nodes], dtype=float)
    if key == "nodal_WI_MJ_per_sm3":
        return np.array([n.gas_mixture.WI_J_per_sm3 / 1e6 for n in nodes], dtype=float)
    if key == "nodal_volume_flow_sm3_per_s":
        return np.array([np.nan if n.volumetric_flow is None else n.volumetric_flow for n in nodes], dtype=float)
    if key == "nodal_energy_flow_MW":
        return np.array([np.nan if n.energy_flow is None else n.energy_flow for n in nodes], dtype=float)
    if key == "nodal_gas_composition":
        return np.array([_gerg_composition(n) for n in nodes], dtype=composition_dtype)
    if key == "nodal_hydrogen_fraction":
        return np.array([_gerg_composition(n)[HYDROGEN_INDEX] for n in nodes], dtype=composition_dtype)
    if key == "pipeline_flowrate":
        return np.array([p.flow_rate for p in pipes], dtype=float)
    if key == "pipeline_outflow_hydrogen_fraction":
        return np.array(
            [np.nan if p.outflow_composition is None else p.outflow_composition[HYDROGEN_INDEX] for p in pipes],
            dtype=composition_dtype,
        )
    if key == "pipeline_batch_locations":
        return [list(p.batch_location_history) for p in pipes]
    if key == "pipeline_batch_hydrogen_fraction":
        return [[c[HYDROGEN_INDEX] for c in p.composition_history] for p in pipes]
    raise ValueError(f"Unknown result key {key!r}")


def failed_step(network, key: str, composition_dtype=np.float32):
    """Placeholder for a time step that did not converge (NaN, or None for lists)."""
    n_nodes = len(network.nodes)
    n_pipes = len(network.pipelines) if network.pipelines is not None else 0
    if key in RAGGED_KEYS:
        return [None] * n_pipes
    if key == "nodal_gas_composition":
        return np.full((n_nodes, len(GERG_COMPONENTS)), np.nan, dtype=composition_dtype)
    if key == "nodal_hydrogen_fraction":
        return np.full(n_nodes, np.nan, dtype=composition_dtype)
    if key == "pipeline_outflow_hydrogen_fraction":
        return np.full(n_pipes, np.nan, dtype=composition_dtype)
    return np.full(n_nodes if key.startswith("nodal") else n_pipes, np.nan)


# ----------------------------------------------------------------------
# Size estimate and configuration checks
# ----------------------------------------------------------------------

def estimate_result_size(network, results_to_save, n_steps: int, composition_dtype=np.float32) -> Dict:
    """Bytes per step and in total for each key (ragged batch keys not included)."""
    n_nodes = len(network.nodes)
    n_pipes = len(network.pipelines) if network.pipelines is not None else 0
    item = np.dtype(composition_dtype).itemsize
    per_step = {}
    for key in results_to_save:
        if key in NODAL_FLOAT_KEYS:
            per_step[key] = n_nodes * 8
        elif key in PIPELINE_FLOAT_KEYS:
            per_step[key] = n_pipes * 8
        elif key == "nodal_gas_composition":
            per_step[key] = n_nodes * len(GERG_COMPONENTS) * item
        elif key == "nodal_hydrogen_fraction":
            per_step[key] = n_nodes * item
        elif key == "pipeline_outflow_hydrogen_fraction":
            per_step[key] = n_pipes * item
    columns = {
        key: (n_nodes * len(GERG_COMPONENTS) if key == "nodal_gas_composition"
              else n_nodes if key.startswith("nodal") else n_pipes)
        for key in results_to_save
    }
    return {
        "bytes_per_step": per_step,
        "total_bytes": sum(per_step.values()) * n_steps,
        "columns": columns,
        "unestimated_keys": sorted(set(results_to_save) & RAGGED_KEYS),
    }


def steps_per_chunk(chunk: Union[None, int, str], time_step_seconds: float) -> Optional[int]:
    if chunk is None:
        return None
    if isinstance(chunk, str):
        seconds = {"day": 86400, "week": 7 * 86400, "month": 30 * 86400}.get(chunk)
        if seconds is None:
            raise ValueError(f"Unknown chunk {chunk!r}; use an integer, 'day', 'week' or 'month'.")
        return max(1, int(round(seconds / time_step_seconds)))
    if int(chunk) < 1:
        raise ValueError("chunk must be at least one time step.")
    return int(chunk)


def _gb(n_bytes):
    return n_bytes / 2**30


def check_result_configuration(
    network,
    results_to_save,
    n_steps: int,
    output_format: str,
    save_to_file: bool,
    chunk_steps: Optional[int],
    composition_dtype=np.float32,
    memory_warning_gb: float = 2.0,
    excel_warning_mb: float = 100.0,
) -> Dict:
    """Warn (ResultSizeWarning) or raise when the result configuration does not fit the run."""
    fmt = output_format.lower()
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported format {output_format!r}; choose from {sorted(FORMATS)}.")
    if chunk_steps is not None and not save_to_file:
        raise ValueError("chunk requires save_to_file=True; chunks are freed after writing.")

    est = estimate_result_size(network, results_to_save, n_steps, composition_dtype)
    per_step = sum(est["bytes_per_step"].values())
    held_steps = n_steps if chunk_steps is None else min(chunk_steps, n_steps)
    held = per_step * held_steps

    if held > memory_warning_gb * 2**30:
        advice = (
            "Save fewer keys (e.g. 'nodal_hydrogen_fraction' instead of 'nodal_gas_composition')"
            + (" or write in chunks (chunk='week')." if chunk_steps is None else " or use smaller chunks.")
        )
        warnings.warn(
            f"Results held in memory are estimated at {_gb(held):.1f} GB "
            f"({held_steps} steps x {per_step / 1024:.0f} kB). {advice}",
            ResultSizeWarning, stacklevel=3,
        )

    if chunk_steps is not None:
        if chunk_steps >= n_steps:
            warnings.warn(
                f"chunk of {chunk_steps} steps is not shorter than the run ({n_steps} steps); "
                "results are written only once at the end, as without chunking.",
                ResultSizeWarning, stacklevel=3,
            )
        elif n_steps / chunk_steps > 1000:
            warnings.warn(
                f"chunk of {chunk_steps} steps writes {int(np.ceil(n_steps / chunk_steps))} part files; "
                "consider a longer chunk.",
                ResultSizeWarning, stacklevel=3,
            )

    if save_to_file and fmt == "excel":
        rows = held_steps + 1
        too_wide = {k: c for k, c in est["columns"].items() if c + 1 > EXCEL_MAX_COLUMNS}
        if rows > EXCEL_MAX_ROWS or too_wide:
            raise ValueError(
                f"Excel sheets hold at most {EXCEL_MAX_ROWS} rows and {EXCEL_MAX_COLUMNS} columns; "
                f"this run needs {rows} rows" + (f" and {too_wide} columns" if too_wide else "")
                + ". Use output_format='npz' or 'parquet', or chunk the output."
            )
        # xlsx needs roughly 10-20 bytes per numeric cell after compression.
        cells = sum(est["columns"][k] for k in est["bytes_per_step"]) * held_steps
        if cells * 15 > excel_warning_mb * 2**20:
            warnings.warn(
                f"Excel output of about {cells / 1e6:.1f} million cells per file "
                f"(~{cells * 15 / 2**20:.0f} MB) is slow to write and read; "
                "output_format='npz' or 'parquet' is much faster and smaller.",
                ResultSizeWarning, stacklevel=3,
            )
    return est


# ----------------------------------------------------------------------
# Recorder
# ----------------------------------------------------------------------

class ResultRecorder:
    """Collects results per time step and writes them, optionally in chunks."""

    def __init__(
        self,
        network,
        results_to_save,
        time_steps,
        output_format="excel",
        output_filename="time_series_results",
        save_to_file=True,
        chunk_steps=None,
        composition_dtype=np.float32,
    ):
        self.network_template = network
        self.keys = list(results_to_save)
        self.time_steps = list(time_steps)
        self.output_format = output_format.lower()
        self.output_filename = str(output_filename)
        self.save_to_file = save_to_file
        self.chunk_steps = chunk_steps
        self.composition_dtype = composition_dtype
        self._buffer = {k: [] for k in self.keys}
        self._buffer_steps = []
        # Result columns: one per node / pipeline, by ID.
        self.node_ids, self.pipeline_ids = component_ids(network)
        self.converged: List[bool] = []
        self.files: List[str] = []
        self._part = 0

    def record(self, network, t):
        for key in self.keys:
            self._buffer[key].append(extract_step(
                network, key, self.composition_dtype, self.node_ids, self.pipeline_ids))
        self._after_step(t, True)

    def record_failed(self, t):
        for key in self.keys:
            self._buffer[key].append(failed_step(self.network_template, key, self.composition_dtype))
        self._after_step(t, False)

    def _after_step(self, t, ok):
        self._buffer_steps.append(t)
        self.converged.append(ok)
        if self.chunk_steps is not None and len(self._buffer_steps) >= self.chunk_steps:
            self._flush()

    def _stacked(self):
        out = {}
        for key, rows in self._buffer.items():
            out[key] = rows if key in RAGGED_KEYS else (np.stack(rows) if rows else np.empty((0,)))
        return out

    def _flush(self):
        if not self._buffer_steps:
            return
        steps = self._buffer_steps
        converged = self.converged[-len(steps):]
        name = (
            self.output_filename if self.chunk_steps is None
            else f"{self.output_filename}_part{self._part:04d}"
        )
        self.files.extend(write_results(self._stacked(), steps, converged, self.output_format, name,
                                        self.node_ids, self.pipeline_ids))
        self._part += 1
        self._buffer = {k: [] for k in self.keys}
        self._buffer_steps = []

    def finish(self) -> Dict:
        """Write what is left and return the results.

        Without chunking, the arrays are returned (and written if save_to_file).
        With chunking, the data are in the part files listed under "files".
        """
        results = {"converged": list(self.converged), "time_steps": list(self.time_steps),
                   "node_ids": list(self.node_ids), "pipeline_ids": list(self.pipeline_ids)}
        if "nodal_gas_composition" in self.keys:
            results["components"] = list(GERG_COMPONENTS)
        if self.chunk_steps is None:
            results.update(self._stacked())
            if self.save_to_file:
                self._flush()
        else:
            self._flush()
        results["files"] = list(self.files)
        return results


# ----------------------------------------------------------------------
# Writers
# ----------------------------------------------------------------------

def _column_ids(ids, n):
    """Column IDs: the given ones, or 1..n where none are known."""
    if ids is None:
        return list(range(1, n + 1))
    if len(ids) != n:
        raise ValueError(f"{len(ids)} IDs for {n} result columns.")
    return list(ids)


def _batch_cell_text(values):
    """Render one list for CSV or Excel, keeping a failed step blank."""
    if values is None:
        return None
    # NumPy 2 includes type names in repr(), which lists use for elements.
    # Format scalars directly so float32 keeps its own shortest decimal.
    return "[" + ", ".join(map(str, values)) + "]"


def _frames(results: Dict, time_steps, converged, node_ids=None, pipeline_ids=None,
            *, text_batches=False) -> Dict[str, pd.DataFrame]:
    """One table per key; columns named node_<ID> / pipeline_<ID>."""
    frames = {"Converged": pd.DataFrame({"converged": converged}, index=time_steps)}
    for key, data in results.items():
        if key in RAGGED_KEYS:
            ids = _column_ids(pipeline_ids, len(data[0])) if data else []
            frames[key.replace("_", " ").title()] = pd.DataFrame(
                [[_batch_cell_text(cell) for cell in row] for row in data] if text_batches else data,
                index=time_steps, columns=[f"pipeline_{i}" for i in ids] if data else None,
            )
            continue
        arr = np.asarray(data)
        label = "node" if key.startswith("nodal") else "pipeline"
        ids = _column_ids(node_ids if label == "node" else pipeline_ids, arr.shape[1])
        if arr.ndim == 3:  # composition: step x node x component
            cols = [f"{label}_{i}:{c}" for i in ids for c in GERG_COMPONENTS]
            frames[key.replace("_", " ").title()] = pd.DataFrame(
                arr.reshape(arr.shape[0], -1), index=time_steps, columns=cols
            )
        else:
            frames[key.replace("_", " ").title()] = pd.DataFrame(
                arr, index=time_steps, columns=[f"{label}_{i}" for i in ids]
            )
    return frames


def _ragged_array(rows) -> np.ndarray:
    """Step x pipe object array holding one list (or None) per cell.

    np.array(rows, dtype=object) would instead give step x pipe x batch whenever
    all pipes happen to hold the same number of batches, so the layout would
    change between runs and between part files.
    """
    arr = np.empty((len(rows), len(rows[0]) if rows else 0), dtype=object)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            arr[i, j] = value
    return arr


# Excel limits worksheet names to 31 characters. Keep the public result keys
# and filenames for the other formats unchanged.
_EXCEL_SHEET_NAMES = {
    "Pipeline Batch Hydrogen Fraction": "Pipeline Batch H2 Fraction",
    "Pipeline Outflow Hydrogen Fraction": "Pipeline Outflow H2 Fraction",
}


def write_excel_frames(frames, path):
    """Write an Excel workbook, checking aliases before opening the file."""
    sheets = [_EXCEL_SHEET_NAMES.get(name, name) for name in frames]
    if len({name.casefold() for name in sheets}) != len(sheets):
        raise ValueError("Duplicate Excel worksheet names after applying hydrogen aliases.")
    with pd.ExcelWriter(path) as writer:
        for name, df in zip(sheets, frames.values()):
            df.to_excel(writer, sheet_name=name)


def write_results(results: Dict, time_steps, converged, output_format: str, name: str,
                  node_ids=None, pipeline_ids=None) -> List[str]:
    """Write results; columns are labelled with ``node_ids`` / ``pipeline_ids``
    (1..n where not given), and npz files store them as arrays."""
    fmt = output_format.lower()
    parent = os.path.dirname(name)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if fmt == "npz":
        arrays = {k: (_ragged_array(v) if k in RAGGED_KEYS else np.asarray(v)) for k, v in results.items()}
        path = f"{name}.npz"
        np.savez(
            path,
            time_steps=np.asarray([str(t) for t in time_steps]),
            converged=np.asarray(converged),
            components=np.asarray(GERG_COMPONENTS),
            **({} if node_ids is None else {"node_ids": _id_array(node_ids)}),
            **({} if pipeline_ids is None else {"pipeline_ids": _id_array(pipeline_ids)}),
            **arrays,
        )
        return [path]

    frames = _frames(results, time_steps, converged, node_ids, pipeline_ids,
                     text_batches=fmt in ("csv", "excel"))
    if fmt == "excel":
        path = f"{name}.xlsx"
        write_excel_frames(frames, path)
        return [path]
    if fmt == "hdf5":
        path = f"{name}.h5"
        with pd.HDFStore(path) as store:
            for sheet, df in frames.items():
                store.put(sheet.replace(" ", "_"), df, format="table")
        return [path]
    os.makedirs(name, exist_ok=True)
    paths = []
    for sheet, df in frames.items():
        if fmt == "csv":
            path = os.path.join(name, f"{sheet}.csv"); df.to_csv(path)
        elif fmt == "json":
            path = os.path.join(name, f"{sheet}.json"); df.to_json(path, orient="split")
        elif fmt == "parquet":
            path = os.path.join(name, f"{sheet}.parquet")
            df.index = df.index.astype(str)
            df.to_parquet(path)
        else:
            raise ValueError(f"Unsupported format {output_format!r}")
        paths.append(path)
    return paths
