"""Check an installed GasNetSim wheel: packaged map data and offline plotting.

Run with the interpreter of an environment where the wheel is installed, from
outside the repository and in isolated mode, so that the source tree is not
imported:

    python -I tools/check_installed_package.py

All socket connections are refused, so the check also fails if plotting
tries to download anything.
"""

import hashlib
import socket
import sys
import tempfile
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace


def refuse(*args, **kwargs):
    raise RuntimeError("network access attempted")


socket.socket.connect = refuse
socket.create_connection = refuse
socket.getaddrinfo = refuse

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import GasNetSim  # noqa: E402
from GasNetSim.components.utils.basemaps import naturalearth_metadata  # noqa: E402
from GasNetSim.components.utils.plot_functions import plot_network_pipeline_flow_results  # noqa: E402

location = Path(GasNetSim.__file__).resolve()
repository = Path(__file__).resolve().parents[1]
if repository in location.parents:
    sys.exit(f"GasNetSim was imported from the source tree ({location}), not from the installed wheel.")

meta = naturalearth_metadata()
data = files("GasNetSim") / "data" / "naturalearth" / meta["file"]
digest = hashlib.sha256(data.read_bytes()).hexdigest()
if digest != meta["sha256"]:
    sys.exit(f"Packaged {meta['file']} has SHA-256 {digest}, expected {meta['sha256']}.")


def node(lon, lat):
    return SimpleNamespace(longitude=lon, latitude=lat)


network = SimpleNamespace(pipelines={
    1: SimpleNamespace(inlet=node(-8.5, 52.0), outlet=node(-6.3, 53.3), flow_rate=10.0),
    2: SimpleNamespace(inlet=node(-6.3, 53.3), outlet=node(-3.5, 54.0), flow_rate=20.0),
})
fig, ax = plot_network_pipeline_flow_results(network)
if "Natural Earth" not in ax.get_title():
    sys.exit(f"Default plot used another background: {ax.get_title()!r}")
with tempfile.TemporaryDirectory() as tmp:
    fig.savefig(Path(tmp) / "map.png", dpi=60)

versions = ", ".join(f"{k} {v['version']}" for k, v in meta["layers"].items())
print(f"OK: GasNetSim from {location.parent}, Natural Earth ({versions}) plotted offline.")
