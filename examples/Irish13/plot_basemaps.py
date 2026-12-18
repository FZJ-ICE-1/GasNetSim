"""Map backgrounds for the Irish13 network, offline.

Produces the example figures in docs/images:

    uv run python examples/Irish13/plot_basemaps.py

Neither figure needs network access or credentials: both use GasNetSim's
packaged copy of Natural Earth.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import cartopy.crs as ccrs  # Python >= 3.10 (only for the second figure)

import GasNetSim as gns
from GasNetSim.components.utils.plot_functions import plot_network_pipeline_flow_results

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parents[1] / "docs" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)

network = gns.create_network_from_csv(HERE)
network.simulation(tol=1e-4)

# 1. Default: Natural Earth land, borders and lakes (backend="auto").
fig, ax = plot_network_pipeline_flow_results(network, figsize=(6, 6), line_width_scale=0.8)
fig.savefig(IMAGES / "basemap_naturalearth.png", dpi=100)

# 2. Same data in a map projection, with a darker style.
fig, ax = plot_network_pipeline_flow_results(
    network,
    backend="cartopy",
    cartopy_projection=ccrs.LambertConformal(central_longitude=-7.5, central_latitude=53.5),
    basemap_style={"land": "#D9D9D9", "water": "#B9CFE0", "border": "#7F7F7F"},
    pipeline_color="#C0392B",
    line_width_scale=0.8,
    figsize=(6, 6),
)
fig.savefig(IMAGES / "basemap_cartopy_lambert.png", dpi=100)
print(f"Wrote figures to {IMAGES}")
