# Map backgrounds

`plot_network_pipeline_flow_results` draws the pipelines of a network over a
map background. By default the background comes from a copy of
[Natural Earth](https://www.naturalearthdata.com) that is installed with
GasNetSim, so plotting works offline, for example on HPC compute nodes, needs
no account or API key, and gives the same figure on every run.

![Irish13 network on the default Natural Earth background](images/basemap_naturalearth.png)

## Backends

| `backend=` | Background | Network access |
|---|---|---|
| `"auto"` (default) | Your shapefile if `shapefile_path` exists, otherwise `"naturalearth"` | Never |
| `"naturalearth"` | Packaged Natural Earth 1:50m land, country borders and lakes | Never |
| `"shapefile"` | Your own GIS data from `shapefile_path` | Never |
| `"cartopy"` | Packaged Natural Earth in a Cartopy map projection, with grid labels | Never |
| `"contextily"` | Online raster tiles: a provider you choose, such as OpenStreetMap, or CARTO with an API key | Yes |
| `"basic"` | No background | Never |

`"auto"` never requests online tiles. Choose `"contextily"` explicitly when
you want a detailed street-level background.

```python
from GasNetSim.components.utils.plot_functions import plot_network_pipeline_flow_results

fig, ax = plot_network_pipeline_flow_results(network)  # Natural Earth, offline
fig.savefig("network.pdf")
```

The figures above and below are produced by
[`examples/Irish13/plot_basemaps.py`](../examples/Irish13/plot_basemaps.py).

## Natural Earth background

The background shows land in light grey, sea and lakes in pale blue and thin
grey country borders, so that the pipelines stand out. Change the colours
with `basemap_style`:

```python
fig, ax = plot_network_pipeline_flow_results(
    network,
    basemap_style={"land": "#D9D9D9", "water": "#B9CFE0", "border": "#7F7F7F", "border_width": 0.6},
)
```

The defaults are in `GasNetSim.components.utils.basemaps.NATURAL_EARTH_STYLE`.

The map extent follows the pipeline coordinates plus `margin_factor` of their
range on each side. For longitude/latitude (`crs=4326`, the default) the
aspect ratio is corrected for the latitude of the map centre. Coordinates in
a projected system are supported too: pass its EPSG code as `crs`, and the
background is reprojected to it.

To use the data in your own plots:

```python
from GasNetSim.components.utils.basemaps import add_naturalearth_background, load_naturalearth

countries = load_naturalearth("country")  # GeoDataFrame, EPSG:4326
lakes = load_naturalearth("lake")
add_naturalearth_background(ax, extent=(-11, -5, 51, 56))  # (min lon, max lon, min lat, max lat)
```

### The packaged data

`GasNetSim/data/naturalearth/ne_50m.gpkg` is a GeoPackage with two layers:

- `country`: Natural Earth 1:50m Admin 0 countries, version 5.1.1;
- `lake`: Natural Earth 1:50m lakes, version 5.0.0.

Only the outlines and the columns `name` (and `adm0_a3` for countries) are
kept. The file is 2.2 MB (about 0.9 MB compressed in the wheel) and is read
with pyogrio, which GeoPandas always installs. `naturalearth.json` next to it
records the source archives, their SHA-256 digests, the versions and the
digest of the GeoPackage; `naturalearth_metadata()` returns it.

Natural Earth is in the
[public domain](https://www.naturalearthdata.com/about/terms-of-use/): no
permission or attribution is required, though "Made with Natural Earth" is
appreciated. Natural Earth shows de facto boundaries; check that its borders
suit your publication.

To update the data to a newer Natural Earth release, follow the instructions
in [`tools/build_naturalearth_basemap.py`](../tools/build_naturalearth_basemap.py).
With the same source archives and GDAL version, the script reproduces the
packaged file byte for byte.

## Map projections (Cartopy)

`backend="cartopy"` draws the same packaged data on a Cartopy map, in any
projection, with latitude and longitude grid labels. It does not use
`cartopy.feature`, which downloads Natural Earth on first use. Pipeline
coordinates in a projected system (`crs`) are converted to longitude and
latitude first. Cartopy is
installed with GasNetSim on Python 3.10 and later; without it, the plot falls
back to `"naturalearth"` with a warning.

```python
import cartopy.crs as ccrs

fig, ax = plot_network_pipeline_flow_results(
    network,
    backend="cartopy",
    cartopy_projection=ccrs.LambertConformal(central_longitude=-7.5, central_latitude=53.5),
)
```

![Irish13 network in a Lambert conformal projection](images/basemap_cartopy_lambert.png)

## Your own GIS data

```python
fig, ax = plot_network_pipeline_flow_results(network, shapefile_path="regions.shp")
```

Any file GeoPandas can read works. With `backend="auto"` the file is used
when it exists; if it does not, the plot warns and uses Natural Earth.

## Online tiles (optional)

`backend="contextily"` downloads raster tiles for the map extent from one
tile service. A plot can require several tiles and Contextily may retry requests.
GasNetSim selects the service in this order:

- the source passed as `basemap_provider`, for example OpenStreetMap;
- otherwise CARTO Positron, if `CARTO_API_KEY` is set (see below).

Without either, or if the tiles cannot be loaded, the plot warns and draws
the Natural Earth background instead. It never falls back to another online
service.

```python
import contextily as ctx

fig, ax = plot_network_pipeline_flow_results(
    network, backend="contextily", basemap_provider=ctx.providers.OpenStreetMap.Mapnik
)
```

Tile requests identify GasNetSim with the User-Agent
`GasNetSim/<version> (+https://jugit.fz-juelich.de/iek-10/public/simulation/gasnetsim)`
instead of Contextily's random one. Tiles from the standard OpenStreetMap
Mapnik URL are cached on disk, so that a figure drawn again does not download them again:

| Platform | Cache directory |
|---|---|
| macOS | `~/Library/Caches/GasNetSim/tiles` |
| Linux | `$XDG_CACHE_HOME/gasnetsim/tiles`, or `~/.cache/gasnetsim/tiles` |
| Windows | `%LOCALAPPDATA%\GasNetSim\Cache\tiles` |

Set `GASNETSIM_TILE_CACHE` to use another directory, and delete it to clear
the cache. CARTO and other custom sources use Contextily's temporary session cache.
Its index contains the full tile URLs, which may include credentials.
GasNetSim sets Contextily's User-Agent and cache directory only while it
downloads, and restores them afterwards.

Keep the provider's attribution visible; Contextily adds it to the map.
OpenStreetMap's public tiles are subject to its
[tile usage policy](https://operations.osmfoundation.org/policies/tiles/),
which rules out bulk downloading and heavy automated use. Use the Natural
Earth background for batch figure generation and on HPC systems.

### CARTO API key

CARTO basemaps require an API key, available from
[CARTO's key page](https://www.carto.com/basemaps/apikey/index.html).
GasNetSim reads it from the environment variable `CARTO_API_KEY`. Store it in
a `.env.local` file in the project that runs GasNetSim, outside any Git
repository's tracked files:

```dotenv
CARTO_API_KEY=replace_with_your_key
```

GasNetSim does not search for or load `.env` files. Load the file explicitly
when starting Python, from the calling project's root:

```bash
uv run --env-file .env.local python your_plot_script.py
uv run --env-file .env.local jupyter lab
```

Restart a running notebook kernel after changing its environment. Without
uv, set `CARTO_API_KEY` through your shell or IDE. GasNetSim's own
`.gitignore` excludes `.env.*` files except `.env.example`, an empty template.

With a key set, `backend="contextily"` uses CARTO Positron. To choose a style
or use CARTO directly with Contextily or Folium:

```python
from GasNetSim.components.utils.basemaps import get_carto_basemap

provider = get_carto_basemap("Voyager")  # also Positron, DarkMatter, ...
fig, ax = plot_network_pipeline_flow_results(network, backend="contextily", basemap_provider=provider)

import folium
m = folium.Map(location=[53.5, -7.5], zoom_start=6, tiles=get_carto_basemap())
```

`get_carto_basemap(api_key=...)` takes the key directly, for applications
using a secret manager; do not hardcode it. Without a key,
`get_carto_basemap` raises `CartoKeyError` (a `ValueError`); in a plot, a
CARTO source without a key gives a warning and the Natural Earth background.

How the key is protected:

- It is only sent to CARTO's tile hosts (`*.basemaps.cartocdn.com`), never to
  other providers.
- It is only sent over HTTPS. A CARTO URL with any other scheme raises
  `ValueError` instead of sending the key in plain text.
- It is not written to the persistent tile cache.
- GasNetSim does not print provider URLs, and its warnings about failed tile
  requests (HTTP 401/403: rejected key; 429: usage limit; others: connection)
  contain neither URLs nor keys. Third-party request logging and uncaught
  exceptions from direct Contextily calls can still contain URLs.
- The provider returned by `get_carto_basemap` contains the key: do not print
  it. Interactive HTML maps (Folium) contain the tile URL and key, so that
  the browser can load tiles; use a separate, restricted key for maps you
  share. Static PNG and PDF figures contain only the rendered tiles.
