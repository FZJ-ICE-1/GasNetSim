"""Map backgrounds for network plots.

The default background is a packaged copy of Natural Earth 1:50m countries and
lakes (public domain), drawn with GeoPandas. It needs neither credentials nor
network access. Online raster tiles (OpenStreetMap, CARTO) remain available
through the Contextily backend; CARTO tiles need an API key, which is read
from CARTO_API_KEY and only ever sent over HTTPS.
"""

import json
import os
import warnings
from contextlib import ExitStack
from functools import lru_cache
from importlib.resources import as_file, files
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely.geometry import box

NATURAL_EARTH_STYLE = {
    "land": "#EEEEEE",
    "water": "#DDE8F0",
    "border": "#A6A6A6",
    "border_width": 0.4,
}
"""Default colours of the Natural Earth background: light-grey land, pale-blue
water and thin grey borders, so that pipelines stand out."""


class BasemapWarning(UserWarning):
    """An optional map background needs configuration or could not be loaded."""


# --------------------------------------------------------------------------
# Natural Earth (offline, packaged)
# --------------------------------------------------------------------------

def _naturalearth_resource(name):
    return files("GasNetSim") / "data" / "naturalearth" / name


def naturalearth_metadata():
    """Return the version, source and checksum record of the packaged data."""
    return json.loads(_naturalearth_resource("naturalearth.json").read_text())


@lru_cache(maxsize=1)
def _read_naturalearth():
    # GeoPackage via pyogrio, a required GeoPandas dependency (unlike pyarrow).
    with ExitStack() as stack:
        path = stack.enter_context(as_file(_naturalearth_resource("ne_50m.gpkg")))
        layers = []
        for layer in ("country", "lake"):
            gdf = gpd.read_file(path, layer=layer, engine="pyogrio")
            gdf.insert(0, "layer", layer)
            layers.append(gdf)
    return gpd.GeoDataFrame(pd.concat(layers, ignore_index=True), crs=layers[0].crs)


def load_naturalearth(layer=None):
    """Load the packaged Natural Earth data (EPSG:4326) without network access.

    ``layer`` is ``"country"``, ``"lake"`` or ``None`` for both. The result is
    a copy and can be modified freely.
    """
    data = _read_naturalearth()
    if layer is not None:
        if layer not in ("country", "lake"):
            raise ValueError('layer must be "country", "lake" or None.')
        data = data[data["layer"] == layer]
    return data.copy()


def _naturalearth_in_extent(extent, crs):
    """Clip the packaged layers to ``extent`` (minx, maxx, miny, maxy in ``crs``)."""
    minx, maxx, miny, maxy = extent
    frame = gpd.GeoSeries([box(minx, miny, maxx, maxy)], crs=crs)
    lon0, lat0, lon1, lat1 = frame.to_crs(epsg=4326).total_bounds
    # A little extra so that reprojected edges are still covered.
    pad_x, pad_y = 0.05 * (lon1 - lon0) + 0.1, 0.05 * (lat1 - lat0) + 0.1
    clip_box = (max(lon0 - pad_x, -180), max(lat0 - pad_y, -90),
                min(lon1 + pad_x, 180), min(lat1 + pad_y, 90))
    data = _read_naturalearth()
    data = data.cx[clip_box[0]:clip_box[2], clip_box[1]:clip_box[3]]
    data = data.clip(box(*clip_box))
    data = data[~data.is_empty]
    if not CRS.from_user_input(crs).equals(data.crs):
        data = data.to_crs(crs)
    return data


def add_naturalearth_background(ax, extent, crs=4326, style=None):
    """Draw Natural Earth land, borders and lakes behind a plot on ``ax``.

    ``extent`` is (minx, maxx, miny, maxy) in ``crs``; it also sets the axis
    limits. For geographic coordinates the aspect ratio is corrected for the
    latitude, so that distances look right in the middle of the map.
    ``style`` overrides keys of NATURAL_EARTH_STYLE.
    """
    style = {**NATURAL_EARTH_STYLE, **(style or {})}
    data = _naturalearth_in_extent(extent, crs)
    ax.set_facecolor(style["water"])
    countries = data[data["layer"] == "country"]
    lakes = data[data["layer"] == "lake"]
    if len(countries):
        countries.plot(ax=ax, facecolor=style["land"], edgecolor=style["border"],
                       linewidth=style["border_width"], zorder=0)
    if len(lakes):
        lakes.plot(ax=ax, facecolor=style["water"], edgecolor="none", zorder=0)
    minx, maxx, miny, maxy = extent
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    if data.crs is not None and data.crs.is_geographic:
        mid_lat = np.clip(0.5 * (miny + maxy), -80, 80)
        ax.set_aspect(1 / np.cos(np.deg2rad(mid_lat)))
    else:
        ax.set_aspect("equal")
    return ax


def add_naturalearth_to_cartopy(ax, extent, style=None):
    """Draw the packaged Natural Earth layers on a Cartopy GeoAxes.

    ``extent`` is (lon_min, lon_max, lat_min, lat_max). Unlike Cartopy's own
    ``cartopy.feature`` layers, this does not download anything.
    """
    import cartopy.crs as ccrs

    style = {**NATURAL_EARTH_STYLE, **(style or {})}
    data = _naturalearth_in_extent(extent, 4326)
    ax.set_facecolor(style["water"])
    countries = data[data["layer"] == "country"]
    lakes = data[data["layer"] == "lake"]
    ax.add_geometries(countries.geometry, crs=ccrs.PlateCarree(), facecolor=style["land"],
                      edgecolor=style["border"], linewidth=style["border_width"], zorder=0)
    ax.add_geometries(lakes.geometry, crs=ccrs.PlateCarree(), facecolor=style["water"],
                      edgecolor="none", zorder=0)
    return ax


# --------------------------------------------------------------------------
# Online tiles (optional): CARTO authentication
# --------------------------------------------------------------------------

def is_carto_basemap(source):
    """Identify CARTO's tile hosts without inspecting or displaying credentials."""
    url = source if isinstance(source, str) else source.get("url", "")
    host = urlsplit(url).hostname or ""
    return host == "basemaps.cartocdn.com" or host.endswith(".basemaps.cartocdn.com")


def configure_carto_basemap(source, api_key=None):
    """Key a CARTO provider/URL; warn and use OpenStreetMap if the key is missing.

    Read CARTO_API_KEY when no explicit key is supplied. Existing keyed URLs
    remain usable. Leave other sources unchanged and never mutate the shared
    xyzservices provider catalog. A key is only attached to, or kept in, an
    HTTPS URL: any other scheme raises ValueError, so that the key is never
    sent in plain text. Key validity is checked by the tile service when tiles
    are requested, not here.
    """
    from xyzservices import providers

    if not is_carto_basemap(source):
        return source
    url = source if isinstance(source, str) else source.get("url", "")
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    has_key = any(name == "key" and value for name, value in query)
    key = api_key if api_key is not None else ("" if has_key else os.environ.get("CARTO_API_KEY", ""))
    key = key.strip()

    if (key or has_key) and parts.scheme != "https":
        raise ValueError("CARTO keys are only sent over HTTPS; use an https:// tile URL.")
    if not key:
        if has_key:
            return source
        warnings.warn(
            "CARTO_API_KEY is missing or empty. Set it in your application environment "
            "or pass api_key= to get_carto_basemap(). Using OpenStreetMap instead.",
            BasemapWarning,
            stacklevel=2,
        )
        return providers.OpenStreetMap.Mapnik.copy()
    query = [(name, value) for name, value in query if name != "key"]
    query.append(("key", key))
    url = urlunsplit(parts._replace(query=urlencode(query)))
    if isinstance(source, str):
        return url
    result = source.copy()
    result["url"] = url
    return result


def get_carto_basemap(style="Positron", api_key=None):
    """Build a CARTO TileProvider for Contextily or Folium.

    ``style`` is a key in ``xyzservices.providers.CartoDB`` (e.g. Positron,
    Voyager or DarkMatter). The returned provider contains the credential:
    do not print it or publish its serialized representation.
    A missing key emits BasemapWarning and returns OpenStreetMap instead.
    """
    from xyzservices import providers

    if style not in providers.CartoDB:
        raise ValueError("Unknown CARTO style; choose a name from providers.CartoDB.")
    return configure_carto_basemap(providers.CartoDB[style], api_key=api_key)


def default_tile_provider():
    """Tile source of the Contextily backend when none is given.

    CARTO Positron if CARTO_API_KEY is set, otherwise OpenStreetMap, without a
    warning: the key is optional for the Contextily backend.
    """
    from xyzservices import providers

    if os.environ.get("CARTO_API_KEY", "").strip():
        return get_carto_basemap()
    return providers.OpenStreetMap.Mapnik.copy()


def warn_carto_failure(error):
    """Explain a failed CARTO request without including exception URLs or keys."""
    # Contextily can wrap HTTPError without retaining its response attribute.
    # The original requests error is still available in the exception chain.
    status = None
    current = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(getattr(current, "response", None), "status_code", None)
        if status is not None:
            break
        current = current.__cause__ or current.__context__
    if status in (401, 403):
        message = (
            f"CARTO rejected the tile request (HTTP {status}). Check your CARTO_API_KEY "
            "and the key's access restrictions in the CARTO dashboard. "
        )
    elif status == 429:
        message = "CARTO rate limit reached (HTTP 429). Check your usage in the CARTO dashboard. "
    else:
        message = "CARTO tiles could not be loaded. Check your connection and CARTO configuration. "
    warnings.warn(message + "Trying OpenStreetMap instead.", BasemapWarning, stacklevel=2)
