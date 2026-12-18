"""Map backgrounds: offline Natural Earth default and optional CARTO credentials.

No test makes a network request: the ``offline`` fixture makes every socket
connection and every Contextily tile request fail.
"""

import hashlib
import socket
from contextlib import nullcontext
from importlib.resources import files
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from requests import HTTPError, Response
from xyzservices import TileProvider, providers

from GasNetSim.components.utils import plot_functions
from GasNetSim.components.utils.basemaps import (
    NATURAL_EARTH_STYLE,
    BasemapWarning,
    CartoKeyError,
    configure_carto_basemap,
    get_carto_basemap,
    load_naturalearth,
    naturalearth_metadata,
)


def _network(*segments):
    """A network stand-in with one pipeline per ((lon, lat), (lon, lat)) segment."""
    pipelines = {}
    for i, ((lon0, lat0), (lon1, lat1)) in enumerate(segments, start=1):
        pipelines[i] = SimpleNamespace(
            inlet=SimpleNamespace(longitude=lon0, latitude=lat0),
            outlet=SimpleNamespace(longitude=lon1, latitude=lat1),
            flow_rate=10.0 * i,
        )
    return SimpleNamespace(pipelines=pipelines)


# Across Ireland and the Irish Sea, so the map holds both land and water.
IRELAND = _network(((-8.5, 52.0), (-6.3, 53.3)), ((-6.3, 53.3), (-3.5, 54.0)))


@pytest.fixture
def offline(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    if plot_functions.CONTEXTILY_AVAILABLE:
        monkeypatch.setattr(plot_functions.ctx, "add_basemap", refuse)


def _rgb(color):
    return np.array(matplotlib.colors.to_rgb(color))


def _share_of_color(path, color, tol=0.02):
    image = plt.imread(path)[..., :3]
    return np.mean(np.all(np.abs(image - _rgb(color)) < tol, axis=-1))


# --------------------------------------------------------------------------
# Packaged Natural Earth data
# --------------------------------------------------------------------------

def test_packaged_data_matches_its_record():
    meta = naturalearth_metadata()
    data = files("GasNetSim") / "data" / "naturalearth" / meta["file"]
    assert hashlib.sha256(data.read_bytes()).hexdigest() == meta["sha256"]
    assert meta["layers"]["country"]["version"]
    assert meta["layers"]["lake"]["version"]
    assert "Public domain" in meta["license"]


def test_load_layers():
    meta = naturalearth_metadata()
    countries = load_naturalearth("country")
    lakes = load_naturalearth("lake")
    assert len(countries) == meta["layers"]["country"]["features"]
    assert len(lakes) == meta["layers"]["lake"]["features"]
    assert countries.crs.to_epsg() == 4326
    assert {"Germany", "Ireland", "Nigeria"} <= set(countries["name"])
    assert countries.is_valid.all()
    # A copy: changing it does not affect later loads.
    countries.loc[:, "name"] = "x"
    assert "Germany" in set(load_naturalearth("country")["name"])
    with pytest.raises(ValueError):
        load_naturalearth("rivers")


# --------------------------------------------------------------------------
# Plotting backends
# --------------------------------------------------------------------------

def test_auto_draws_natural_earth_offline(offline, tmp_path):
    fig, ax = plot_functions.plot_network_pipeline_flow_results(IRELAND)
    assert "Natural Earth" in ax.get_title()
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)
    plt.close(fig)
    assert _share_of_color(path, NATURAL_EARTH_STYLE["land"]) > 0.1
    assert _share_of_color(path, NATURAL_EARTH_STYLE["water"]) > 0.1
    # Aspect corrected for latitude, so that the map is not stretched.
    assert ax.get_aspect() == pytest.approx(1 / np.cos(np.deg2rad(53.0)), rel=0.02)


def test_custom_style(offline, tmp_path):
    style = {"land": "#FFE4C4", "water": "#1F3A5F"}
    fig, _ = plot_functions.plot_network_pipeline_flow_results(
        IRELAND, backend="naturalearth", basemap_style=style)
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)
    plt.close(fig)
    assert _share_of_color(path, style["land"]) > 0.1
    assert _share_of_color(path, style["water"]) > 0.1


def test_projected_coordinates(offline):
    from pyproj import Transformer

    to_3035 = Transformer.from_crs(4326, 3035, always_xy=True).transform
    network = _network(*[(to_3035(*a), to_3035(*b)) for (a, b) in
                         [((-8.5, 52.0), (-6.3, 53.3)), ((-6.3, 53.3), (-3.5, 54.0))]])
    fig, ax = plot_functions.plot_network_pipeline_flow_results(network, crs=3035)
    plt.close(fig)
    assert ax.get_aspect() == 1.0
    x0, x1 = ax.get_xlim()
    assert 2.5e6 < x0 < x1 < 4e6  # metres in ETRS89-LAEA
    assert len(ax.collections) >= 2  # countries and pipelines


def test_single_location_has_a_visible_extent(offline):
    fig, ax = plot_functions.plot_network_pipeline_flow_results(
        _network(((10.0, 51.0), (10.0, 51.0))))
    plt.close(fig)
    x0, x1 = ax.get_xlim()
    assert x1 - x0 == pytest.approx(1.0)


def test_margin_factor(offline):
    fig, ax = plot_functions.plot_network_pipeline_flow_results(IRELAND, margin_factor=0)
    plt.close(fig)
    assert ax.get_xlim() == pytest.approx((-8.5, -3.5))
    assert ax.get_ylim() == pytest.approx((52.0, 54.0))
    # A north-south line still gets a map as wide as it is long.
    fig, ax = plot_functions.plot_network_pipeline_flow_results(
        _network(((10.0, 50.0), (10.0, 52.0))), margin_factor=0)
    plt.close(fig)
    assert ax.get_xlim() == pytest.approx((9.0, 11.0))


def test_auto_prefers_a_given_shapefile(offline, tmp_path):
    path = tmp_path / "ireland.shp"
    countries = load_naturalearth("country")
    countries[countries["name"] == "Ireland"][["name", "geometry"]].to_file(path)
    fig, ax = plot_functions.plot_network_pipeline_flow_results(IRELAND, shapefile_path=path)
    plt.close(fig)
    assert "Shapefile" in ax.get_title()


def test_missing_shapefile_keeps_options(offline, tmp_path):
    with pytest.warns(UserWarning, match="Shapefile not found"):
        fig, ax = plot_functions.plot_network_pipeline_flow_results(
            IRELAND, backend="shapefile", shapefile_path=tmp_path / "missing.shp", figsize=(4, 3))
    plt.close(fig)
    assert "Natural Earth" in ax.get_title()
    assert tuple(fig.get_size_inches()) == (4, 3)


def test_unknown_backend():
    with pytest.raises(ValueError, match="Unknown backend"):
        plot_functions.plot_network_pipeline_flow_results(IRELAND, backend="tiles")


@pytest.mark.skipif(not plot_functions.CARTOPY_AVAILABLE, reason="Cartopy not installed")
def test_cartopy_uses_packaged_data(offline, tmp_path):
    fig, ax = plot_functions.plot_network_pipeline_flow_results(IRELAND, backend="cartopy")
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)  # drawing would trigger any Cartopy download
    plt.close(fig)
    assert _share_of_color(path, NATURAL_EARTH_STYLE["land"]) > 0.05


@pytest.mark.skipif(not plot_functions.CARTOPY_AVAILABLE, reason="Cartopy not installed")
def test_cartopy_with_projected_coordinates(offline, tmp_path):
    from pyproj import Transformer

    to_3035 = Transformer.from_crs(4326, 3035, always_xy=True).transform
    network = _network(*[(to_3035(*a), to_3035(*b)) for (a, b) in
                         [((-8.5, 52.0), (-6.3, 53.3)), ((-6.3, 53.3), (-3.5, 54.0))]])
    color = "#C0392B"
    fig, ax = plot_functions.plot_network_pipeline_flow_results(
        network, backend="cartopy", crs=3035, pipeline_color=color, min_line_width=3)
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)
    plt.close(fig)
    lon0, lon1, lat0, lat1 = ax.get_extent(crs=ax.projection)
    assert -10 < lon0 < -8.5 and -3.5 < lon1 < -2  # longitude/latitude extent
    assert _share_of_color(path, color, tol=0.05) > 0.002
    assert _share_of_color(path, NATURAL_EARTH_STYLE["land"]) > 0.05


@pytest.mark.skipif(not plot_functions.CARTOPY_AVAILABLE, reason="Cartopy not installed")
def test_cartopy_projection_draws_pipelines(offline, tmp_path):
    import cartopy.crs as ccrs

    color = "#C0392B"
    fig, ax = plot_functions.plot_network_pipeline_flow_results(
        IRELAND, backend="cartopy", pipeline_color=color, min_line_width=3,
        cartopy_projection=ccrs.LambertConformal(central_longitude=-7.5, central_latitude=53.5))
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)
    plt.close(fig)
    # Pipelines in longitude/latitude, transformed into the projection.
    assert _share_of_color(path, color, tol=0.05) > 0.002


# --------------------------------------------------------------------------
# Optional online tiles: CARTO credentials
# --------------------------------------------------------------------------

def test_environment_key_and_no_catalog_mutation(monkeypatch):
    monkeypatch.setenv("CARTO_API_KEY", "test key&?+")
    original = dict(providers.CartoDB.Positron)
    provider = get_carto_basemap()
    assert isinstance(provider, TileProvider)
    url = provider.build_url(x=1, y=2, z=3)
    assert url.startswith("https://")
    assert parse_qs(urlsplit(url).query)["key"] == ["test key&?+"]
    assert dict(providers.CartoDB.Positron) == original
    assert provider["attribution"] == original["attribution"]


def test_explicit_key_overrides_environment(monkeypatch):
    monkeypatch.setenv("CARTO_API_KEY", "environment")
    provider = get_carto_basemap("Voyager", api_key="explicit")
    assert parse_qs(urlsplit(provider.build_url()).query)["key"] == ["explicit"]


@pytest.mark.parametrize("key", [None, "", "   "])
def test_missing_key_raises(monkeypatch, key):
    if key is None:
        monkeypatch.delenv("CARTO_API_KEY", raising=False)
    else:
        monkeypatch.setenv("CARTO_API_KEY", key)
    with pytest.raises(CartoKeyError, match="CARTO_API_KEY is missing or empty"):
        get_carto_basemap()


@pytest.mark.parametrize("source", [
    providers.OpenStreetMap.Mapnik,
    "https://example.com/{z}/{x}/{y}.png",
    "https://basemaps.cartocdn.com.example.com/{z}/{x}/{y}.png",
])
def test_no_key_sent_to_other_hosts(monkeypatch, source):
    monkeypatch.setenv("CARTO_API_KEY", "private-test-value")
    assert configure_carto_basemap(source) is source


def test_existing_key_and_query_preserved(monkeypatch):
    monkeypatch.delenv("CARTO_API_KEY", raising=False)
    url = "https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?scale=2&key=old"
    assert configure_carto_basemap(url) == url
    keyed = configure_carto_basemap(url, api_key="new")
    assert parse_qs(urlsplit(keyed).query) == {"scale": ["2"], "key": ["new"]}
    assert "{z}/{x}/{y}" in keyed


@pytest.mark.parametrize("url,api_key", [
    ("http://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", None),
    ("http://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", "explicit"),
    ("//a.basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png", None),
    ("http://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key=old", None),
])
def test_keys_only_over_https(monkeypatch, url, api_key):
    monkeypatch.setenv("CARTO_API_KEY", "private-test-value")
    with pytest.raises(ValueError, match="HTTPS") as error:
        configure_carto_basemap(url, api_key=api_key)
    assert "private-test-value" not in str(error.value)
    provider = providers.CartoDB.Positron.copy()
    provider["url"] = provider["url"].replace("https://", "http://")
    with pytest.raises(ValueError, match="HTTPS"):
        configure_carto_basemap(provider)


needs_contextily = pytest.mark.skipif(not plot_functions.CONTEXTILY_AVAILABLE,
                                      reason="Contextily not installed")


def _carto_failure(source, failure):
    message = "Tile request failed: " + source.build_url()
    if failure == "network":
        return RuntimeError(message)
    response = Response()
    response.status_code = 403 if failure == "wrapped403" else failure
    if failure == "wrapped403":
        try:
            raise HTTPError(message, response=response)
        except HTTPError:
            try:
                # Match Contextily's wrapper, which drops the response.
                raise HTTPError(message)
            except HTTPError as wrapped:
                return wrapped
    return HTTPError(message, response=response)


@needs_contextily
@pytest.mark.parametrize("key,failure,warning,explicit", [
    (None, None, "No tile source configured", None),
    (None, None, "missing or empty", "carto"),
    (None, None, None, "osm"),
    (None, "network", "could not be loaded", "osm"),
    ("test-only-key", None, None, None),
    ("test-only-key", "network", "could not be loaded", None),
    ("test-only-key", 401, "HTTP 401", None),
    ("test-only-key", 403, "HTTP 403", None),
    ("test-only-key", "wrapped403", "HTTP 403", None),
    ("test-only-key", 429, "rate limit", None),
    ("test-only-key", 500, "could not be loaded", None),
])
def test_tile_sources_and_natural_earth_fallback(monkeypatch, capsys, recwarn, tmp_path,
                                                 key, failure, warning, explicit):
    if key is None:
        monkeypatch.delenv("CARTO_API_KEY", raising=False)
    else:
        monkeypatch.setenv("CARTO_API_KEY", key)
    monkeypatch.setenv("GASNETSIM_TILE_CACHE", str(tmp_path / "cache"))
    sources = []

    def add_basemap(ax, **kwargs):
        source = kwargs["source"]
        sources.append(source)
        if failure is not None:
            raise _carto_failure(source, failure)

    monkeypatch.setattr(plot_functions.ctx, "add_basemap", add_basemap)
    chosen = {"carto": providers.CartoDB.Positron, "osm": providers.OpenStreetMap.Mapnik}
    kwargs = {"basemap_provider": chosen[explicit]} if explicit else {}
    with (pytest.warns(BasemapWarning, match=warning) if warning else nullcontext()) as caught:
        fig, ax = plot_functions.plot_network_pipeline_flow_results(
            IRELAND, backend="contextily", **kwargs
        )
    path = tmp_path / "map.png"
    fig.savefig(path, dpi=60)
    plt.close(fig)
    if caught is not None:
        assert len(caught) == 1
        assert all("test-only-key" not in str(item.message) for item in caught)
        assert all("https://" not in str(item.message) for item in caught)
    assert not [item for item in recwarn if issubclass(item.category, BasemapWarning)]

    # At most one request, to the configured source; never a second service.
    expected = {None: "CartoDB.Positron" if key else None, "carto": None, "osm": "OpenStreetMap.Mapnik"}
    assert [s["name"] for s in sources] == ([expected[explicit]] if expected[explicit] else [])
    # Without tiles, the packaged Natural Earth background is drawn.
    natural_earth = _share_of_color(path, NATURAL_EARTH_STYLE["land"]) > 0.1
    assert natural_earth == (warning is not None)
    captured = capsys.readouterr()
    assert "test-only-key" not in captured.out + captured.err


@needs_contextily
@pytest.mark.parametrize("explicit", ["osm", "carto"])
def test_tile_requests_identify_gasnetsim_and_cache(monkeypatch, tmp_path, explicit):
    import contextily.tile as ctx_tile

    monkeypatch.setenv("CARTO_API_KEY", "test-only-key")
    cache = tmp_path / "cache"
    monkeypatch.setenv("GASNETSIM_TILE_CACHE", str(cache))
    agent, location = ctx_tile.USER_AGENT, ctx_tile.memory.store_backend.location
    seen = {}

    def add_basemap(ax, **kwargs):
        seen["agent"] = ctx_tile.USER_AGENT
        seen["location"] = ctx_tile.memory.store_backend.location

    monkeypatch.setattr(plot_functions.ctx, "add_basemap", add_basemap)
    source = {"osm": providers.OpenStreetMap.Mapnik, "carto": providers.CartoDB.Positron}[explicit]
    fig, _ = plot_functions.plot_network_pipeline_flow_results(
        IRELAND, backend="contextily", basemap_provider=source)
    plt.close(fig)
    assert seen["agent"].startswith("GasNetSim/") and "jugit.fz-juelich.de" in seen["agent"]
    if explicit == "osm":
        assert seen["location"] == str(cache)  # persistent
    else:
        assert seen["location"] == ctx_tile.tmpdir  # keyed URLs never in the persistent cache
    # Contextily's own settings are restored.
    assert (ctx_tile.USER_AGENT, ctx_tile.memory.store_backend.location) == (agent, location)


def test_default_tile_cache_location(monkeypatch, tmp_path):
    from GasNetSim.components.utils.basemaps import tile_cache_dir

    monkeypatch.setenv("GASNETSIM_TILE_CACHE", str(tmp_path))
    assert tile_cache_dir() == tmp_path
    monkeypatch.delenv("GASNETSIM_TILE_CACHE")
    assert tile_cache_dir().name == "tiles"


@needs_contextily
@pytest.mark.parametrize("source,persistent", [
    (providers.OpenStreetMap.Mapnik, True),
    ("https://tiles.example.invalid/{z}/{x}/{y}.png?access_token=sample-key", False),
    (TileProvider(name="custom", attribution="test",
                  url="https://tiles.example.invalid/{token}/{z}/{x}/{y}.png",
                  token="sample-key"), False),
])
def test_tile_cache_metadata(offline, monkeypatch, tmp_path, source, persistent):
    """Only the public OSM template can write tile URLs to persistent storage."""
    import contextily.tile as tile
    from GasNetSim.components.utils.basemaps import tile_request_settings

    def fake_tile(tile_url, *args, **kwargs):
        return np.zeros((2, 2, 4), dtype=np.uint8)

    monkeypatch.setattr(tile, "_fetch_tile", fake_tile)
    cache = tmp_path / "persistent"
    monkeypatch.setenv("GASNETSIM_TILE_CACHE", str(cache))
    with tile_request_settings(source):
        tile.bounds2img(7.50, 51.25, 7.60, 51.30, zoom=5, ll=True, source=source)
    records = list(cache.rglob("metadata.json"))
    assert all(b"sample-key" not in p.read_bytes() for p in records)
    assert bool(records) == persistent


# xyzservices 2026.9 and later define CARTO providers with a key placeholder:
# url "...png?key={apikey}" and apikey "<insert your API key here>".
CARTO_TEMPLATES = {
    "without key parameter": TileProvider(
        name="CartoDB.Positron", attribution="(C) OpenStreetMap contributors (C) CARTO",
        url="https://{s}.basemaps.cartocdn.com/{variant}/{z}/{x}/{y}{r}.png",
        subdomains="abcd", variant="light_all"),
    "with apikey placeholder": TileProvider(
        name="CartoDB.Positron", attribution="(C) OpenStreetMap contributors (C) CARTO",
        url="https://{s}.basemaps.cartocdn.com/{variant}/{z}/{x}/{y}{r}.png?key={apikey}",
        subdomains="abcd", variant="light_all", apikey="<insert your API key here>"),
}


@pytest.mark.parametrize("template", CARTO_TEMPLATES)
def test_carto_provider_formats_receive_the_key(monkeypatch, template):
    monkeypatch.setenv("CARTO_API_KEY", "test key&?+")
    source = CARTO_TEMPLATES[template]
    original = dict(source)
    provider = configure_carto_basemap(source)
    url = provider.build_url(x=1, y=2, z=3)  # raises while a placeholder is unfilled
    assert url.startswith("https://a.basemaps.cartocdn.com/light_all/3/1/2")
    assert parse_qs(urlsplit(url).query) == {"key": ["test key&?+"]}
    assert not provider.requires_token()
    assert "apikey" not in provider
    assert dict(source) == original  # the given provider is not modified


@pytest.mark.parametrize("template", CARTO_TEMPLATES)
def test_carto_provider_formats_without_key_raise(monkeypatch, template):
    monkeypatch.delenv("CARTO_API_KEY", raising=False)
    with pytest.raises(CartoKeyError):
        configure_carto_basemap(CARTO_TEMPLATES[template])


def test_filled_apikey_field_is_an_existing_key(monkeypatch):
    monkeypatch.setenv("CARTO_API_KEY", "environment")
    filled = CARTO_TEMPLATES["with apikey placeholder"](apikey="mine")
    assert configure_carto_basemap(filled) is filled
    assert parse_qs(urlsplit(filled.build_url()).query)["key"] == ["mine"]
    replaced = configure_carto_basemap(filled, api_key="explicit")
    assert parse_qs(urlsplit(replaced.build_url()).query)["key"] == ["explicit"]
    http = filled.copy()
    http["url"] = http["url"].replace("https://", "http://")
    with pytest.raises(ValueError, match="HTTPS"):
        configure_carto_basemap(http)


@needs_contextily
def test_plot_sends_key_with_placeholder_provider(monkeypatch, recwarn):
    monkeypatch.setenv("CARTO_API_KEY", "test-only-key")
    urls = []

    def add_basemap(ax, **kwargs):
        urls.append(kwargs["source"].build_url(x=1, y=2, z=3))

    monkeypatch.setattr(plot_functions.ctx, "add_basemap", add_basemap)
    fig, _ = plot_functions.plot_network_pipeline_flow_results(
        IRELAND, backend="contextily", basemap_provider=CARTO_TEMPLATES["with apikey placeholder"])
    plt.close(fig)
    assert [parse_qs(urlsplit(u).query)["key"] for u in urls] == [["test-only-key"]]
    assert not [w for w in recwarn if issubclass(w.category, BasemapWarning)]
