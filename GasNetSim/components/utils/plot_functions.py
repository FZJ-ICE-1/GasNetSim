#   #!/usr/bin/env python
#   -*- coding: utf-8 -*-
#   ******************************************************************************
#     Copyright (c) 2024.
#     Developed by Yifei Lu
#     Last change on 8/22/24, 9:39 AM
#     Last change by yifei
#    *****************************************************************************
import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
import matplotlib.pyplot as plt
from shapely import wkt
from matplotlib.patches import FancyArrowPatch
from scipy.spatial import distance
import pickle
from matplotlib.collections import LineCollection
from shapely.geometry import LineString
import matplotlib
from matplotlib.collections import PatchCollection
import warnings

from pyproj import CRS, Transformer

from .basemaps import (
    BasemapWarning,
    CartoKeyError,
    add_naturalearth_background,
    add_naturalearth_to_cartopy,
    configure_carto_basemap,
    default_tile_provider,
    tile_request_settings,
    warn_tile_failure,
)

# Optional imports for different backends
try:
    import cartopy.crs as ccrs
    CARTOPY_AVAILABLE = True
except ImportError:
    CARTOPY_AVAILABLE = False

BACKENDS = ("auto", "naturalearth", "shapefile", "cartopy", "contextily", "basic")
_BACKEND_LABELS = {"naturalearth": "Natural Earth", "shapefile": "Shapefile",
                   "cartopy": "Cartopy", "contextily": "Contextily", "basic": "Basic"}

try:
    import contextily as ctx
    CONTEXTILY_AVAILABLE = True
except ImportError:
    CONTEXTILY_AVAILABLE = False


def read_and_convert_shapefile(shapefile_path: Path, crs=4326) -> gpd.GeoDataFrame:
    _shape_gdf = gpd.read_file(shapefile_path)
    print(_shape_gdf.crs)
    if _shape_gdf.crs is None:
        _shape_gdf_in_desired_crs = _shape_gdf.set_crs(
            epsg=crs, inplace=True
        )  # set crs to desired crs
    else:
        _shape_gdf_in_desired_crs = _shape_gdf.to_crs(epsg=crs)
    return _shape_gdf_in_desired_crs


def assign_pipeline_geometry(pipeline):
    if (
        pipeline.inlet.longitude is not None
        and pipeline.inlet.latitude is not None
        and pipeline.outlet.longitude is not None
        and pipeline.outlet.latitude is not None
    ):
        pipeline.geometry = LineString(
            [
                (pipeline.inlet.longitude, pipeline.inlet.latitude),
                (pipeline.outlet.longitude, pipeline.outlet.latitude),
            ]
        )
    return pipeline


def plot_network_pipeline_flow_results(network, backend="auto", shapefile_path=None, 
                                       basemap_provider=None, crs=4326, 
                                       cartopy_projection=None, figsize=(10, 8), 
                                       pipeline_color="#FABE50", alpha=1.0, 
                                       line_width_scale=1.0, min_line_width=0.5,
                                       margin_factor=0.2, basemap_style=None, **kwargs):
    """
    Plot network pipeline flow results with multiple backend options.

    The default background is a packaged copy of Natural Earth: plotting with
    ``backend="auto"`` never requests online map tiles.

    Parameters:
    -----------
    network : Network
        The gas network object containing pipelines and flow data
    backend : str, default "auto"
        "auto": the shapefile if ``shapefile_path`` exists, otherwise "naturalearth".
        "naturalearth": packaged Natural Earth countries and lakes (offline).
        "shapefile": your own GIS data from ``shapefile_path``.
        "cartopy": packaged Natural Earth in a Cartopy projection (offline).
        "contextily": online raster tiles (OpenStreetMap, or CARTO with a key).
        "basic": pipelines only, without a background.
    shapefile_path : Path, optional
        Path to shapefile for background (required for "shapefile" backend)
    basemap_provider : str or xyzservices.TileProvider, optional
        Tile source of the "contextily" backend, e.g.
        contextily.providers.OpenStreetMap.Mapnik. Defaults to CARTO Positron
        when CARTO_API_KEY is set. CARTO sources receive CARTO_API_KEY, over
        HTTPS only. Without a source, or if its tiles cannot be loaded, the
        Natural Earth background is drawn instead.
    crs : int, default 4326
        Coordinate reference system EPSG code
    cartopy_projection : cartopy.crs projection, optional
        Cartopy projection to use (defaults to PlateCarree)
    basemap_style : dict, optional
        Colours of the Natural Earth background ("land", "water", "border",
        "border_width"); see ``basemaps.NATURAL_EARTH_STYLE``.
    figsize : tuple, default (10, 8)
        Figure size in inches
    pipeline_color : str, default "#FABE50"
        Color for pipeline lines
    alpha : float, default 1.0
        Transparency for pipeline lines
    line_width_scale : float, default 1.0
        Scaling factor for line widths based on flow rates
    min_line_width : float, default 0.5
        Minimum line width for pipelines
    margin_factor : float, default 0.2
        Margin as fraction of coordinate range (0.2 = 20% of range on each side)
    **kwargs
        Additional arguments passed to plotting functions
        
    Returns:
    --------
    fig, ax : matplotlib figure and axes objects
    """
    
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose one of {', '.join(BACKENDS)}.")
    if shapefile_path is not None:
        shapefile_path = Path(shapefile_path)

    # The automatic choice never uses online tiles.
    if backend == "auto":
        backend = "shapefile" if shapefile_path and shapefile_path.exists() else "naturalearth"

    # Validate backend availability
    if backend == "cartopy" and not CARTOPY_AVAILABLE:
        warnings.warn("Cartopy not available, falling back to the Natural Earth background")
        backend = "naturalearth"
    if backend == "contextily" and not CONTEXTILY_AVAILABLE:
        warnings.warn("Contextily not available, falling back to the Natural Earth background")
        backend = "naturalearth"
    if backend == "shapefile" and (not shapefile_path or not shapefile_path.exists()):
        warnings.warn("Shapefile not found, falling back to the Natural Earth background")
        backend = "naturalearth"

    # Prepare pipeline data
    pipeline_flows = [p.flow_rate for p in network.pipelines.values()]
    
    # Assign geometry to pipelines
    for pipeline in network.pipelines.values():
        pipeline = assign_pipeline_geometry(pipeline)
    
    # Filter pipelines with valid geometry
    valid_pipelines = [(idx, pipe) for idx, pipe in network.pipelines.items() 
                      if hasattr(pipe, 'geometry') and isinstance(pipe.geometry, LineString)]
    
    if not valid_pipelines:
        raise ValueError("No pipelines have valid geometry (longitude/latitude coordinates)")
    
    # Prepare line data
    lines = []
    colors = []
    linewidths = []
    
    for idx, pipe in valid_pipelines:
        x, y = pipe.geometry.xy
        lines.append(np.column_stack((x, y)))
        colors.append((*matplotlib.colors.to_rgb(pipeline_color), alpha))
        # Scale linewidth based on flow rate (with configurable scaling and minimum)
        flow_rate = pipe.flow_rate if pipe.flow_rate else 0
        linewidth = max(abs(flow_rate) * line_width_scale / 10, min_line_width)
        linewidths.append(linewidth)
    
    # Cartopy places longitude/latitude in its projection: convert projected input.
    extent_crs = crs
    if backend == "cartopy" and not CRS.from_user_input(crs).equals(CRS.from_epsg(4326)):
        to_lonlat = Transformer.from_crs(crs, 4326, always_xy=True).transform
        lines = [np.column_stack(to_lonlat(line[:, 0], line[:, 1])) for line in lines]
        extent_crs = 4326

    # Map extent: pipeline coordinates with a configurable margin
    all_coords = np.concatenate(lines)
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)
    x_span, y_span = x_max - x_min, y_max - y_min
    if x_span == 0 and y_span == 0:  # a single location: 1 degree or 100 km wide
        x_margin = y_margin = 0.5 if CRS.from_user_input(extent_crs).is_geographic else 50e3
    else:  # a straight north-south or east-west network: as wide as it is long
        x_margin = margin_factor * (x_span or y_span)
        y_margin = margin_factor * (y_span or x_span)
        if x_span == 0:
            x_margin += 0.5 * y_span
        if y_span == 0:
            y_margin += 0.5 * x_span
    extent = (x_min - x_margin, x_max + x_margin, y_min - y_margin, y_max + y_margin)

    # Create figure based on backend
    if backend == "naturalearth":
        fig, ax = plt.subplots(figsize=figsize)
        add_naturalearth_background(ax, extent, crs=crs, style=basemap_style)

    elif backend == "cartopy":
        projection = cartopy_projection or ccrs.PlateCarree()
        fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': projection})
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        # Packaged Natural Earth instead of cartopy.feature, which downloads on first use
        add_naturalearth_to_cartopy(ax, extent, style=basemap_style)
        ax.gridlines(draw_labels=True, alpha=0.3)

    elif backend == "shapefile":
        fig, ax = plt.subplots(figsize=figsize)
        
        # Load and plot shapefile
        shape_gdf = read_and_convert_shapefile(shapefile_path, crs=crs)
        shape_gdf.plot(ax=ax, color="gray", edgecolor="gray", alpha=0.1)
        
    elif backend == "contextily":
        fig, ax = plt.subplots(figsize=figsize)
        
        # Create a GeoDataFrame from pipeline coordinates for extent calculation
        if lines:
            all_coords = np.concatenate(lines)
            # Convert to Web Mercator for contextily
            gdf_points = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(all_coords[:, 0], all_coords[:, 1]),
                crs=f"EPSG:{crs}"
            )
            gdf_points = gdf_points.to_crs(epsg=3857)  # Web Mercator
            
            # Set axis limits with configurable margin
            bounds = gdf_points.total_bounds
            x_range = bounds[2] - bounds[0]  # max_x - min_x
            y_range = bounds[3] - bounds[1]  # max_y - min_y
            x_margin = margin_factor * x_range
            y_margin = margin_factor * y_range
            ax.set_xlim(bounds[0] - x_margin, bounds[2] + x_margin)
            ax.set_ylim(bounds[1] - y_margin, bounds[3] + y_margin)
            
            # One tile source, requested once. CARTO gets its key without
            # modifying shared providers or logging URLs. Any failure falls back
            # to the packaged Natural Earth background, never to another service.
            provider = None
            fallback = "Using the Natural Earth background instead."
            try:
                if basemap_provider is not None:
                    provider = configure_carto_basemap(basemap_provider)
                else:
                    provider = default_tile_provider()
                    if provider is None:
                        warnings.warn(
                            "No tile source configured: set CARTO_API_KEY, or pass basemap_provider "
                            "(e.g. contextily.providers.OpenStreetMap.Mapnik). " + fallback,
                            BasemapWarning)
            except CartoKeyError as error:
                warnings.warn(f"{error} {fallback}", BasemapWarning)

            basemap_loaded = False
            if provider is not None:
                try:
                    with tile_request_settings(provider):
                        ctx.add_basemap(ax, crs=gdf_points.crs, source=provider, alpha=0.7)
                    basemap_loaded = True
                except Exception as error:
                    warn_tile_failure(provider, error)

            if not basemap_loaded:
                add_naturalearth_background(ax, (*ax.get_xlim(), *ax.get_ylim()), crs=3857,
                                            style=basemap_style)
        else:
            backend = "basic"
    
    if backend == "basic":
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_facecolor('lightgray')
    
    # Add pipeline lines
    if lines:
        # For contextily, convert coordinates to Web Mercator
        if backend == "contextily" and CONTEXTILY_AVAILABLE:
            converted_lines = []
            for line in lines:
                gdf_line = gpd.GeoDataFrame(
                    geometry=[LineString(line)], crs=f"EPSG:{crs}"
                ).to_crs(epsg=3857)
                converted_coords = np.array(gdf_line.geometry.iloc[0].coords)
                converted_lines.append(converted_coords)
            lines = converted_lines
        
        # Cartopy: the coordinates are longitude/latitude, whatever the map projection
        if backend == "cartopy":
            kwargs = {"transform": ccrs.PlateCarree(), **kwargs}

        # Create LineCollection
        lc = LineCollection(lines, colors=colors, linewidths=linewidths, **kwargs)
        ax.add_collection(lc)
    
    # Style the plot
    if backend not in ["cartopy", "contextily"]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.get_xaxis().set_ticks([])
        ax.get_yaxis().set_ticks([])
    
    # Add title with backend info
    title = f"Gas Network Pipeline Flow Results ({_BACKEND_LABELS[backend]} Backend)"
    ax.set_title(title, fontsize=12, pad=20)
    
    # Add colorbar or legend if flow rates vary significantly
    if len(set(pipeline_flows)) > 1:
        # Create a simple legend showing flow rate ranges
        from matplotlib.lines import Line2D
        flow_min, flow_max = min(pipeline_flows), max(pipeline_flows)
        legend_elements = [
            Line2D([0], [0], color=pipeline_color, lw=max(flow_min/10, 0.5), 
                  label=f'Min flow: {flow_min:.1f} sm³/s'),
            Line2D([0], [0], color=pipeline_color, lw=max(flow_max/10, 0.5), 
                  label=f'Max flow: {flow_max:.1f} sm³/s')
        ]
        ax.legend(handles=legend_elements, loc='upper right', framealpha=0.8)
    
    plt.tight_layout()
    
    return fig, ax
