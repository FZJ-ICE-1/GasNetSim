"""Rebuild GasNetSim's packaged Natural Earth background from the official archives.

Usage, from the repository root:

    uv run python tools/build_naturalearth_basemap.py DOWNLOAD_DIR

DOWNLOAD_DIR must contain the two archives listed in SOURCES, downloaded from
https://www.naturalearthdata.com (or https://naciscdn.org/naturalearth/). The
script checks their SHA-256 digests, keeps only the geometry and a few name
columns, and writes GasNetSim/data/naturalearth/ne_50m.gpkg (a GeoPackage with
the layers "country" and "lake") together with naturalearth.json (versions,
sources and digests). The GeoPackage is read with pyogrio, which GeoPandas
always installs, and can be opened in any GIS. With the same archives and GDAL
version, the output is byte-identical.

To update the data to a newer Natural Earth release, download the new
archives, replace the digests in SOURCES, rerun this script and the tests, and
note the new version in CHANGELOG.md.
"""

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pyogrio

SOURCES = {
    "country": {
        "archive": "ne_50m_admin_0_countries.zip",
        "url": "https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip",
        "sha256": "5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139",
        "columns": {"NAME": "name", "ADM0_A3": "adm0_a3"},
    },
    "lake": {
        "archive": "ne_50m_lakes.zip",
        "url": "https://naciscdn.org/naturalearth/50m/physical/ne_50m_lakes.zip",
        "sha256": "f28d42c286d96b57a17aac2cbeb432f8c65532c20063495711fbc64e24666df3",
        "columns": {"name": "name"},
    },
}

OUTPUT = Path(__file__).resolve().parents[1] / "GasNetSim" / "data" / "naturalearth"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_layer(directory, layer, spec):
    archive = Path(directory) / spec["archive"]
    digest = sha256(archive)
    if digest != spec["sha256"]:
        raise SystemExit(f"{archive.name}: SHA-256 {digest} does not match {spec['sha256']}.")
    stem = archive.stem
    with zipfile.ZipFile(archive) as z:
        version = z.read(f"{stem}.VERSION.txt").decode().strip()
    gdf = gpd.read_file(f"zip://{archive}!{stem}.shp")
    gdf = gdf.to_crs(epsg=4326)
    gdf = gdf[list(spec["columns"]) + ["geometry"]].rename(columns=spec["columns"])
    return gdf, version


def main(directory):
    # Fixed timestamp in the GeoPackage metadata, for a reproducible file.
    os.environ["OGR_CURRENT_DATE"] = "2000-01-01T00:00:00.000Z"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "ne_50m.gpkg"
    target.unlink(missing_ok=True)
    provenance = {}
    for layer, spec in SOURCES.items():
        gdf, version = read_layer(directory, layer, spec)
        gdf.to_file(target, layer=layer, driver="GPKG", engine="pyogrio",
                    SPATIAL_INDEX="NO", mode="a" if provenance else "w")
        provenance[layer] = {
            "dataset": Path(spec["archive"]).stem,
            "version": version,
            "url": spec["url"],
            "sha256": spec["sha256"],
            "features": len(gdf),
        }
    meta = {
        "description": "Natural Earth 1:50m countries and lakes, packaged for offline map backgrounds.",
        "license": "Public domain, see https://www.naturalearthdata.com/about/terms-of-use/",
        "file": target.name,
        "sha256": sha256(target),
        "built_with": f"GDAL {pyogrio.__gdal_version_string__}",
        "layers": provenance,
    }
    (OUTPUT / "naturalearth.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Wrote {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
