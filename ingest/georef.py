"""
Stage 4 of MVUM ingestion: georeference.

Apply the page->projected affine (built in inventory.py) to every Feature and
Label, then optionally project to WGS84 (EPSG:4326).

Two outputs are produced per object:
    - proj_points / proj_xy : in the viewport's projected CRS (typically UTM
                              15N, EPSG:26915). This is what we use for
                              spatial math (distance, ST_DWithin) downstream.
    - wgs84_points / wgs84_xy : lon/lat. This is what we store as the canonical
                                geometry in the database.

For the Ely MVUM the projected CRS is EPSG:26915 and the affine fits to ~0.18 m
at the four declared control corners (see verify_affine() in inventory.py).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from pyproj import Transformer

from ingest.inventory import Inventory, build_inventory
from ingest.extract import Feature, extract_features
from ingest.text import Label, extract_labels


@dataclass
class GeoFeature:
    kind: str
    subkind: str
    source_layer: str
    geometry_type: str
    style: tuple
    seqno: int
    # Points in the projected CRS (meters, e.g. UTM 15N).
    proj_points: list[tuple[float, float]] = field(default_factory=list)
    # Points in WGS84 (lon, lat).
    wgs84_points: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class GeoLabel:
    text: str
    kind: str
    font_size: float
    word_count: int
    # Center in projected CRS (meters).
    proj_xy: tuple[float, float] = (0.0, 0.0)
    # Center in WGS84 (lon, lat).
    wgs84_xy: tuple[float, float] = (0.0, 0.0)


def georeference(
    inv: Inventory,
    features: list[Feature],
    labels: list[Label],
) -> tuple[list[GeoFeature], list[GeoLabel]]:
    """
    Apply inventory.affine to every point of every feature and every label
    center, then reproject from the viewport CRS to WGS84 (EPSG:4326).

    Affine is page (pt, bottom-up) -> projected (m). pyproj reprojects to
    WGS84 once we have meters.
    """
    if inv.affine is None or inv.main_epsg is None:
        raise RuntimeError("Inventory has no affine; run inventory.build_inventory() first.")

    affine = inv.affine
    to_wgs84 = Transformer.from_crs(
        f"EPSG:{inv.main_epsg}", "EPSG:4326", always_xy=True
    )

    geo_features: list[GeoFeature] = []
    for f in features:
        proj_pts = [affine.apply(x, y) for (x, y) in f.points]
        # transform expects (x, y); always_xy=True means input/output are (lon, lat) in WGS84
        # i.e. for projected->WGS84: input (easting, northing) -> output (lon, lat)
        if proj_pts:
            xs, ys = zip(*proj_pts)
            lons, lats = to_wgs84.transform(xs, ys)
            wgs_pts = list(zip(lons, lats))
        else:
            wgs_pts = []
        geo_features.append(
            GeoFeature(
                kind=f.kind,
                subkind=f.subkind,
                source_layer=f.source_layer,
                geometry_type=f.geometry_type,
                style=f.style,
                seqno=f.seqno,
                proj_points=proj_pts,
                wgs84_points=wgs_pts,
            )
        )

    geo_labels: list[GeoLabel] = []
    for lab in labels:
        e, n = affine.apply(lab.x, lab.y)
        lon, lat = to_wgs84.transform(e, n)
        geo_labels.append(
            GeoLabel(
                text=lab.text,
                kind=lab.kind,
                font_size=lab.font_size,
                word_count=lab.word_count,
                proj_xy=(e, n),
                wgs84_xy=(lon, lat),
            )
        )

    return geo_features, geo_labels


# ============================================================
# CLI / smoke-test
# ============================================================
def _summarize(geo_features: list[GeoFeature], geo_labels: list[GeoLabel]) -> None:
    if not geo_features and not geo_labels:
        print("(empty)")
        return
    # Min/max envelope of all WGS84 points to confirm we're in the right place
    all_lons: list[float] = []
    all_lats: list[float] = []
    for f in geo_features:
        for lon, lat in f.wgs84_points:
            all_lons.append(lon)
            all_lats.append(lat)
    for lab in geo_labels:
        all_lons.append(lab.wgs84_xy[0])
        all_lats.append(lab.wgs84_xy[1])
    print(f"Features: {len(geo_features):,}  Labels: {len(geo_labels):,}")
    print(f"WGS84 envelope:  lon [{min(all_lons):.4f}, {max(all_lons):.4f}]  "
          f"lat [{min(all_lats):.4f}, {max(all_lats):.4f}]")
    # Show a few road-numbered labels with their lat/lon
    print()
    print("Sample road-number labels with WGS84 coords:")
    rn = [l for l in geo_labels if l.kind == "road_number"]
    for l in rn[:10]:
        print(f"  {l.text!r:10s}  lon={l.wgs84_xy[0]:.5f}  lat={l.wgs84_xy[1]:.5f}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m ingest.georef <path-to-geopdf>", file=sys.stderr)
        return 2
    inv = build_inventory(argv[1])
    feats = extract_features(inv)
    labels = extract_labels(inv)
    geo_feats, geo_labs = georeference(inv, feats, labels)
    _summarize(geo_feats, geo_labs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
