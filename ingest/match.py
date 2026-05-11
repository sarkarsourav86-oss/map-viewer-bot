"""
Stage 5 of MVUM ingestion: match labels to features.

For each classified label, find the nearest geometry in the matching feature
family (in projected meters) and stamp the label's text onto that feature.

Pairings:
    road_number    -> nearest road/trail/road_short line within ROAD_LABEL_TOL
    highway_shield -> nearest road (any highway-class subkind)
    place_name     -> nearest lake polygon, else nearest river/boundary, else
                      keep as an unattached point label

We use shapely STRtree for an R-Tree-style nearest-neighbor lookup. Distance
is measured in the *projected* CRS (meters), so the 30-m tolerance is real.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from ingest.inventory import build_inventory
from ingest.extract import extract_features
from ingest.georef import GeoFeature, GeoLabel, georeference
from ingest.text import extract_labels


# Maximum distance (in projected meters) a label can be from a feature and
# still be considered "this label refers to that feature."
ROAD_LABEL_TOL = 200.0     # labels are sometimes offset to clearer space
PLACE_LABEL_TOL = 250.0    # lakes are larger; tolerate label-to-shore distance
HIGHWAY_LABEL_TOL = 200.0  # highways are sparser


# Road class -> precedence rank. When a label is equidistant to multiple roads,
# prefer the higher-rank subkind (matches MVUM cartographic convention).
ROAD_SUBKIND_RANK = {
    "interstate": 6,
    "highway": 5,
    "highway_legal": 4,
    "all_vehicles": 4,
    "highway_casing": 3,
    "other_public_road": 2,
    "short_route": 2,
    "vehicle_50_or_less": 1,
    "wheeled_50_or_less": 1,
}


@dataclass
class MatchResult:
    geo_features: list[GeoFeature]
    geo_labels: list[GeoLabel]
    # Per-feature derived attributes
    feature_attrs: list[dict]


def _build_shapely_geometries(geo_features: list[GeoFeature]) -> list:
    """Build a parallel list of shapely objects in the projected CRS."""
    shapes = []
    for f in geo_features:
        pts = f.proj_points
        if len(pts) < 2:
            shapes.append(None)
            continue
        try:
            if f.geometry_type == "polygon" and len(pts) >= 3:
                geom = Polygon(pts)
                if not geom.is_valid:
                    geom = geom.buffer(0)
            else:
                geom = LineString(pts)
        except Exception:
            geom = None
        shapes.append(geom)
    return shapes


def match_labels_to_features(
    geo_features: list[GeoFeature], geo_labels: list[GeoLabel]
) -> MatchResult:
    shapes = _build_shapely_geometries(geo_features)

    # Indexes per family
    road_kinds = ("road", "trail")
    road_indices = [i for i, f in enumerate(geo_features) if f.kind in road_kinds and shapes[i] is not None]
    place_indices = [i for i, f in enumerate(geo_features) if f.kind == "lake" and shapes[i] is not None]
    highway_subkinds = ("highway", "interstate", "highway_casing")
    highway_indices = [
        i for i, f in enumerate(geo_features)
        if f.kind == "road" and f.subkind in highway_subkinds and shapes[i] is not None
    ]

    road_tree = STRtree([shapes[i] for i in road_indices]) if road_indices else None
    place_tree = STRtree([shapes[i] for i in place_indices]) if place_indices else None
    highway_tree = STRtree([shapes[i] for i in highway_indices]) if highway_indices else None

    # One mutable attrs dict per feature, to be filled with name/road_number/...
    feature_attrs: list[dict] = [{} for _ in geo_features]

    for lab in geo_labels:
        pt = Point(lab.proj_xy)
        if lab.kind == "road_number" and road_tree is not None:
            i = _nearest_within(road_tree, road_indices, shapes, pt, ROAD_LABEL_TOL,
                                rank_by=lambda idx: ROAD_SUBKIND_RANK.get(geo_features[idx].subkind, 0))
            if i is not None:
                feature_attrs[i].setdefault("road_number", lab.text)
                feature_attrs[i].setdefault("name", lab.text)
                feature_attrs[i].setdefault("label_confidence_m", pt.distance(shapes[i]))
        elif lab.kind == "highway_shield" and highway_tree is not None:
            i = _nearest_within(highway_tree, highway_indices, shapes, pt, HIGHWAY_LABEL_TOL)
            if i is not None:
                feature_attrs[i].setdefault("name", lab.text)
                feature_attrs[i].setdefault("label_confidence_m", pt.distance(shapes[i]))
        elif lab.kind == "place_name" and place_tree is not None:
            i = _nearest_within(place_tree, place_indices, shapes, pt, PLACE_LABEL_TOL)
            if i is not None:
                # A lake can have several labels (e.g. 'Lake', 'Stuart Lake'); keep
                # the longest one as canonical.
                cur = feature_attrs[i].get("name")
                if cur is None or len(lab.text) > len(cur):
                    feature_attrs[i]["name"] = lab.text
                feature_attrs[i].setdefault("label_confidence_m", pt.distance(shapes[i]))

    return MatchResult(geo_features=geo_features, geo_labels=geo_labels, feature_attrs=feature_attrs)


def _nearest_within(
    tree: STRtree,
    index_map: list[int],
    shapes: list,
    pt: Point,
    tol_m: float,
    rank_by=None,
):
    """
    Find the index (into geo_features) of the nearest geometry within tol_m,
    breaking ties using rank_by(orig_index) descending. Returns None if no
    geometry is within tol_m.
    """
    if not index_map:
        return None
    # STRtree.query returns nearby indices into the *tree*'s input list.
    # shapely 2.x exposes .nearest(pt) returning the index of the closest.
    nearest_local = tree.nearest(pt)
    if nearest_local is None:
        return None
    candidates = [int(nearest_local)] if not isinstance(nearest_local, (list, tuple)) else list(nearest_local)
    # Also consider all geometries within tol_m for tie-breaking.
    near = tree.query(pt.buffer(tol_m))
    for c in near:
        c = int(c)
        if c not in candidates:
            candidates.append(c)
    best = None
    best_d = float("inf")
    best_rank = -1
    for c in candidates:
        orig = index_map[c]
        s = shapes[orig]
        if s is None:
            continue
        d = pt.distance(s)
        if d > tol_m:
            continue
        rk = rank_by(orig) if rank_by else 0
        if d < best_d - 0.01 or (abs(d - best_d) < 0.01 and rk > best_rank):
            best = orig
            best_d = d
            best_rank = rk
    return best


# ============================================================
# CLI / smoke-test
# ============================================================
def _summarize(result: MatchResult) -> None:
    feats = result.geo_features
    attrs = result.feature_attrs
    named = sum(1 for a in attrs if a.get("name"))
    with_road_num = sum(1 for a in attrs if a.get("road_number"))
    print(f"Features:                    {len(feats):,}")
    print(f"Features that received name: {named:,}")
    print(f"  of which road numbers:     {with_road_num:,}")
    print()
    # Show some labeled roads
    labeled_roads = [(i, f, a) for i, (f, a) in enumerate(zip(feats, attrs))
                     if a.get("road_number")]
    labeled_roads.sort(key=lambda t: t[2].get("label_confidence_m", 999))
    print("Sample labeled roads (closest-match-first):")
    for _, f, a in labeled_roads[:15]:
        rn = a.get("road_number")
        d = a.get("label_confidence_m", -1)
        # Compute the centroid lon/lat
        from shapely.geometry import LineString as LS
        try:
            mid = LS(f.wgs84_points).interpolate(0.5, normalized=True)
            ll = f"({mid.y:.4f}, {mid.x:.4f})"
        except Exception:
            ll = "n/a"
        print(f"  {rn!r:8s}  subkind={f.subkind:18s}  dist_to_label={d:5.1f}m  midpoint={ll}")
    print()
    labeled_lakes = [(f, a) for (f, a) in zip(feats, attrs) if f.kind == "lake" and a.get("name")]
    print(f"Labeled lakes: {len(labeled_lakes)}")
    for f, a in labeled_lakes[:10]:
        print(f"  {a['name']!r}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m ingest.match <path-to-geopdf>", file=sys.stderr)
        return 2
    inv = build_inventory(argv[1])
    feats = extract_features(inv)
    labs = extract_labels(inv)
    gf, gl = georeference(inv, feats, labs)
    result = match_labels_to_features(gf, gl)
    _summarize(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
