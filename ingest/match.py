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


def _split_multilabel_roads(
    geo_features: list[GeoFeature], geo_labels: list[GeoLabel]
) -> list[GeoFeature]:
    """
    Pre-pass: when a single road LineString has multiple road_number labels
    along its length (e.g. a long FR 172 corridor labeled '172A','172M','172E'
    in different sections), split the road at the midpoints between adjacent
    labels so each section gets one label.

    Without this, the matcher's first-write-wins semantics would assign the
    whole 9.6km line to just one of the labels, and downstream queries that
    measure 'length of road near a lake' over-count by an order of magnitude.

    Algorithm:
      1. For each road feature, collect road_number labels within ROAD_LABEL_TOL.
      2. If <=1 label, leave the feature alone.
      3. Otherwise project each label onto the line, sort by arc-length, split
         at midpoints between adjacent projections, return the original road
         replaced by N sub-segments. Each sub-segment inherits all of the
         original feature's metadata (kind, subkind, source_layer, etc.).
    """
    # Build line shapes for road/trail features only.
    road_kinds = ("road", "trail")
    line_idx = []
    lines = []
    for i, f in enumerate(geo_features):
        if f.kind in road_kinds and f.geometry_type == "polyline" and len(f.proj_points) >= 2:
            try:
                lines.append(LineString(f.proj_points))
                line_idx.append(i)
            except Exception:
                pass
    if not lines:
        return list(geo_features)

    label_pts = [Point(l.proj_xy) for l in geo_labels if l.kind == "road_number"]
    label_texts = [l.text for l in geo_labels if l.kind == "road_number"]
    if not label_pts:
        return list(geo_features)

    # For each road, find labels within tol. We use a label-side STRtree so the
    # per-road query is O(k log n) instead of O(n*m).
    from shapely.strtree import STRtree as _ST
    label_tree = _ST(label_pts)

    out: list[GeoFeature] = list(geo_features)
    # We replace entries in-place (set to None then filter) so other indices
    # stay valid during the loop.
    for li, line in zip(line_idx, lines):
        f = out[li]
        if f is None:
            continue
        # buffer the line by tol once; query the label tree for hits inside.
        try:
            buf = line.buffer(ROAD_LABEL_TOL)
        except Exception:
            continue
        local_label_idx = [int(j) for j in label_tree.query(buf)]
        # Tighten: only labels whose distance to *the line* is within tol.
        hits = []
        for j in local_label_idx:
            d = label_pts[j].distance(line)
            if d <= ROAD_LABEL_TOL:
                hits.append((line.project(label_pts[j]), j, d))
        if len(hits) < 2:
            continue
        # Sort by arc-length along the road.
        hits.sort()
        # Discard near-duplicate labels (same text) at very close arc positions
        # to avoid splitting at a 1m gap.
        dedup = [hits[0]]
        for h in hits[1:]:
            if h[0] - dedup[-1][0] >= 50.0:  # need at least 50m between labels
                dedup.append(h)
        if len(dedup) < 2:
            continue

        # Split positions: midpoints between adjacent label arc-positions.
        splits = []
        for k in range(len(dedup) - 1):
            splits.append((dedup[k][0] + dedup[k+1][0]) / 2)
        cut_points = [0.0] + splits + [line.length]

        new_feats: list[GeoFeature] = []
        for k in range(len(cut_points) - 1):
            a, b = cut_points[k], cut_points[k+1]
            if b - a < 1.0:
                continue
            sub = _line_substring(line, a, b)
            if sub is None or sub.length < 1.0:
                continue
            sub_proj = list(sub.coords)
            # Re-derive WGS84 by linear interpolation against the original
            # parallel proj/wgs84 point arrays. Cheap and safe because both
            # arrays were georeferenced from the same affine.
            sub_wgs = _interpolate_wgs(f.proj_points, f.wgs84_points, sub_proj)
            new_feats.append(
                GeoFeature(
                    kind=f.kind, subkind=f.subkind, source_layer=f.source_layer,
                    geometry_type=f.geometry_type, style=f.style, seqno=f.seqno,
                    proj_points=sub_proj, wgs84_points=sub_wgs,
                )
            )
        if not new_feats:
            continue
        # Replace the original feature with the first new segment, append the
        # rest at the end. Preserves original index order roughly.
        out[li] = new_feats[0]
        out.extend(new_feats[1:])

    return [f for f in out if f is not None]


def _line_substring(line: LineString, start_arc: float, end_arc: float) -> LineString | None:
    """Cut a LineString to the arc-length interval [start_arc, end_arc]."""
    if start_arc < 0: start_arc = 0.0
    if end_arc > line.length: end_arc = line.length
    if end_arc - start_arc <= 0:
        return None
    coords = list(line.coords)
    out_pts: list[tuple[float, float]] = []
    accum = 0.0
    for j in range(len(coords) - 1):
        seg = LineString([coords[j], coords[j+1]])
        L = seg.length
        if accum + L < start_arc:
            accum += L
            continue
        if accum >= end_arc:
            break
        a_local = max(start_arc - accum, 0.0)
        b_local = min(end_arc - accum, L)
        if a_local > 0:
            t0 = a_local / L
            p0 = (
                coords[j][0] + t0 * (coords[j+1][0] - coords[j][0]),
                coords[j][1] + t0 * (coords[j+1][1] - coords[j][1]),
            )
        else:
            p0 = coords[j]
        if not out_pts or out_pts[-1] != p0:
            out_pts.append(p0)
        if b_local < L:
            t1 = b_local / L
            p1 = (
                coords[j][0] + t1 * (coords[j+1][0] - coords[j][0]),
                coords[j][1] + t1 * (coords[j+1][1] - coords[j][1]),
            )
            out_pts.append(p1)
        else:
            out_pts.append(coords[j+1])
        accum += L
    if len(out_pts) < 2:
        return None
    try:
        return LineString(out_pts)
    except Exception:
        return None


def _interpolate_wgs(
    proj_pts: list[tuple[float, float]],
    wgs_pts: list[tuple[float, float]],
    sub_proj: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Map each split-line proj point back to a WGS84 point by walking the
    original parallel arrays. The two arrays share length and ordering, so we
    locate each sub_proj point on the original poly-line by arc-length and
    interpolate the corresponding WGS84 segment at the same fraction."""
    if not proj_pts or not wgs_pts or len(proj_pts) != len(wgs_pts):
        return []
    # Precompute cumulative arc length on proj side.
    cum = [0.0]
    for i in range(1, len(proj_pts)):
        dx = proj_pts[i][0] - proj_pts[i-1][0]
        dy = proj_pts[i][1] - proj_pts[i-1][1]
        cum.append(cum[-1] + (dx*dx + dy*dy) ** 0.5)
    total = cum[-1]
    if total <= 0:
        return [wgs_pts[0]] * len(sub_proj)

    def _arc_of(pt):
        # Walk segments, find foot-of-perpendicular projection, return arc.
        best_arc = 0.0
        best_d2 = float("inf")
        for i in range(len(proj_pts) - 1):
            x0, y0 = proj_pts[i]
            x1, y1 = proj_pts[i+1]
            dx, dy = x1 - x0, y1 - y0
            L2 = dx*dx + dy*dy
            if L2 == 0:
                continue
            t = ((pt[0] - x0) * dx + (pt[1] - y0) * dy) / L2
            t = max(0.0, min(1.0, t))
            fx, fy = x0 + t*dx, y0 + t*dy
            d2 = (pt[0]-fx)**2 + (pt[1]-fy)**2
            if d2 < best_d2:
                best_d2 = d2
                best_arc = cum[i] + t * (cum[i+1] - cum[i])
        return best_arc

    out: list[tuple[float, float]] = []
    for pt in sub_proj:
        arc = _arc_of(pt)
        # find segment k where cum[k] <= arc <= cum[k+1]
        k = 0
        for i in range(len(cum) - 1):
            if cum[i] <= arc <= cum[i+1]:
                k = i; break
        seg_len = cum[k+1] - cum[k]
        t = 0.0 if seg_len == 0 else (arc - cum[k]) / seg_len
        wx0, wy0 = wgs_pts[k]
        wx1, wy1 = wgs_pts[k+1]
        out.append((wx0 + t*(wx1 - wx0), wy0 + t*(wy1 - wy0)))
    return out


def match_labels_to_features(
    geo_features: list[GeoFeature], geo_labels: list[GeoLabel]
) -> MatchResult:
    geo_features = _split_multilabel_roads(geo_features, geo_labels)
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
