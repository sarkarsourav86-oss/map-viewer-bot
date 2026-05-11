"""
Stage 2 of MVUM ingestion: layer-aware vector extraction.

Walks every drawing in the PDF via PyMuPDF and emits a structured Feature for
each one that:
  - lives in a useful OCG layer (or is unlayered but inside the main viewport),
  - has a recognizable feature kind (road, trail, lake, boundary, etc.),
  - falls inside the main map viewport's page bbox.

Per-feature output (in PDF bottom-up page coordinates, not yet geo-referenced):
    Feature(
      kind:           one of 'road','trail','lake','river','boundary','park',
                      'wilderness','seasonal_overlay','other',
      subkind:        finer label e.g. 'highway','interstate','all_vehicles',...
      source_layer:   original OCG name from the PDF
      geometry_type:  'polyline' | 'polygon' | 'point'
      points:         list of (x,y) tuples in PDF bottom-up pt coords
      style:          (color_tuple, width, dashed) -- for debugging / audit
    )

This is the slowest stage in the pipeline but it's still under a few seconds
even for a 9.4 MB MVUM with 9,780 drawings.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Iterable

import fitz  # PyMuPDF
from shapely.geometry import LineString, Polygon, box as shapely_box
from shapely.ops import unary_union

from ingest.inventory import Inventory, build_inventory


# ============================================================
# Style → vehicle-class classifier (decoded from the MVUM legend)
# ============================================================
#
# All road geometry is in just four OCGs; vehicle class is encoded by stroke
# style. The closest match wins. Colors are normalized to (R,G,B) 0..1 rounded
# to 2 decimals; widths rounded to 2 decimals.
#
# (color, width, dashed) -> (kind, subkind)
ROAD_STYLE_MAP: dict[tuple, tuple[str, str]] = {
    # In the legend the base black 2.0pt stroke is shared by both Highway-Legal
    # and All-Vehicles rows; the overlay (solid-white vs dashed-white) is what
    # distinguishes them. We default the base to 'highway_legal' and let an
    # overlay-pass relabel co-located segments to 'all_vehicles' when a dashed
    # white overlay covers them.
    ((0.0, 0.0, 0.0), 2.0, False): ("road", "highway_legal"),
    ((1.0, 1.0, 1.0), 1.0, True):  ("overlay", "all_vehicles_marker"),
    ((1.0, 1.0, 1.0), 1.0, False): ("overlay", "highway_legal_marker"),
    ((0.8, 0.8, 0.8), 0.75, False): ("road", "other_public_road"),
    ((0.8, 0.8, 0.8), 8.0, False): ("seasonal_overlay", "seasonal"),
    ((0.0, 0.0, 0.0), 1.5, True):  ("trail", "vehicle_50_or_less"),
    ((0.0, 0.0, 0.0), 0.75, True): ("trail", "wheeled_50_or_less"),
    ((0.0, 0.0, 0.0), 0.5, False): ("trail", "all_vehicles"),
    # 0.4pt black solid = "short-route" stroke for road segments under the
    # minimum-length threshold (the MVUM_ShortRoads_20250611 layer). These
    # are real Forest Service roads, just short. Tagged as plain road/short
    # so they're treated like other roads in queries.
    ((0.0, 0.0, 0.0), 0.4, False): ("road", "short_route"),
    ((0.61, 0.61, 0.61), 1.0, False): ("road", "highway_casing"),
    ((0.20, 0.20, 0.20), 1.5, False): ("road", "highway"),
    ((0.0, 0.0, 0.0), 2.5, False): ("road", "interstate"),
}


# ============================================================
# Non-road OCG → feature kind classifier
# ============================================================
#
# These OCG names contain real geometry (verified in discovery). Map each to a
# (kind, subkind). Anything not listed here is ignored unless explicitly opted
# in via INCLUDE_UNLAYERED.
OCG_FEATURE_MAP: dict[str, tuple[str, str]] = {
    "Lakes": ("lake", "lake"),
    "Lakes & Streams": ("lake", "lake_or_stream"),
    "Lake Superior": ("lake", "lake_superior"),
    "Canadian Lakes": ("lake", "canadian_lake"),
    "Lake and River": ("lake", "lake_or_river"),
    "Railways": ("railway", "railway"),
    "BWCA Boundary": ("wilderness", "bwca"),
    "Wilderness 1": ("wilderness", "wilderness"),
    "Superior National Forest Boundary": ("boundary", "nfs"),
    "FS Boundaries": ("boundary", "fs"),
    "Forest Boundary": ("boundary", "forest"),
    "National Forest System Lands": ("nfs_land", "nfs"),
    "Non-Forest Service Lands": ("nfs_land", "non_nfs"),
    # 'Basic Ownership (EDW)' is intentionally OMITTED. In this MVUM it is
    # rendered as a halftone dot-screen pattern (23k+ tiny items per drawing),
    # not as parcel polygons -- extracting it produces 150k+ meaningless dot
    # geometries. The non-NFS land coverage we actually need is supplied by
    # the (misnamed) 'State Park' OCG, which has 4,161 real parcel polygons.
    # The OCG named "State Park" / "State Parks" in this MVUM actually carries
    # the non-NFS-land parcel checkerboard (gray fills), not state parks.
    # Verified empirically: 4,161 identical gray-filled polygons covering the
    # private/non-Forest-Service lands across the whole main map. We surface
    # them as 'nfs_land/non_nfs' so spatial-containment queries like
    # "is this road on public NFS land?" work correctly.
    "State Park": ("nfs_land", "non_nfs"),
    "State Parks": ("nfs_land", "non_nfs"),
    "Minnesota Cities": ("city", "city_polygon"),
    "Campgrounds and TH": ("rec_site", "rec_site"),
    "Recreation Sites INFRA": ("rec_site", "rec_site_infra"),
    "Recreation_InfraRecreationSites_01@EDW_SDE": ("rec_site", "rec_site_infra"),
    "Motorized Trailhead": ("rec_site", "motorized_trailhead"),
    "Picnic Area": ("rec_site", "picnic"),
    "FS CG": ("rec_site", "fs_campground"),
    "CG PicNic TrailH InfoSite": ("rec_site", "rec_site_group"),
    "Township and Range Lines": ("admin", "twp_rng"),
}

# OCG layers that explicitly carry road/trail geometry; we classify these by
# stroke style instead of OCG name. Some layer names include a date suffix
# (e.g. `MVUM_ShortRoads_20250611`) or a per-MVUM variant (e.g.
# `MVUM_ShortRoads_Annotation` on the Isabella MVUM), so we match by prefix
# as well as exact name.
_ROAD_BEARING_EXACT = {
    "Roads - Allowed Use",
    "Trails",
    "Existing Road",
    "Existing Road - Default",
    "All Existing Roads & Trails",
    "Allowed Use Roads and Trails - MVUM",
}
_ROAD_BEARING_PREFIXES = (
    "MVUM_Roads_",
    "MVUM_Trails_",
    "MVUM_ShortRoads_",
    "MVUM_ShortTrails_",
)


def _is_road_bearing_layer(name: str) -> bool:
    if not name:
        return False
    if name in _ROAD_BEARING_EXACT:
        return True
    return any(name.startswith(p) for p in _ROAD_BEARING_PREFIXES)


# Back-compat shim; some call sites may still reference this set.
ROAD_BEARING_OCGS = _ROAD_BEARING_EXACT


@dataclass
class Feature:
    kind: str
    subkind: str
    source_layer: str
    geometry_type: str  # 'polyline' | 'polygon' | 'point'
    points: list[tuple[float, float]] = field(default_factory=list)
    style: tuple = ()  # (color, width, dashed)
    seqno: int = 0  # original draw order, for matching base+overlay pairs


# ============================================================
# Helpers
# ============================================================
def _normalize_style(d: dict) -> tuple[tuple[float, float, float], float, bool]:
    """Return (color_rgb_rounded, width_rounded, dashed?) keyed in ROAD_STYLE_MAP.

    PyMuPDF puts the stroke color in 'color' for stroked paths ('s') and the
    fill color in 'fill' for filled paths ('f' / 'fs'). We grab whichever is
    set so polygon fills are classifiable.
    """
    color = d.get("color")
    if color is None or not isinstance(color, tuple):
        color = d.get("fill")
    if color is None or not isinstance(color, tuple):
        color = (0.0, 0.0, 0.0)
    color = tuple(round(c, 2) for c in color[:3])
    width = round(d.get("width") or 0.0, 2)
    raw_dashes = d.get("dashes") or ""
    raw = str(raw_dashes).strip()
    dashed = bool(raw and raw != "[] 0" and "[]" not in raw.split()[0])
    return color, width, dashed


def _classify_road(style: tuple) -> tuple[str, str] | None:
    """Map a stroke style to (kind, subkind). Returns None if unrecognized."""
    color, width, dashed = style
    # Exact match first
    if (color, width, dashed) in ROAD_STYLE_MAP:
        return ROAD_STYLE_MAP[(color, width, dashed)]
    # Tolerant match: snap width to nearest known width for the same color/dashed.
    candidates = [k for k in ROAD_STYLE_MAP if k[0] == color and k[2] == dashed]
    if candidates:
        best = min(candidates, key=lambda k: abs(k[1] - width))
        if abs(best[1] - width) <= 0.3:  # within 0.3 pt
            return ROAD_STYLE_MAP[best]
    return None


def _flip_y(page_height: float, y_top: float) -> float:
    """Convert PyMuPDF top-down y to PDF bottom-up y."""
    return page_height - y_top


def _subpaths_from_drawing(
    d: dict, page_height: float, eps: float = 1e-3
) -> list[list[tuple[float, float]]]:
    """
    Walk a drawing's path items and return a LIST OF SUBPATHS — each subpath
    is a contiguous run of segments where each segment's start point matches
    the previous segment's end point (within `eps` page-points).

    Why subpaths matter: PyMuPDF flattens all path operations to 'l' segments
    and does not surface PDF's 'm' (moveto) operator. A single PyMuPDF drawing
    can carry a compound path — e.g. the Lakes layer is published as ONE
    drawing covering all lake polygons. Treating that as one big polygon and
    then buffer(0)-fixing it explodes into hundreds of thousands of pieces.
    Splitting into subpaths first keeps each lake/island as a separate
    polygon with the right semantics.

    PyMuPDF path-item shapes:
        ('l', p0, p1)              -> straight segment
        ('c', p0, c1, c2, p1)      -> cubic Bezier; we sample endpoints only
                                      (curves on this map are tiny / nearly straight)
        ('re', rect, dir)          -> rectangle; one full subpath of 5 pts
        ('qu', quad)               -> quadrilateral (thick-stroke filler)
    """
    subpaths: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    last_end: tuple[float, float] | None = None

    def _start_subpath(p0):
        nonlocal cur
        if cur:
            subpaths.append(cur)
        cur = [(p0[0], _flip_y(page_height, p0[1]))]

    def _close_subpath():
        nonlocal cur, last_end
        if cur:
            subpaths.append(cur)
            cur = []
        last_end = None

    for item in d["items"]:
        op = item[0]
        if op == "l":
            p0 = (item[1].x, item[1].y)
            p1 = (item[2].x, item[2].y)
            if last_end is None or abs(p0[0] - last_end[0]) > eps or abs(p0[1] - last_end[1]) > eps:
                _start_subpath(p0)
            cur.append((p1[0], _flip_y(page_height, p1[1])))
            last_end = p1
        elif op == "c":
            p0 = (item[1].x, item[1].y)
            p1 = (item[4].x, item[4].y)
            if last_end is None or abs(p0[0] - last_end[0]) > eps or abs(p0[1] - last_end[1]) > eps:
                _start_subpath(p0)
            cur.append((p1[0], _flip_y(page_height, p1[1])))
            last_end = p1
        elif op == "re":
            r = item[1]
            if cur:
                subpaths.append(cur)
            cur = [
                (r.x0, _flip_y(page_height, r.y0)),
                (r.x1, _flip_y(page_height, r.y0)),
                (r.x1, _flip_y(page_height, r.y1)),
                (r.x0, _flip_y(page_height, r.y1)),
                (r.x0, _flip_y(page_height, r.y0)),
            ]
            subpaths.append(cur)
            cur = []
            last_end = None
        elif op == "qu":
            q = item[1]
            if cur:
                subpaths.append(cur)
            cur = [(p.x, _flip_y(page_height, p.y)) for p in (q.ul, q.ur, q.lr, q.ll, q.ul)]
            subpaths.append(cur)
            cur = []
            last_end = None

    if cur:
        subpaths.append(cur)
    return [sp for sp in subpaths if len(sp) >= 2]


def _rect_in_viewport(rect: fitz.Rect, vp_bbox: tuple[float, float, float, float], page_height: float) -> bool:
    """Cheap bbox-vs-viewport overlap test, accounting for PyMuPDF y-flip."""
    mx0, my0, mx1, my1 = vp_bbox  # PDF bottom-up
    rx0 = rect.x0
    rx1 = rect.x1
    # rect.y0/y1 are top-down. Convert.
    ry_top_bottom = _flip_y(page_height, rect.y0)  # was top edge -> becomes upper edge in bottom-up
    ry_bot_bottom = _flip_y(page_height, rect.y1)  # was bottom edge -> becomes lower edge in bottom-up
    ry0 = min(ry_top_bottom, ry_bot_bottom)
    ry1 = max(ry_top_bottom, ry_bot_bottom)
    return not (rx1 < mx0 or rx0 > mx1 or ry1 < my0 or ry0 > my1)


# ============================================================
# Main entry point
# ============================================================
def extract_features(inv: Inventory) -> list[Feature]:
    """
    Walk every page.get_drawings() and return Features clipped to the main
    viewport. Roads/trails get style-based subkinds; other OCG-named features
    inherit their OCG name's mapping; unrecognized stuff is dropped.
    """
    doc = fitz.open(inv.pdf_path)
    try:
        page = doc[0]
        drawings = page.get_drawings()
        vp = inv.viewports[inv.main_viewport_index]
        page_h = inv.page_height
        features: list[Feature] = []

        for d in drawings:
            # Cheap viewport gate first
            if not _rect_in_viewport(d["rect"], vp.bbox, page_h):
                continue

            layer = d.get("layer") or ""
            style = _normalize_style(d)

            kind: str | None = None
            subkind: str | None = None

            if _is_road_bearing_layer(layer):
                classified = _classify_road(style)
                if classified is None:
                    continue
                kind, subkind = classified
                # 'overlay' is kept so the relabel pass can match it; it's
                # dropped before being returned to callers.
            elif layer in OCG_FEATURE_MAP:
                kind, subkind = OCG_FEATURE_MAP[layer]
            else:
                continue

            # Subpath strategy: emit one Feature per subpath, both for fills
            # and for strokes. This keeps individual roads / lakes / parcels
            # as separate geometry. The 'Trails Open to All Vehicles' tick
            # pattern still produces many tiny 2-point segments, but the
            # match step uses STRtree.nearest which handles that fine, and
            # the chatbot's "what road is this" queries return more sensible
            # results when each road is its own feature.
            subpaths = _subpaths_from_drawing(d, page_h)
            is_fill = d["type"] in ("f", "fs")
            for pts in subpaths:
                if len(pts) < 2:
                    continue
                closed = len(pts) >= 3 and pts[0] == pts[-1]
                if is_fill or closed:
                    geom_type = "polygon"
                else:
                    geom_type = "polyline"
                features.append(
                    Feature(
                        kind=kind,
                        subkind=subkind,
                        source_layer=layer,
                        geometry_type=geom_type,
                        points=pts,
                        style=style,
                        seqno=d.get("seqno", 0),
                    )
                )
    finally:
        doc.close()

    features = _relabel_with_overlays(features)
    features = _clip_to_viewport(features, vp.bbox)
    return features


def _clip_to_viewport(
    features: list[Feature], vp_bbox: tuple[float, float, float, float]
) -> list[Feature]:
    """
    Clip each feature's geometry against the viewport rectangle.

    Reason: a few features (notably BWCA Boundary and Lake Superior) are drawn
    as one master path that extends well past this page's mediabox — the PDF
    display clips them visually, but PyMuPDF returns the raw uncropped vertices.
    Without clipping, the WGS84 envelope of our extracted data leaks beyond the
    map's declared geographic bounds.

    Polylines that span the boundary may split into several disjoint segments,
    so the clip pass can produce more output features than input.
    """
    mx0, my0, mx1, my1 = vp_bbox
    viewport = shapely_box(mx0, my0, mx1, my1)
    out: list[Feature] = []
    for f in features:
        if len(f.points) < 2:
            continue
        try:
            if f.geometry_type == "polygon":
                # Build the polygon and intersect. Self-intersecting filled
                # paths happen on this MVUM (e.g. road shields); buffer(0)
                # repairs most of them.
                poly = Polygon(f.points)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                clipped = poly.intersection(viewport)
            else:
                ls = LineString(f.points)
                clipped = ls.intersection(viewport)
        except Exception:
            # Geometry could be degenerate; if so, fall back to per-point filter.
            inside = [(x, y) for (x, y) in f.points if mx0 <= x <= mx1 and my0 <= y <= my1]
            if len(inside) >= 2:
                out.append(_clone_with_points(f, inside, f.geometry_type))
            continue

        if clipped.is_empty:
            continue

        # Walk the result and emit one Feature per simple piece.
        for piece in _iter_geom_pieces(clipped):
            coords = list(piece.exterior.coords) if hasattr(piece, "exterior") else list(piece.coords)
            if len(coords) < 2:
                continue
            new_geom_type = "polygon" if hasattr(piece, "exterior") else "polyline"
            out.append(_clone_with_points(f, coords, new_geom_type))
    return out


def _iter_geom_pieces(geom):
    """Yield each simple LineString or Polygon inside a shapely geometry."""
    if geom.is_empty:
        return
    gtype = geom.geom_type
    if gtype in ("LineString", "Polygon"):
        yield geom
    elif gtype in ("MultiLineString", "MultiPolygon", "GeometryCollection"):
        for g in geom.geoms:
            yield from _iter_geom_pieces(g)


def _clone_with_points(
    f: Feature, points: list[tuple[float, float]], geom_type: str
) -> Feature:
    return Feature(
        kind=f.kind,
        subkind=f.subkind,
        source_layer=f.source_layer,
        geometry_type=geom_type,
        points=points,
        style=f.style,
        seqno=f.seqno,
    )


def _relabel_with_overlays(features: list[Feature]) -> list[Feature]:
    """
    On MVUMs, 'Roads Open to All Vehicles' is rendered as a black 2.0pt base
    plus a dashed-white 1.0pt overlay. The base alone is identical to
    'Roads Open to Highway Legal Vehicles' (which uses a solid-white overlay).

    So: for every base 'road/highway_legal' segment, if there is an overlay
    drawn with seqno == base_seqno+1 and matching bbox, flip the base to the
    appropriate subkind. Then drop the overlay features (they have no
    standalone meaning).
    """
    out: list[Feature] = []
    # Index overlays by seqno for O(1) lookup
    overlays = {f.seqno: f for f in features if f.kind == "overlay"}
    for f in features:
        if f.kind == "overlay":
            continue  # drop overlay markers entirely
        if f.kind == "road" and f.subkind == "highway_legal":
            # Look for a paired overlay one seqno later
            ov = overlays.get(f.seqno + 1)
            if ov is not None:
                if ov.subkind == "all_vehicles_marker":
                    f.subkind = "all_vehicles"
                elif ov.subkind == "highway_legal_marker":
                    pass  # already highway_legal
        out.append(f)
    return out


# ============================================================
# CLI / smoke-test
# ============================================================
def _summarize(features: Iterable[Feature]) -> None:
    from collections import Counter
    by_kind = Counter()
    by_subkind = Counter()
    by_layer = Counter()
    total_points = 0
    for f in features:
        by_kind[f.kind] += 1
        by_subkind[(f.kind, f.subkind)] += 1
        by_layer[f.source_layer] += 1
        total_points += len(f.points)
    print(f"Total features: {sum(by_kind.values()):,}")
    print(f"Total points:   {total_points:,}")
    print()
    print("By kind:")
    for k, ct in by_kind.most_common():
        print(f"  {ct:5d}  {k}")
    print()
    print("By (kind, subkind):")
    for (k, sk), ct in by_subkind.most_common():
        print(f"  {ct:5d}  {k}/{sk}")
    print()
    print("By source OCG layer (top 15):")
    for layer, ct in by_layer.most_common(15):
        print(f"  {ct:5d}  {layer!r}")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m ingest.extract <path-to-geopdf>", file=sys.stderr)
        return 2
    inv = build_inventory(argv[1])
    feats = extract_features(inv)
    _summarize(feats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
