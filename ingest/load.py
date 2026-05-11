"""
Stage 6 of MVUM ingestion: write features.duckdb.

Builds a DuckDB database with the spatial extension loaded. Schema:

    pages       (id, pdf_path, forest_name, publish_date, page_width,
                 page_height, main_epsg, affine_a..affine_f,
                 wgs84_minlon, wgs84_minlat, wgs84_maxlon, wgs84_maxlat)
    features    (id, page_id, kind, subkind, name, road_number,
                 vehicle_class, surface_class, on_nfs_land, in_wilderness,
                 label_confidence_m, source_layer, geom_wkt)
    labels      (id, page_id, text, kind, font_size, word_count, geom_wkt)

`geom_wkt` is plain WKT in WGS84 (EPSG:4326). At query time the chatbot loads
WKT into DuckDB geometries with `ST_GeomFromText(geom_wkt)` and reprojects to
EPSG:26915 for accurate distance work via `ST_Transform`.

Also derives boolean spatial-containment columns on every road/trail:
    on_nfs_land    = NOT inside any 'nfs_land/non_nfs' polygon
    in_wilderness  = inside any 'wilderness/bwca' polygon (treated as area)

This is the chatbot's hot path -- precomputing it once at load time is far
faster than recomputing per query.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
from shapely.geometry import LineString, Polygon, Point
from shapely.strtree import STRtree

from ingest.inventory import build_inventory
from ingest.extract import extract_features
from ingest.text import extract_labels
from ingest.georef import GeoFeature, GeoLabel, georeference
from ingest.match import match_labels_to_features, MatchResult
from ingest.rec_sites import extract_rec_sites, RecSiteIcon


# Vehicle/surface class derivation from (kind, subkind).
def _derive_classes(kind: str, subkind: str) -> tuple[str | None, str | None]:
    surface = None
    vehicle = None
    if kind == "road":
        surface = {
            "interstate": "interstate",
            "highway": "highway",
            "highway_legal": "road",
            "all_vehicles": "road",
            "other_public_road": "road",
            "highway_casing": "road",
            "short_route": "road",
        }.get(subkind)
        vehicle = {
            "highway_legal": "highway_legal",
            "all_vehicles": "all_vehicles",
            "other_public_road": "public",
            "highway": "highway_legal",
            "interstate": "highway_legal",
            "short_route": "short_route",
            "highway_casing": "highway_legal",
        }.get(subkind)
    elif kind == "trail":
        surface = "trail"
        vehicle = {
            "all_vehicles": "all_vehicles_trail",
            "vehicle_50_or_less": "trail_50_or_less",
            "wheeled_50_or_less": "wheeled_50_or_less",
        }.get(subkind)
    return vehicle, surface


_FILENAME_DATE_RE = __import__("re").compile(r"(\d{4})(\d{2})(\d{2})")


def _derive_pdf_metadata(pdf_path: str) -> tuple[str, str | None]:
    """
    Best-effort: read the PDF's Title and the YYYYMMDD date from the filename.

    Returns (forest_name, publish_date_iso_or_None).

    USFS MVUM filenames follow the pattern `<AreaName>Back_<YYYYMMDD>_<n>.pdf`
    (or `<AreaName>_<YYYYMMDD>.pdf`). The PDF's Title field is usually
    'Ely Area Motor Vehicle Use Map-Superior National Forest' or similar.
    """
    import fitz
    from pathlib import Path
    forest_name = "Unknown Forest"
    try:
        doc = fitz.open(pdf_path)
        try:
            md = doc.metadata or {}
            title = (md.get("title") or "").strip()
            if title:
                forest_name = title
        finally:
            doc.close()
    except Exception:
        pass

    publish_date: str | None = None
    m = _FILENAME_DATE_RE.search(Path(pdf_path).name)
    if m:
        publish_date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return forest_name, publish_date


def _wgs_polygon(f: GeoFeature) -> Polygon | None:
    if len(f.wgs84_points) < 3:
        return None
    try:
        p = Polygon(f.wgs84_points)
        if not p.is_valid:
            p = p.buffer(0)
        return p if not p.is_empty else None
    except Exception:
        return None


def _compute_spatial_flags(geo_features: list[GeoFeature]) -> tuple[list[bool], list[bool]]:
    """
    For each road/trail feature, compute:
      - on_nfs_land:   True if its centroid is NOT inside any non-NFS polygon
      - in_wilderness: True if its line geometry intersects any BWCA polygon

    Critical: containment uses ONLY the wilderness features that are actually
    polygons (3 of the 10 BWCA features). The other 7 are boundary line-strings
    and would produce false positives if we tried to coerce them via Polygon().

    For wilderness we test `intersects(road_geom, bwca_poly)` rather than just
    "centroid inside" -- a road that crosses the boundary should be flagged
    (it's "in wilderness" for the part inside, which is the legally relevant
    bit for camping).
    """
    non_nfs_polys: list[Polygon] = []
    wilderness_polys: list[Polygon] = []
    for f in geo_features:
        # Both layers should provide polygons. Skip anything that isn't.
        if f.geometry_type != "polygon":
            continue
        if f.kind == "nfs_land" and f.subkind == "non_nfs":
            p = _wgs_polygon(f)
            if p is not None:
                non_nfs_polys.append(p)
        elif f.kind == "wilderness":
            p = _wgs_polygon(f)
            if p is not None:
                wilderness_polys.append(p)
    non_nfs_tree = STRtree(non_nfs_polys) if non_nfs_polys else None
    wilderness_tree = STRtree(wilderness_polys) if wilderness_polys else None

    from shapely.geometry import LineString as _LS
    n = len(geo_features)
    on_nfs = [None] * n
    in_wild = [None] * n
    for i, f in enumerate(geo_features):
        # Compute flags for roads/trails AND lakes (so 'is Big Lake in BWCA?'
        # has an answer). We skip the rest -- they're metadata layers.
        if f.kind not in ("road", "trail", "lake"):
            continue
        if not f.wgs84_points or len(f.wgs84_points) < 2:
            continue

        # NFS test (centroid containment is fine for the small parcels).
        midx = sum(p[0] for p in f.wgs84_points) / len(f.wgs84_points)
        midy = sum(p[1] for p in f.wgs84_points) / len(f.wgs84_points)
        rep = Point(midx, midy)
        if non_nfs_tree is not None:
            on_nfs[i] = True
            for j in non_nfs_tree.query(rep):
                if non_nfs_polys[int(j)].covers(rep):
                    on_nfs[i] = False
                    break

        # Wilderness test: build the feature's own geometry (line or polygon)
        # and test intersection with each BWCA polygon. A road or lake that
        # *touches* the boundary is flagged true -- meaningful because BWCA
        # rules apply at the boundary.
        if wilderness_tree is not None:
            in_wild[i] = False
            try:
                if f.geometry_type == "polygon" and len(f.wgs84_points) >= 3:
                    own_geom = Polygon(f.wgs84_points)
                    if not own_geom.is_valid:
                        own_geom = own_geom.buffer(0)
                else:
                    own_geom = _LS(f.wgs84_points)
            except Exception:
                own_geom = None
            if own_geom is not None and not own_geom.is_empty and own_geom.is_valid:
                for j in wilderness_tree.query(own_geom):
                    if wilderness_polys[int(j)].intersects(own_geom):
                        in_wild[i] = True
                        break
    return on_nfs, in_wild


def _wkt_for_feature(f: GeoFeature) -> str | None:
    """Build a WKT string for a feature in WGS84 lon/lat."""
    if not f.wgs84_points:
        return None
    if f.geometry_type == "polygon" and len(f.wgs84_points) >= 3:
        try:
            poly = Polygon(f.wgs84_points)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                return None
            return poly.wkt
        except Exception:
            return None
    elif f.geometry_type == "polyline" and len(f.wgs84_points) >= 2:
        try:
            return LineString(f.wgs84_points).wkt
        except Exception:
            return None
    return None


def load_into_duckdb(
    inv,
    match_result: MatchResult,
    db_path: str | Path,
    rec_sites: list[RecSiteIcon] | None = None,
) -> None:
    db_path = str(db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(db_path)
    con.install_extension("spatial")
    con.load_extension("spatial")

    # Decide whether we're creating fresh or appending. The schema check is
    # "does the `pages` table already exist?" — if yes, append a new page row
    # plus its features/labels; if no, create the schema and start at id=1.
    existing_pages = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables "
        "WHERE table_name = 'pages'"
    ).fetchone()[0]
    appending = existing_pages > 0

    if appending:
        # Re-ingesting the same PDF? Drop its old page first so we don't end up
        # with two copies of the same forest. Identified by pdf_path basename
        # so a path-style change ('maps/x.pdf' vs 'x.pdf') doesn't fool us.
        from pathlib import Path as _P
        basename = _P(inv.pdf_path).name
        prior = con.execute(
            "SELECT id FROM pages WHERE pdf_path LIKE ?",
            [f"%{basename}"],
        ).fetchall()
        for (pid,) in prior:
            con.execute("DELETE FROM features WHERE page_id = ?", [pid])
            con.execute("DELETE FROM labels   WHERE page_id = ?", [pid])
            con.execute("DELETE FROM pages    WHERE id = ?",       [pid])

        next_page_id = (con.execute("SELECT COALESCE(MAX(id),0) FROM pages").fetchone()[0]) + 1
        next_feature_id = (con.execute("SELECT COALESCE(MAX(id),0) FROM features").fetchone()[0]) + 1
        next_label_id = (con.execute("SELECT COALESCE(MAX(id),0) FROM labels").fetchone()[0]) + 1
    else:
        next_page_id = 1
        next_feature_id = 1
        next_label_id = 1

    # ---- schema (only on first load) ----
    # `geom`     is the canonical WGS84 lon/lat geometry as DuckDB native GEOMETRY.
    # `geom_utm` is the same shape pre-projected to EPSG:26915 (UTM 15N meters).
    #            Distance / containment queries run against this so we don't
    #            re-project on every row of every query.
    # `geom_wkt` is kept for debug inspection but no query should depend on it.
    #
    # DuckDB's spatial extension supports R-Tree indexes on GEOMETRY columns;
    # they accelerate ST_Distance / ST_Within / ST_Intersects predicates.
    if not appending:
        con.execute(
            """
            CREATE TABLE pages (
                id INTEGER PRIMARY KEY,
                pdf_path TEXT,
                forest_name TEXT,
                publish_date TEXT,
                page_width DOUBLE,
                page_height DOUBLE,
                main_epsg INTEGER,
                affine_a DOUBLE, affine_b DOUBLE, affine_c DOUBLE,
                affine_d DOUBLE, affine_e DOUBLE, affine_f DOUBLE,
                wgs84_minlon DOUBLE, wgs84_minlat DOUBLE,
                wgs84_maxlon DOUBLE, wgs84_maxlat DOUBLE
            );

            CREATE TABLE features (
                id INTEGER PRIMARY KEY,
                page_id INTEGER REFERENCES pages(id),
                kind TEXT,
                subkind TEXT,
                name TEXT,
                road_number TEXT,
                vehicle_class TEXT,
                surface_class TEXT,
                on_nfs_land BOOLEAN,
                in_wilderness BOOLEAN,
                label_confidence_m DOUBLE,
                source_layer TEXT,
                geom_wkt TEXT,
                geom GEOMETRY,
                geom_utm GEOMETRY,
                geom_utm_simple GEOMETRY,
                centroid_utm GEOMETRY
            );

            CREATE TABLE labels (
                id INTEGER PRIMARY KEY,
                page_id INTEGER REFERENCES pages(id),
                text TEXT,
                kind TEXT,
                font_size DOUBLE,
                word_count INTEGER,
                geom_wkt TEXT,
                geom GEOMETRY,
                geom_utm GEOMETRY
            );

            CREATE INDEX idx_features_kind     ON features(kind);
            CREATE INDEX idx_features_subkind  ON features(subkind);
            CREATE INDEX idx_features_road_num ON features(road_number);
            CREATE INDEX idx_features_vehicle  ON features(vehicle_class);
            CREATE INDEX idx_features_name     ON features(name);
            """
        )

    # ---- pages row ----
    vp = inv.viewports[inv.main_viewport_index]
    lats = vp.gpts[0::2]; lons = vp.gpts[1::2]
    a, b, c, d, e, f_ = inv.affine.as_tuple()
    forest_name, publish_date = _derive_pdf_metadata(inv.pdf_path)
    con.execute(
        """
        INSERT INTO pages VALUES (
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?
        );
        """,
        [
            next_page_id,
            inv.pdf_path, forest_name, publish_date,
            inv.page_width, inv.page_height, inv.main_epsg,
            a, b, c, d, e, f_,
            min(lons), min(lats), max(lons), max(lats),
        ],
    )

    # ---- features rows: bulk insert via DataFrame ----
    feats = match_result.geo_features
    attrs = match_result.feature_attrs
    on_nfs, in_wild = _compute_spatial_flags(feats)

    feature_rows = []
    rows_skipped = 0
    next_id = next_feature_id
    for f, a_dict, nfs, wild in zip(feats, attrs, on_nfs, in_wild):
        wkt = _wkt_for_feature(f)
        if wkt is None:
            rows_skipped += 1
            continue
        vehicle_class, surface_class = _derive_classes(f.kind, f.subkind)
        feature_rows.append(
            {
                "id": next_id,
                "page_id": next_page_id,
                "kind": f.kind,
                "subkind": f.subkind,
                "name": a_dict.get("name"),
                "road_number": a_dict.get("road_number"),
                "vehicle_class": vehicle_class,
                "surface_class": surface_class,
                "on_nfs_land": nfs,
                "in_wilderness": wild,
                "label_confidence_m": a_dict.get("label_confidence_m"),
                "source_layer": f.source_layer,
                "geom_wkt": wkt,
            }
        )
        next_id += 1

    # ---- recreation sites (campgrounds, picnic areas, trailheads) as point
    # features. They come from the ESRI symbol-font glyphs detected by
    # rec_sites.extract_rec_sites, transformed PDF page coord -> WGS84 here.
    if rec_sites:
        from pyproj import Transformer
        affine = inv.affine
        to_wgs = Transformer.from_crs(f"EPSG:{inv.main_epsg}", "EPSG:4326", always_xy=True)
        for s in rec_sites:
            east, north = affine.apply(s.x, s.y)
            lon, lat = to_wgs.transform(east, north)
            feature_rows.append(
                {
                    "id": next_id,
                    "page_id": next_page_id,
                    "kind": "rec_site",
                    "subkind": s.subkind,
                    "name": None,
                    "road_number": None,
                    "vehicle_class": None,
                    "surface_class": None,
                    "on_nfs_land": True,  # rec sites on a USFS MVUM are NFS-managed
                    "in_wilderness": None,  # filled in by a post-load SQL
                    "label_confidence_m": None,
                    "source_layer": f"font:{s.font}/{s.glyph}",
                    "geom_wkt": Point(lon, lat).wkt,
                }
            )
            next_id += 1

    import pandas as pd
    df_features = pd.DataFrame(feature_rows)
    con.register("df_features", df_features)
    # Insert text columns first, then materialize geom columns via spatial SQL.
    con.execute(
        """
        INSERT INTO features
          (id, page_id, kind, subkind, name, road_number,
           vehicle_class, surface_class, on_nfs_land, in_wilderness,
           label_confidence_m, source_layer, geom_wkt, geom, geom_utm,
           geom_utm_simple, centroid_utm)
        SELECT id, page_id, kind, subkind, name, road_number,
               vehicle_class, surface_class, on_nfs_land, in_wilderness,
               label_confidence_m, source_layer, geom_wkt,
               ST_GeomFromText(geom_wkt) AS geom,
               ST_Transform(ST_GeomFromText(geom_wkt),
                            'EPSG:4326', 'EPSG:26915',
                            always_xy:=true) AS geom_utm,
               ST_Simplify(
                 ST_Transform(ST_GeomFromText(geom_wkt),
                              'EPSG:4326', 'EPSG:26915',
                              always_xy:=true),
                 5.0
               ) AS geom_utm_simple,
               ST_Centroid(
                 ST_Transform(ST_GeomFromText(geom_wkt),
                              'EPSG:4326', 'EPSG:26915',
                              always_xy:=true)
               ) AS centroid_utm
        FROM df_features
        """
    )
    con.unregister("df_features")

    # ---- labels rows: bulk insert similarly ----
    label_rows = []
    for idx, lab in enumerate(match_result.geo_labels):
        wkt = Point(lab.wgs84_xy).wkt
        label_rows.append(
            {
                "id": next_label_id + idx,
                "page_id": next_page_id,
                "text": lab.text,
                "kind": lab.kind,
                "font_size": lab.font_size,
                "word_count": lab.word_count,
                "geom_wkt": wkt,
            }
        )
    df_labels = pd.DataFrame(label_rows)
    con.register("df_labels", df_labels)
    con.execute(
        """
        INSERT INTO labels
          (id, page_id, text, kind, font_size, word_count, geom_wkt, geom, geom_utm)
        SELECT id, page_id, text, kind, font_size, word_count, geom_wkt,
               ST_GeomFromText(geom_wkt) AS geom,
               ST_Transform(ST_GeomFromText(geom_wkt),
                            'EPSG:4326', 'EPSG:26915',
                            always_xy:=true) AS geom_utm
        FROM df_labels
        """
    )
    con.unregister("df_labels")

    # ---- R-Tree indexes on the projected geometry columns. Only created on
    # first load; on append the existing indexes are extended automatically.
    if not appending:
        con.execute("CREATE INDEX rtree_features_utm      ON features USING RTREE (geom_utm)")
        con.execute("CREATE INDEX rtree_features_simple   ON features USING RTREE (geom_utm_simple)")
        con.execute("CREATE INDEX rtree_features_centroid ON features USING RTREE (centroid_utm)")
        con.execute("CREATE INDEX rtree_labels_utm        ON labels   USING RTREE (geom_utm)")

    con.close()
    action = "Appended to" if appending else "Wrote"
    print(f"{action} {db_path} (page_id={next_page_id})")
    print(
        f"  features inserted: {len(feature_rows):,}  "
        f"skipped (no geometry): {rows_skipped:,}"
    )


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print("Usage: python -m ingest.load <path-to-geopdf> [output.duckdb]", file=sys.stderr)
        return 2
    pdf_path = argv[1]
    db_path = argv[2] if len(argv) == 3 else "data/mvum.duckdb"
    inv = build_inventory(pdf_path)
    feats = extract_features(inv)
    labs = extract_labels(inv)
    gf, gl = georeference(inv, feats, labs)
    result = match_labels_to_features(gf, gl)
    rec_icons = extract_rec_sites(inv)
    load_into_duckdb(inv, result, db_path, rec_sites=rec_icons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
