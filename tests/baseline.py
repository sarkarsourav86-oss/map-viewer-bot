"""
Baseline snapshot tool. Run this before/after a bug fix to detect regressions.

Usage:
    python -m tests.baseline                   > tests/baseline_<label>.txt
    python -m tests.baseline --page 2          # only count rows on page_id=2
    diff tests/baseline_before.txt tests/baseline_after.txt

`--page` lets you slice a multi-PDF DB to one forest's rows so a merged DB can
be diffed against the equivalent pre-merge single-PDF snapshot.
"""
from __future__ import annotations

import sys

import duckdb


def _q(con, sql, params=None):
    return con.execute(sql, params or []).fetchall()


def baseline(db_path: str = "data/features.duckdb", page_id: int | None = None) -> None:
    con = duckdb.connect(db_path, read_only=True)
    con.load_extension("spatial")
    con.execute("SET enable_progress_bar = false")

    feat_where = "" if page_id is None else f" WHERE page_id = {page_id}"
    feat_and = "" if page_id is None else f" AND page_id = {page_id}"
    lab_where = "" if page_id is None else f" WHERE page_id = {page_id}"

    print("=== feature counts by (kind, subkind) ===")
    for kind, sk, ct in _q(
        con,
        f"SELECT kind, subkind, COUNT(*) FROM features{feat_where} "
        f"GROUP BY kind, subkind ORDER BY kind, subkind",
    ):
        print(f"{ct:>7} {kind}/{sk}")

    print()
    print("=== named features by kind ===")
    for kind, ct in _q(
        con,
        f"SELECT kind, COUNT(*) FROM features WHERE name IS NOT NULL{feat_and} "
        f"GROUP BY kind ORDER BY kind",
    ):
        print(f"{ct:>7} {kind}")

    print()
    print("=== roads with road_number by subkind ===")
    for sk, ct in _q(
        con,
        f"SELECT subkind, COUNT(*) FROM features WHERE road_number IS NOT NULL{feat_and} "
        f"GROUP BY subkind ORDER BY subkind",
    ):
        print(f"{ct:>7} {sk}")

    print()
    print("=== label counts by kind ===")
    for k, ct in _q(
        con,
        f"SELECT kind, COUNT(*) FROM labels{lab_where} GROUP BY kind ORDER BY kind",
    ):
        print(f"{ct:>7} {k}")

    print()
    print("=== spatial-flag distribution for road+trail ===")
    for nfs, wild, ct in _q(
        con,
        f"SELECT on_nfs_land, in_wilderness, COUNT(*) FROM features "
        f"WHERE kind IN ('road','trail'){feat_and} GROUP BY on_nfs_land, in_wilderness "
        f"ORDER BY on_nfs_land, in_wilderness",
    ):
        print(f"{ct:>7} on_nfs={nfs} wild={wild}")

    # Three canonical camping queries. We deliberately pick lake IDs by name
    # (not id) so the test is stable across re-ingests.
    queries = [
        ("White Iron Lake", -91.79360, 47.87249),  # id 5812 in current DB
        ("Big Lake", -91.99520, 48.07250),         # id 8244
        ("Birch Lake", -91.84140, 47.75420),       # id 4567
    ]
    page_filter_sql = "" if page_id is None else f" AND page_id = {page_id}"
    for name, lon, lat in queries:
        print()
        print(f"=== top-5 camping candidates near {name} ===")
        lake = _q(
            con,
            f"SELECT id FROM features WHERE kind='lake' AND name=?{page_filter_sql} "
            f"ORDER BY ST_Distance(ST_Centroid(ST_GeomFromText(geom_wkt)), ST_Point(?, ?)) "
            f"LIMIT 1",
            [name, lon, lat],
        )
        if not lake:
            print(f"  (no lake named {name!r} found)")
            continue
        lake_id = lake[0][0]
        rows = _q(
            con,
            f"""
WITH target AS (
  SELECT ST_Transform(ST_GeomFromText(geom_wkt),'EPSG:4326','EPSG:26915',always_xy:=true) AS g
  FROM features WHERE id = ?
),
cands AS (
  SELECT road_number, subkind, vehicle_class,
         ST_Transform(ST_GeomFromText(geom_wkt),'EPSG:4326','EPSG:26915',always_xy:=true) AS g_utm
  FROM features
  WHERE kind='road' AND road_number IS NOT NULL
    AND vehicle_class IN ('all_vehicles','highway_legal','public','short_route')
    AND on_nfs_land = TRUE AND in_wilderness = FALSE{page_filter_sql}
)
SELECT c.road_number, c.subkind,
       (SELECT MIN(ST_Distance(c.g_utm, t.g)) FROM target t) AS lake_m
FROM cands c ORDER BY lake_m LIMIT 5
""",
            [lake_id],
        )
        for rn, sk, dm in rows:
            print(f"  FR{rn:<8} {sk:<18} {dm:7.0f} m")

    con.close()


if __name__ == "__main__":
    args = list(sys.argv[1:])
    page_id: int | None = None
    if "--page" in args:
        i = args.index("--page")
        page_id = int(args[i + 1])
        del args[i : i + 2]
    db = args[0] if args else "data/features.duckdb"
    baseline(db, page_id=page_id)
