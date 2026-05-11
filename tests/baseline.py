"""
Baseline snapshot tool. Run this before/after a bug fix to detect regressions.

Usage:
    python -m tests.baseline > tests/baseline_<label>.txt
    diff tests/baseline_before.txt tests/baseline_after.txt
"""
from __future__ import annotations

import sys

import duckdb


def _q(con, sql, params=None):
    return con.execute(sql, params or []).fetchall()


def baseline(db_path: str = "data/features.duckdb") -> None:
    con = duckdb.connect(db_path, read_only=True)
    con.load_extension("spatial")
    con.execute("SET enable_progress_bar = false")

    print("=== feature counts by (kind, subkind) ===")
    for kind, sk, ct in _q(
        con,
        "SELECT kind, subkind, COUNT(*) FROM features GROUP BY kind, subkind ORDER BY kind, subkind",
    ):
        print(f"{ct:>7} {kind}/{sk}")

    print()
    print("=== named features by kind ===")
    for kind, ct in _q(
        con,
        "SELECT kind, COUNT(*) FROM features WHERE name IS NOT NULL GROUP BY kind ORDER BY kind",
    ):
        print(f"{ct:>7} {kind}")

    print()
    print("=== roads with road_number by subkind ===")
    for sk, ct in _q(
        con,
        "SELECT subkind, COUNT(*) FROM features WHERE road_number IS NOT NULL "
        "GROUP BY subkind ORDER BY subkind",
    ):
        print(f"{ct:>7} {sk}")

    print()
    print("=== label counts by kind ===")
    for k, ct in _q(con, "SELECT kind, COUNT(*) FROM labels GROUP BY kind ORDER BY kind"):
        print(f"{ct:>7} {k}")

    print()
    print("=== spatial-flag distribution for road+trail ===")
    for nfs, wild, ct in _q(
        con,
        "SELECT on_nfs_land, in_wilderness, COUNT(*) FROM features "
        "WHERE kind IN ('road','trail') GROUP BY on_nfs_land, in_wilderness "
        "ORDER BY on_nfs_land, in_wilderness",
    ):
        print(f"{ct:>7} on_nfs={nfs} wild={wild}")

    # Three canonical camping queries. We deliberately pick lake IDs by name
    # (not id) so the test is stable across re-ingests.
    queries = [
        ("White Iron Lake", -91.79360, 47.87249),  # id 5812 in current DB
        ("Big Lake", -91.99520, 48.07250),         # id 8244
        ("Birch Lake", -91.84140, 47.75420),       # id 4567
    ]
    for name, lon, lat in queries:
        print()
        print(f"=== top-5 camping candidates near {name} ===")
        # find the named lake feature
        lake = _q(
            con,
            "SELECT id FROM features WHERE kind='lake' AND name=? "
            "ORDER BY ST_Distance(ST_Centroid(ST_GeomFromText(geom_wkt)), ST_Point(?, ?)) "
            "LIMIT 1",
            [name, lon, lat],
        )
        if not lake:
            print(f"  (no lake named {name!r} found)")
            continue
        lake_id = lake[0][0]
        rows = _q(
            con,
            """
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
    AND on_nfs_land = TRUE AND in_wilderness = FALSE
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
    db = sys.argv[1] if len(sys.argv) > 1 else "data/features.duckdb"
    baseline(db)
