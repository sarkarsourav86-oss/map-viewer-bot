"""
Saved spatial queries for the chatbot.

`camping_near_lake(lake_id, ...)` returns a ranked list of motorized FS roads
suitable for dispersed camping near the given lake. Ranking accounts for:
  - minimum distance from the road to the lake shoreline (closer = better)
  - length of the road that lies within `near_buf_m` of the lake (longer = more
    pull-off options, more dispersed-camping flexibility)
  - on NFS land, not in wilderness, motorized class

Bug B13 motivation: a long peninsula road (FR 429 near Birch Lake, 5.7 km
mostly between two bays of the lake) ranked 13th under the old
"MIN(distance_to_lake)" metric because a 0-length point spur touching the
shore beat it on min-distance. The composite metric below promotes such
roads correctly.
"""
from __future__ import annotations

import duckdb


# Public road / "highway proxy" subkind for "near a public road" tests.
HWY_PROXY_SUBKIND = "other_public_road"


def open_db(db_path: str = "data/mvum.duckdb") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(db_path, read_only=True)
    con.load_extension("spatial")
    con.execute("SET enable_progress_bar = false")
    return con


def find_lake_id(con, name_substring: str) -> int | None:
    """Resolve a name fragment (e.g. 'Birch') to one lake feature id.

    With multiple MVUMs in the same DB, two forests can legitimately have lakes
    of the same name (e.g. 'Lost Lake' is common). We pick the largest match;
    callers that need disambiguation should look up the page_id from the
    returned row and tell the user which forest answered.
    """
    row = con.execute(
        """
        SELECT id, name,
               ST_Area(geom_utm) AS area_m
        FROM features
        WHERE kind = 'lake' AND name ILIKE ?
        ORDER BY area_m DESC
        LIMIT 1
        """,
        [f"%{name_substring}%"],
    ).fetchone()
    return row[0] if row else None


def camping_near_lake(
    con,
    lake_id: int,
    near_buf_m: float = 1000.0,
    max_search_m: float = 15000.0,
    include_in_bwca: bool = False,
    limit: int = 10,
) -> list[dict]:
    """
    Return up to `limit` motorized FS road candidates near the given lake,
    ranked by a composite "campability score" (lower = better).

    near_buf_m       width of the shoreline buffer that counts as 'near the lake'
    max_search_m     coarse pre-filter radius (centroid-to-centroid)
    include_in_bwca  by default we exclude roads inside BWCAW (motorized
                     dispersed camping is illegal there)

    Score = min_lake_m - clamp(length_near_lake_m * 0.1, 0, 200)
      - The first term rewards proximity (lower = closer).
      - The second term gives up to 200 m of credit for a road that stays
        within `near_buf_m` of the lake over a long stretch (10% of every
        meter, capped at 2 km of buffer-resident length).
    """
    wilderness_clause = "" if include_in_bwca else "AND f.in_wilderness = FALSE"
    # Constrain candidates to the same MVUM page as the lake. Without this, a
    # multi-PDF DB where two forests overlap geographically could mix roads
    # from the wrong forest into the result.
    rows = con.execute(
        f"""
WITH lake AS (
  -- Use the precomputed simplified geometry for the buffer/distance source.
  -- For a 10k-point lake polygon, this drops the buffer cost from ~10s to ~1s
  -- and gives shoreline distances within a meter of the exact answer.
  SELECT geom_utm_simple AS g, centroid_utm AS c, page_id,
         ST_Buffer(geom_utm_simple, {near_buf_m}) AS buf
  FROM features WHERE id = ?
),
near AS (
  SELECT f.id, f.road_number, f.subkind, f.vehicle_class, f.geom_utm_simple AS geom_utm,
         ST_Length(f.geom_utm_simple) AS length_m
  FROM features f, lake l
  WHERE f.kind = 'road' AND f.road_number IS NOT NULL
    AND f.page_id = l.page_id
    AND f.vehicle_class IN ('all_vehicles','highway_legal','public','short_route')
    AND f.on_nfs_land = TRUE {wilderness_clause}
    AND ST_DWithin(f.centroid_utm, l.c, {max_search_m})
),
scored AS (
  SELECT n.road_number, n.subkind, n.vehicle_class,
         n.length_m,
         ST_Distance(n.geom_utm, l.g) AS min_lake_m,
         ST_Length(ST_Intersection(n.geom_utm, l.buf)) AS length_near_lake_m,
         ST_X(ST_Centroid(n.geom_utm)) AS x_utm,
         ST_Y(ST_Centroid(n.geom_utm)) AS y_utm
  FROM near n, lake l
)
SELECT road_number, subkind, vehicle_class,
       length_m, min_lake_m, length_near_lake_m,
       (min_lake_m - LEAST(length_near_lake_m * 0.1, 200.0)) AS score
FROM scored
WHERE min_lake_m < 3000
ORDER BY score ASC
LIMIT ?
        """,
        [lake_id, limit],
    ).fetchall()
    return [
        {
            "road_number": r[0],
            "subkind": r[1],
            "vehicle_class": r[2],
            "length_m": r[3],
            "min_lake_m": r[4],
            "length_near_lake_m": r[5],
            "score": r[6],
        }
        for r in rows
    ]


def main(argv: list[str]) -> int:
    """CLI: python -m queries.camping <lake_name> [--db <path>]"""
    import sys
    if len(argv) < 2:
        print("Usage: python -m queries.camping <lake_name> [--db <path>]", file=sys.stderr)
        return 2
    args = list(argv[1:])
    db_path = "data/mvum.duckdb"
    if "--db" in args:
        i = args.index("--db")
        db_path = args[i + 1]
        del args[i : i + 2]
    name = " ".join(args)
    con = open_db(db_path)
    lake_id = find_lake_id(con, name)
    if lake_id is None:
        print(f"No lake matching {name!r}", file=sys.stderr)
        return 1
    cands = camping_near_lake(con, lake_id)
    info = con.execute(
        "SELECT f.name, p.forest_name FROM features f "
        "JOIN pages p ON f.page_id = p.id WHERE f.id = ?",
        [lake_id],
    ).fetchone()
    print(f"Lake: {info[0]!r} (id={lake_id})")
    print(f"Source MVUM: {info[1]}")
    print()
    print(f"{'#':>2} {'road':<8} {'class':<14} {'total_len':>9} {'lake_m':>7} {'near_len':>9} {'score':>7}")
    for i, c in enumerate(cands, 1):
        print(
            f"{i:>2} {c['road_number']:<8} {c['vehicle_class'] or '-':<14} "
            f"{c['length_m']:9.0f} {c['min_lake_m']:7.0f} {c['length_near_lake_m']:9.0f} {c['score']:7.0f}"
        )
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv))
