# map-viewer-bot

A pipeline that ingests USFS **Motor Vehicle Use Maps** (MVUMs — the back-of-printed-map road-detail GeoPDFs) into a queryable spatial database, plus saved queries that answer natural-language questions like *"give me dispersed-camping options near Caribou Lake."*

Built and validated against two MVUMs from Minnesota's Superior National Forest:

| Map | Filename | Area | Status |
|---|---|---|---|
| Ely Area | `maps/ElyAreaBack_20250707.pdf` | Lake/Cook County, BWCAW region | primary test case |
| Isabella | `maps/IsabellaBack_20250808_0.pdf` | south of Ely, in Lake County | second-MVUM portability test |

The pipeline is portable to any USFS MVUM exported from ArcGIS Pro that follows the standard layer naming convention.

---

## How to run

```bash
# One-time setup
pip install pymupdf shapely pyproj duckdb pandas pyarrow pdfminer.six pdfplumber Pillow

# Ingest an MVUM (writes a self-contained .duckdb file)
python -m ingest.load maps/ElyAreaBack_20250707.pdf       data/features.duckdb
python -m ingest.load maps/IsabellaBack_20250808_0.pdf    data/isabella.duckdb

# Run the camping query
python -m queries.camping "Birch"                                # default DB = data/features.duckdb
python -m queries.camping "Caribou" --db data/isabella.duckdb    # override DB

# Validate by snapshotting the DB
python -m tests.baseline data/features.duckdb > tests/baseline_after.txt
diff tests/baseline_before.txt tests/baseline_after.txt
```

---

## Pipeline at a glance

```
PDF → inventory.py  → extract.py    → text.py       → rec_sites.py → georef.py  → match.py → load.py
         |                |               |                |               |             |          |
   OCGs+VP+affine    layer-aware     rotated-text-     symbol-font     project to    label    DuckDB +
   (page→UTM)        geometry by     aware labels      icons (camp/    EPSG:4326    snapping  RTree
                    OCG + style                        picnic/TH)
```

Each stage runs on its own with a CLI for debugging, e.g. `python -m ingest.text maps/IsabellaBack_20250808_0.pdf`.

### Stage-by-stage notes

- **inventory.py** — reads the GeoPDF's `VP/Measure` dict, picks the largest viewport as the main map, derives the affine **in projected UTM space** (not lat/lon — gets us 0.1 m accuracy vs 250 m).
- **extract.py** — `PyMuPDF.get_drawings()` per OCG; **road geometry is classified by stroke style** (color × width × dash) because the named OCGs like `Roads Open to All Vehicles` are legend tiles, not feature containers. Real road geometry lives in `Roads - Allowed Use`, `Trails`, `MVUM_Short*_*` layers.
- **text.py** — `PyMuPDF.get_text("rawdict")` keeps rotated road numbers (e.g. `1534` rotated 78°) intact. Two-pass merger: horizontal first (`Lake Agnes`), then vertical (`White` over `Iron Lake` → `White Iron Lake`).
- **rec_sites.py** — campsite / picnic / trailhead icons are rendered in the `ESRIUSForestry1` and `ESRIDefaultMarker` *symbol fonts*, not as paths. Glyph-code → subkind: `9`=campground, `5`=picnic_area, `E`=trailhead.
- **georef.py** — applies the affine and reprojects to WGS84.
- **match.py** — snaps each road-number / highway-shield / place-name label to the nearest matching feature within tolerance, using a shapely STRtree.
- **load.py** — writes DuckDB. Stores three geometry columns per feature: `geom` (WGS84), `geom_utm` (UTM meters, exact), `geom_utm_simple` (UTM, 5 m simplified — fast for large lake polygons). RTree indexes on each.

### Schema highlights

```sql
features(id, page_id, kind, subkind, name, road_number,
         vehicle_class, surface_class,
         on_nfs_land, in_wilderness,        -- spatial flags
         label_confidence_m,
         source_layer,
         geom, geom_utm, geom_utm_simple, centroid_utm)

labels(id, page_id, text, kind, font_size, word_count,
       geom, geom_utm)

pages(id, pdf_path, forest_name, publish_date, main_epsg,
      affine_a..affine_f, wgs84_minlon..maxlat)
```

`kind` values: `road, trail, lake, nfs_land, wilderness, boundary, rec_site, railway, seasonal_overlay, city`

`subkind` for roads: `highway_legal, all_vehicles, other_public_road, short_route, highway_casing, interstate`

---

## Per-MVUM portability

The two MVUMs we've ingested differ in three places worth knowing about when adding a third:

| Difference | Ely | Isabella | Pipeline handling |
|---|---|---|---|
| Short-route OCG suffix | `MVUM_ShortRoads_20250611` (date) | `MVUM_ShortRoads_Annotation` | `_is_road_bearing_layer(name)` does **prefix match** on `MVUM_Short*_`, `MVUM_Roads_`, `MVUM_Trails_` |
| OCG count | 181 | 153 | We don't hardcode a count |
| Forest name / publish date | was hardcoded `"Superior NF (Ely Area)"` / `"2025-07-07"` | needs `"...Isabella 2025"` / `"2025-08-08"` | `_derive_pdf_metadata()` reads PDF `Title` + scrapes `YYYYMMDD` from filename |
| UTM zone | 26915 | 26915 | EPSG resolved per-PDF; cross-zone MVUMs should work but haven't been tested |
| Front-of-map highways | N/A (back page only) | N/A | Camping query uses `subkind='other_public_road'` as a "near a real road" proxy. For true highway-distance you need the front-of-map MVUM or an external dataset (MnDOT/USFS). |

### What to expect with a new MVUM
1. Run `python -m ingest.inventory maps/<new>.pdf` first — confirm 3 viewports, EPSG resolved, affine residual < 1 m.
2. Run `python -m ingest.extract maps/<new>.pdf` — feature counts by `(kind, subkind)` should look similar to:
   - thousands of `lake/lake`, `trail/all_vehicles`, `nfs_land/non_nfs`
   - hundreds of `road/*` across vehicle classes
   - small (≤ 50) `rec_site/*`
3. If counts look weird (e.g. 0 short routes), the new MVUM may have a new OCG-naming convention — add a prefix to `_ROAD_BEARING_PREFIXES` in [ingest/extract.py](ingest/extract.py).

---

## Known limitations (recap)

| ID | Limitation |
|---|---|
| A | No highways on these back-of-MVUM PDFs. "Near a highway" is approximated as "near an other-public-road" (county-class). |
| B3 | `on_nfs_land` uses centroid containment; very long roads that cross the NFS boundary may be misflagged. |
| B4 | Lake polygons sometimes over-fragmented (one real lake → multiple Polygon pieces after `buffer(0)` repair). Distance queries unaffected. |
| B5 | A few duplicate lake names disambiguate only by lat/lon (e.g. "Iron Lake" exists in both Ely and Isabella areas). |
| B6 | Place-name extraction occasionally surfaces single-letter fragments from rotated text. |
| B7 | `MN169` highway shield extracted but no highway geometry on this back-of-MVUM page to attach to. |
| B8 | The base-stroke + overlay-stroke pairing for distinguishing `all_vehicles` from `highway_legal` relies on `seqno+1` adjacency; new MVUMs may use a different draw order. |

See conversation history for full bug list and validation. The major fixes already landed (B1, B2, B9, B12, B13).

---

## Validation tooling

`tests/baseline.py` snapshots per-database metrics (feature counts by kind, named-feature counts, label counts, spatial-flag distribution, and the top-5 camping results for three reference lakes). Run before and after any change to detect regressions.

```bash
# Snapshot before
python -m tests.baseline data/features.duckdb > tests/baseline_before.txt

# Make changes, re-ingest…

# Snapshot after
python -m tests.baseline data/features.duckdb > tests/baseline_after.txt
diff tests/baseline_before.txt tests/baseline_after.txt
```

---

## Project layout

```
map-viewer-bot/
├── ingest/
│   ├── inventory.py    # OCGs + viewport + affine
│   ├── extract.py      # layer-aware vector geometry
│   ├── text.py         # rotated-text-aware label extraction
│   ├── rec_sites.py    # symbol-font icon extraction (campgrounds etc.)
│   ├── georef.py       # apply affine + reproject to WGS84
│   ├── match.py        # label → feature snapping
│   └── load.py         # write features.duckdb
├── queries/
│   └── camping.py      # ranked dispersed-camping recommendations near a lake
├── tests/
│   └── baseline.py     # regression snapshot tool
├── data/               # generated .duckdb files + diagnostic renders
└── maps/               # source PDFs
```
