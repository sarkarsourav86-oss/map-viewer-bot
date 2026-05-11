# maps/

This directory holds source USFS Motor Vehicle Use Map PDFs. They are **not committed to git** because they are USFS publications that should be downloaded fresh (so you get the current edition with the up-to-date legal designations).

## Where to get them

Search the USFS site for the National Forest and area you want:

- https://www.fs.usda.gov/visit/destination/superior-national-forest/maps (Superior NF, e.g. Ely Area, Isabella, Tofte, La Croix, Kawishiwi)
- https://www.fs.usda.gov/main/mvum/maps for the full MVUM catalog across all forests

Look for files named `<AreaName>Back_<YYYYMMDD>_<n>.pdf`. The "back" page is the road-detail map with the rich layer taxonomy this pipeline is built around. Some forests also publish a "front" page covering highways and marginalia.

## Pipeline-validated MVUMs

The pipeline has been tested end-to-end on:

| Filename | Forest / Area | Published | Notes |
|---|---|---|---|
| `ElyAreaBack_20250707.pdf` | Superior NF, Ely Area | 2025-07-07 | Primary test map; BWCAW region |
| `IsabellaBack_20250808_0.pdf` | Superior NF, Isabella | 2025-08-08 | Portability test; south of Ely |

Any USFS MVUM exported from ArcGIS Pro that follows the same layer naming conventions should work with no code change. If a new MVUM uses a different `MVUM_Short*` suffix, see the `_ROAD_BEARING_PREFIXES` tuple in [ingest/extract.py](../ingest/extract.py).

## After downloading

```bash
python -m ingest.load maps/<your_file>.pdf data/<your_file>.duckdb
```
