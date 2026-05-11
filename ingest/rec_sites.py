"""
Stage 3b of MVUM ingestion: extract recreation-site point features.

MVUM campsites, picnic areas, trailheads and similar POIs are NOT drawn as
vector paths or images. They're rendered as glyphs in two custom symbol fonts:

    ESRIUSForestry1   --  the USFS-themed icon set (campground, picnic, TH)
    ESRIDefaultMarker --  Esri's general POI marker set (other facilities)

Each icon consists of a paired `'!'` (halo background) and a meaningful glyph
(`'9'`, `'5'`, `'E'`, etc.) drawn at the same origin. We collect the
meaningful-glyph positions and emit them as point features.

Glyph → kind mapping was determined by visual inspection. We don't try to
distinguish every USFS symbol (the Ely MVUM has only a handful of distinct
ones); anything we can't identify is tagged as 'rec_site/unknown'.
"""
from __future__ import annotations

from dataclasses import dataclass

import fitz

from ingest.inventory import Inventory


# Visually identified glyphs:
#   E -> Trailhead ('T H' + arrow)
#   9 -> Campground + Picnic stacked pair (most common)
#   5 -> Picnic + Trailhead stacked pair (variant)
# A reasonable categorization for the camping bot: anything in
# ESRIUSForestry1 that ISN'T the halo `!` is a "rec_site". We carry the
# glyph character forward as a subkind for callers that want to filter.
ICON_FONTS = {"ESRIUSForestry1", "ESRIDefaultMarker"}
HALO_CHAR = "!"

# Distinguish the meaningful-glyph subkinds we recognize.
GLYPH_SUBKIND = {
    ("ESRIUSForestry1", "E"): "trailhead",
    ("ESRIUSForestry1", "9"): "campground",
    ("ESRIUSForestry1", "5"): "picnic_area",
}


@dataclass
class RecSiteIcon:
    font: str
    glyph: str
    subkind: str          # 'campground' | 'picnic_area' | 'trailhead' | 'unknown'
    x: float              # PDF bottom-up
    y: float              # PDF bottom-up
    font_size: float


def extract_rec_sites(inv: Inventory) -> list[RecSiteIcon]:
    """Walk page.get_text('rawdict') and emit one RecSiteIcon per
    icon glyph (non-halo) inside the main viewport."""
    mx0, my0, mx1, my1 = inv.viewports[inv.main_viewport_index].bbox
    page_h = inv.page_height

    doc = fitz.open(inv.pdf_path)
    try:
        page = doc[0]
        raw = page.get_text("rawdict")
    finally:
        doc.close()

    out: list[RecSiteIcon] = []
    for block in raw.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                font = span.get("font", "")
                if font not in ICON_FONTS:
                    continue
                text = "".join(ch.get("c", "") for ch in span.get("chars", []))
                if not text or text == HALO_CHAR:
                    continue
                chars = span.get("chars", [])
                if not chars:
                    continue
                origin = chars[0].get("origin")
                if origin is None:
                    continue
                cx_top = origin[0]
                cy_top = origin[1]
                cy_pdf = page_h - cy_top
                if not (mx0 <= cx_top <= mx1 and my0 <= cy_pdf <= my1):
                    continue
                subkind = GLYPH_SUBKIND.get((font, text), "unknown")
                out.append(
                    RecSiteIcon(
                        font=font,
                        glyph=text,
                        subkind=subkind,
                        x=cx_top,
                        y=cy_pdf,
                        font_size=float(span.get("size", 0.0)),
                    )
                )
    return out


def _summarize(icons: list[RecSiteIcon]) -> None:
    from collections import Counter
    c = Counter((i.font, i.subkind, i.glyph) for i in icons)
    print(f"Total rec-site icons inside main map: {len(icons)}")
    for (font, subkind, glyph), ct in c.most_common():
        print(f"  {ct:4d}  font={font!r:25s} subkind={subkind!r:14s} glyph={glyph!r}")
    print()
    for i in icons[:15]:
        print(f"  {i.subkind:<12s}  ({i.x:.0f},{i.y:.0f})  fs={i.font_size:.1f}pt  glyph={i.glyph!r}")


def main(argv: list[str]) -> int:
    from ingest.inventory import build_inventory
    if len(argv) != 2:
        print("Usage: python -m ingest.rec_sites <path-to-geopdf>")
        return 2
    inv = build_inventory(argv[1])
    icons = extract_rec_sites(inv)
    _summarize(icons)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv))
