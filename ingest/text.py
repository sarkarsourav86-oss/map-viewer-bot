"""
Stage 3 of MVUM ingestion: text extraction + classification.

Uses PyMuPDF's `page.get_text("rawdict")` rather than pdfplumber. The reason:
many MVUM road-number labels are rotated 30-90 degrees to align with the
road direction (so they read naturally when you look along the road). pdfplumber
splits rotated labels into individual digits on separate horizontal baselines,
which destroys the text. PyMuPDF keeps each rotated text run intact and
exposes the direction vector explicitly.

Classifications:
    - 'road_number'    e.g. '469', '469A', '1047', '206B', '1534A'
    - 'highway_shield' e.g. 'US 53', 'MN 1', 'CR 21', 'I-35'
    - 'place_name'     anything else (lakes, rivers, towns)

For place names, adjacent horizontal runs at the same font/size are merged
into multi-word labels ("Lake Agnes", "Lac la Croix").

All output positions are in PDF bottom-up coordinates (matching the affine
solved in inventory.py and the geometry emitted by extract.py).
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass

import fitz  # PyMuPDF

from ingest.inventory import Inventory, build_inventory


# A road number on a MVUM is 2-4 digits, optionally with a single A-Z suffix,
# optionally prefixed by FR/FSR/FH/FDR.
ROAD_NUMBER_RE = re.compile(r"^(?:FR|FSR|FH|FDR)?-?\d{2,4}[A-Z]?$", re.I)

# Highway shields. The shield digits are 1-3, prefix uppercase.
HIGHWAY_SHIELD_RE = re.compile(r"^(?:US|MN|CR|CSAH|I)[-\s]?\d{1,3}$", re.I)

# Font-size sanity bounds. Discovered values on this MVUM:
#   Map title 'Ely Area' is 82pt   -> drop
#   Place labels are 8pt (lake) or 10pt (town)
#   Road numbers are 7pt
#   Anything < 4pt is decorative; > 30pt is title/marginalia.
MIN_FONT_SIZE = 4.0
MAX_FONT_SIZE = 30.0

# Fonts the MVUM uses for actual map labels (other fonts may be marginalia
# or rendered icons we don't want).
LABEL_FONTS = {
    "ArialMT": "road",          # road numbers, road shields
    "CenturySchoolbook": "place",  # lakes, towns, place names
    "ArialMT-Italic": "place",  # river labels sometimes
    "Arial-ItalicMT": "place",
    "Calibri": "shield",        # used for highway shields in the legend
}


@dataclass
class Label:
    text: str
    kind: str           # 'road_number' | 'highway_shield' | 'place_name'
    x: float            # anchor x in PDF bottom-up coords
    y: float            # anchor y in PDF bottom-up coords
    font_size: float
    rotation_deg: float  # 0 = horizontal; angle in degrees
    font: str           # PyMuPDF span font name
    word_count: int     # how many runs were merged into this label


def _classify(text: str) -> str:
    if ROAD_NUMBER_RE.match(text):
        return "road_number"
    if HIGHWAY_SHIELD_RE.match(text):
        return "highway_shield"
    return "place_name"


def _in_viewport(x: float, y: float, vp_bbox: tuple) -> bool:
    mx0, my0, mx1, my1 = vp_bbox
    return mx0 <= x <= mx1 and my0 <= y <= my1


def _line_text(line: dict) -> str:
    """Concatenate all characters in a rawdict line into one string."""
    out = []
    for span in line.get("spans", []):
        for ch in span.get("chars", []):
            out.append(ch["c"])
    return "".join(out)


def _line_anchor_top(line: dict) -> tuple[float, float] | None:
    """
    Anchor point for the line, in PyMuPDF top-down coordinates.

    We use the first character's `origin` (the baseline insertion point) rather
    than the bbox center, because for rotated text the bbox is the axis-aligned
    envelope -- its center can be 5-10 pt off the actual label position.

    For horizontal text the bbox center is fine too, but origin is consistent
    across rotations.
    """
    spans = line.get("spans", [])
    if not spans:
        return None
    chars = spans[0].get("chars", [])
    if not chars:
        # fall back to span bbox
        bbox = spans[0].get("bbox")
        if not bbox:
            return None
        x0, y0, x1, y1 = bbox
        return (x0 + x1) / 2, (y0 + y1) / 2
    origin = chars[0].get("origin")
    if origin is None:
        bbox = chars[0].get("bbox")
        if bbox:
            x0, y0, x1, y1 = bbox
            return (x0 + x1) / 2, (y0 + y1) / 2
        return None
    return origin[0], origin[1]


def _line_center_top(line: dict) -> tuple[float, float] | None:
    """
    Geometric center of the line bbox, in PyMuPDF top-down coords.

    Used for in-viewport filtering and for the place-name merger (origin
    points at the baseline-left and shifts the merge geometry).
    """
    bbox = line.get("bbox")
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


def _line_angle_deg(line: dict) -> float:
    d = line.get("dir", (1.0, 0.0))
    # PyMuPDF dir is unit vector of text-flow direction. Convert to compass-style
    # angle (0 = horizontal/right, +90 = pointing up).
    return math.degrees(math.atan2(-d[1], d[0]))


def _line_font(line: dict) -> str:
    spans = line.get("spans", [])
    if not spans:
        return ""
    return spans[0].get("font", "")


def _line_font_size(line: dict) -> float:
    spans = line.get("spans", [])
    if not spans:
        return 0.0
    return float(spans[0].get("size", 0.0))


def _iter_lines(raw: dict):
    """Yield every text-line dict from a rawdict."""
    for block in raw.get("blocks", []):
        if block.get("type", 0) != 0:
            continue
        for line in block.get("lines", []):
            yield line


def _merge_place_name_lines(
    place_lines: list[dict], page_h: float
) -> list[Label]:
    """
    Merge adjacent horizontal place-name lines into multi-word labels.

    Rules:
      - both are place_name kind (CenturySchoolbook or italic),
      - font heights match within 0.5 pt,
      - both are horizontal (rotation < 5 degrees),
      - vertical centers match within 0.6 * font height,
      - horizontal gap is less than 0.8 * font height (~ one space).
    """
    # Precompute centers and bboxes
    enriched = []
    for line in place_lines:
        text = _line_text(line).strip()
        if not text:
            continue
        bbox = line.get("bbox")
        if not bbox:
            continue
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        anchor = _line_anchor_top(line)
        if anchor is None:
            anchor = (cx, cy)
        enriched.append(
            {
                "text": text,
                "bbox": bbox,
                "cx_top": cx,
                "cy_top": cy,
                "anchor_top": anchor,
                "font_size": _line_font_size(line),
                "rotation": _line_angle_deg(line),
                "font": _line_font(line),
            }
        )

    enriched.sort(key=lambda r: (r["cy_top"], r["bbox"][0]))

    used = [False] * len(enriched)
    merged: list[Label] = []
    for i, r in enumerate(enriched):
        if used[i]:
            continue
        if abs(r["rotation"]) > 5.0:
            # Rotated place-name labels are rare and unlikely to merge cleanly;
            # take them as singletons.
            used[i] = True
            merged.append(
                (
                    Label(
                        text=r["text"],
                        kind="place_name",
                        x=r["anchor_top"][0],
                        y=page_h - r["anchor_top"][1],
                        font_size=r["font_size"],
                        rotation_deg=r["rotation"],
                        font=r["font"],
                        word_count=1,
                    ),
                    tuple(r["bbox"]),
                )
            )
            continue

        parts = [r["text"]]
        x0, y0_top, x1, y1_top = r["bbox"]
        anchor = r["anchor_top"]
        fh = r["font_size"]
        used[i] = True
        # Greedy merge: keep grabbing the closest unused word that fits.
        while True:
            best = -1
            cur_cy = (y0_top + y1_top) / 2
            for j, r2 in enumerate(enriched):
                if used[j]:
                    continue
                if abs(r2["rotation"]) > 5.0:
                    continue
                if abs(r2["font_size"] - fh) > 0.5:
                    continue
                if abs(r2["cy_top"] - cur_cy) > 0.6 * fh:
                    continue
                gap = r2["bbox"][0] - x1
                if gap < -1.0 or gap > 0.8 * fh:
                    continue
                if best == -1 or r2["bbox"][0] < enriched[best]["bbox"][0]:
                    best = j
            if best == -1:
                break
            r2 = enriched[best]
            parts.append(r2["text"])
            x1 = r2["bbox"][2]
            y0_top = min(y0_top, r2["bbox"][1])
            y1_top = max(y1_top, r2["bbox"][3])
            used[best] = True

        merged.append(
            (
                Label(
                    text=" ".join(parts),
                    kind="place_name",
                    x=anchor[0],
                    y=page_h - anchor[1],
                    font_size=fh,
                    rotation_deg=r["rotation"],
                    font=r["font"],
                    word_count=len(parts),
                ),
                # Sidecar bbox in PyMuPDF top-down coords for the vertical pass.
                (x0, r["bbox"][1], x1, r["bbox"][3]),
            )
        )
    # ----- Second pass: merge vertically-stacked horizontal labels -----
    # Multi-line place names on this map are rendered as two horizontal lines
    # stacked above each other ("White" / "Iron Lake"). We merge two labels
    # when both are horizontal, same font size, vertically adjacent (within
    # ~1.6× font height) and horizontally overlapping.
    return _merge_vertical_stacks(merged)


def _merge_vertical_stacks(
    labels_with_bbox: list[tuple[Label, tuple[float, float, float, float]]],
) -> list[Label]:
    used = [False] * len(labels_with_bbox)
    out: list[Label] = []
    for i, (lab_a, bbox_a) in enumerate(labels_with_bbox):
        if used[i]:
            continue
        if abs(lab_a.rotation_deg) > 5:
            used[i] = True
            out.append(lab_a)
            continue
        x0_a, y0_top_a, x1_a, y1_top_a = bbox_a
        cx_a = (x0_a + x1_a) / 2
        cy_a = (y0_top_a + y1_top_a) / 2
        fh = lab_a.font_size

        partner = -1
        for j, (lab_b, bbox_b) in enumerate(labels_with_bbox):
            if i == j or used[j]:
                continue
            if abs(lab_b.rotation_deg) > 5:
                continue
            if abs(lab_b.font_size - fh) > 0.1:
                continue
            cx_b = (bbox_b[0] + bbox_b[2]) / 2
            cy_b = (bbox_b[1] + bbox_b[3]) / 2
            dy = abs(cy_b - cy_a)
            dx = abs(cx_b - cx_a)
            if not (0.6 * fh < dy < 1.6 * fh):
                continue
            if dx > 4.0 * fh:
                continue
            partner = j
            break
        if partner == -1:
            used[i] = True
            out.append(lab_a)
            continue

        lab_b, bbox_b = labels_with_bbox[partner]
        # Decide which is top: lower cy_top is higher on the page (top-down).
        cy_a_center = (bbox_a[1] + bbox_a[3]) / 2
        cy_b_center = (bbox_b[1] + bbox_b[3]) / 2
        if cy_a_center < cy_b_center:
            top, bot = lab_a, lab_b
        else:
            top, bot = lab_b, lab_a
        # Don't merge two copies of the same label -- maps often render a
        # label twice for cartographic emphasis, and concatenating them gives
        # nonsense like 'Lac la Croix Lac la Croix'.
        if top.text == bot.text or top.text in bot.text or bot.text in top.text:
            used[i] = True
            out.append(lab_a)
            continue
        merged_text = f"{top.text} {bot.text}"
        # Anchor: prefer the label with more words.
        anchor_label = top if top.word_count >= bot.word_count else bot
        out.append(
            Label(
                text=merged_text,
                kind="place_name",
                x=anchor_label.x,
                y=anchor_label.y,
                font_size=anchor_label.font_size,
                rotation_deg=anchor_label.rotation_deg,
                font=anchor_label.font,
                word_count=top.word_count + bot.word_count,
            )
        )
        used[i] = True
        used[partner] = True
    return out


def extract_labels(inv: Inventory) -> list[Label]:
    """
    Read every text line from page 1, keep only those inside the main viewport,
    drop oversized title text, classify each, and merge multi-word place names.
    Output positions are in PDF bottom-up coordinates.
    """
    vp_bbox = inv.viewports[inv.main_viewport_index].bbox
    page_h = inv.page_height

    doc = fitz.open(inv.pdf_path)
    try:
        page = doc[0]
        raw = page.get_text("rawdict")
    finally:
        doc.close()

    out: list[Label] = []
    place_lines: list[dict] = []  # collect for the merge pass

    for line in _iter_lines(raw):
        text = _line_text(line).strip()
        if not text:
            continue
        fh = _line_font_size(line)
        if fh < MIN_FONT_SIZE or fh > MAX_FONT_SIZE:
            continue
        # Position via bbox center for viewport filter; via origin for anchor.
        center_top = _line_center_top(line)
        anchor_top = _line_anchor_top(line)
        if center_top is None or anchor_top is None:
            continue
        cx_pdf = center_top[0]
        cy_pdf = page_h - center_top[1]
        if not _in_viewport(cx_pdf, cy_pdf, vp_bbox):
            continue

        kind = _classify(text)
        font = _line_font(line)
        angle = _line_angle_deg(line)

        if kind == "place_name":
            # Defer to the merge pass so 'Lake Agnes' becomes one label.
            # But only if the font looks like a place-name font; otherwise drop.
            family = LABEL_FONTS.get(font)
            if family == "place" or family is None:
                place_lines.append(line)
            continue

        # Road numbers and highway shields: emit directly using the rotation-
        # safe origin anchor.
        out.append(
            Label(
                text=text,
                kind=kind,
                x=anchor_top[0],
                y=page_h - anchor_top[1],
                font_size=fh,
                rotation_deg=angle,
                font=font,
                word_count=1,
            )
        )

    # Merge place-name lines and append. Filter to inside the viewport using
    # the line center (already filtered above) plus a sanity check on size.
    place_labels = _merge_place_name_lines(place_lines, page_h)
    for lab in place_labels:
        if 6.0 <= lab.font_size <= 12.0 and _in_viewport(lab.x, lab.y, vp_bbox):
            # Final filter: actual place names are alphabetic. Allow digits in
            # 'Highway 1' style names but drop pure-digit garbage.
            if any(c.isalpha() for c in lab.text):
                out.append(lab)

    return out


# ============================================================
# CLI / smoke-test
# ============================================================
def _summarize(labels: list[Label]) -> None:
    from collections import Counter
    by_kind = Counter(l.kind for l in labels)
    print(f"Total labels: {len(labels)}")
    for k, ct in by_kind.most_common():
        print(f"  {ct:5d}  {k}")
    print()
    for kind in ("road_number", "highway_shield", "place_name"):
        ks = [l for l in labels if l.kind == kind]
        print(f"Sample {kind} ({len(ks)} total, showing 15):")
        for l in ks[:15]:
            print(
                f"  {l.text!r:30s}  ({l.x:.0f},{l.y:.0f})  "
                f"fs={l.font_size:.1f}pt  rot={l.rotation_deg:+5.1f}°  "
                f"font={l.font!r:25s} words={l.word_count}"
            )
        print()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m ingest.text <path-to-geopdf>", file=sys.stderr)
        return 2
    inv = build_inventory(argv[1])
    labels = extract_labels(inv)
    _summarize(labels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
