"""Render helpers for overlaying DB features on the source MVUM PDF.

The affine stored on the `pages` table maps page coordinates to UTM with the
PDF's native y-up convention (origin at page bottom-left). PyMuPDF's image
coordinate space is y-down (origin at top-left). Forgetting to flip when
moving between the two puts overlays in the wrong place, and silently — the
output looks plausible until you check it against an actual labeled feature.

`PageRenderer.utm_to_imgpx` does that flip in one place so callers don't.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import duckdb
import fitz
from PIL import Image


@dataclass
class PageRenderer:
    pdf_path: str
    page_width: float
    page_height: float
    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    @classmethod
    def from_db(cls, con: duckdb.DuckDBPyConnection, page_id: int = 1) -> "PageRenderer":
        row = con.execute(
            "SELECT pdf_path, page_width, page_height, "
            "affine_a, affine_b, affine_c, affine_d, affine_e, affine_f "
            "FROM pages WHERE id = ?",
            [page_id],
        ).fetchone()
        if row is None:
            raise ValueError(f"no page row with id={page_id}")
        return cls(*row)

    def utm_to_page_yup(self, ux: float, uy: float) -> tuple[float, float]:
        det = self.a * self.e - self.b * self.d
        ia, ib = self.e / det, -self.b / det
        id_, ie = -self.d / det, self.a / det
        px = ia * (ux - self.c) + ib * (uy - self.f)
        py = id_ * (ux - self.c) + ie * (uy - self.f)
        return px, py

    def utm_to_fitz(self, ux: float, uy: float) -> tuple[float, float]:
        px, py_up = self.utm_to_page_yup(ux, uy)
        return px, self.page_height - py_up

    def render(
        self,
        utm_bbox: tuple[float, float, float, float],
        zoom: float = 3.0,
        pad_m: float = 0.0,
    ) -> tuple[Image.Image, fitz.Rect, float]:
        minx, miny, maxx, maxy = utm_bbox
        if pad_m:
            minx -= pad_m; miny -= pad_m; maxx += pad_m; maxy += pad_m
        corners = [(minx, miny), (minx, maxy), (maxx, miny), (maxx, maxy)]
        fxs, fys = zip(*(self.utm_to_fitz(x, y) for x, y in corners))
        clip = fitz.Rect(min(fxs), min(fys), max(fxs), max(fys))
        doc = fitz.open(self.pdf_path)
        try:
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
        finally:
            doc.close()
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        return img, clip, zoom

    def utm_to_imgpx(
        self, ux: float, uy: float, clip: fitz.Rect, zoom: float
    ) -> tuple[float, float]:
        px, py = self.utm_to_fitz(ux, uy)
        return (px - clip.x0) * zoom, (py - clip.y0) * zoom
