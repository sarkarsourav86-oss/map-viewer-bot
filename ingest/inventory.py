"""
Stage 1 of MVUM ingestion: inventory + georeference.

Reads a GeoPDF and returns:
- The list of Optional Content Groups (OCG layers), by xref and name.
- The list of Viewports (each with its page-coord BBox and a Measure dict
  containing GPTS / LPTS that define the page->geographic transform).
- The chosen "main" viewport (the largest one, which on an MVUM is the road
  map itself, not the small inset Index/Vicinity maps).
- A 6-parameter affine transform `(a, b, c, d, e, f)` such that
      easting  = a*x + b*y + c   (meters in the viewport's projected CRS, e.g. UTM 15N)
      northing = d*x + e*y + f
  where (x, y) are PDF page coordinates (bottom-left origin) in points.

  The affine is solved in the **projected** CRS (UTM) rather than in lon/lat,
  because the map was drawn on a UTM grid; an affine fit in lon/lat space has
  hundreds of meters of residual at this latitude (the four corners of a UTM
  rectangle do not form a lon/lat rectangle), whereas the UTM-space fit is
  exact to ~18 cm. Conversion to WGS84 lon/lat happens at read time via pyproj.

Run as a script for a quick CLI dump:
    python -m ingest.inventory maps/ElyAreaBack_20250707.pdf
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import fitz  # PyMuPDF
import numpy as np
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import resolve1
from pyproj import CRS, Transformer


@dataclass
class OCG:
    xref: int
    name: str


@dataclass
class Viewport:
    name: str
    bbox: tuple[float, float, float, float]
    gpts: list[float]
    lpts: list[float]
    epsg: int | None
    wkt: str | None


@dataclass
class Affine:
    a: float
    b: float
    c: float
    d: float
    e: float
    f: float

    def apply(self, x: float, y: float) -> tuple[float, float]:
        return (self.a * x + self.b * y + self.c, self.d * x + self.e * y + self.f)

    def as_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (self.a, self.b, self.c, self.d, self.e, self.f)


@dataclass
class Inventory:
    pdf_path: str
    page_width: float
    page_height: float
    ocgs: list[OCG] = field(default_factory=list)
    viewports: list[Viewport] = field(default_factory=list)
    main_viewport_index: int = 0
    affine: Affine | None = None  # page (pt) -> projected (m) in main_epsg
    main_epsg: int | None = None  # the projected CRS the affine maps into


def _decode_pdf_string(v) -> str:
    if isinstance(v, bytes):
        if v[:2] == b"\xfe\xff":
            return v[2:].decode("utf-16-be", errors="replace")
        return v.decode("utf-8", errors="replace")
    return str(v)


def _list_viewports(pdf_path: str) -> list[Viewport]:
    """Read VP / Measure dicts via pdfminer (PyMuPDF doesn't expose these)."""
    with open(pdf_path, "rb") as f:
        parser = PDFParser(f)
        doc = PDFDocument(parser)
        catalog = resolve1(doc.catalog)
        pages = resolve1(catalog["Pages"])
        page = resolve1(resolve1(pages["Kids"])[0])
        vps_raw = resolve1(page.get("VP", []))
        out: list[Viewport] = []
        for vp_ref in vps_raw:
            vp = resolve1(vp_ref)
            name = _decode_pdf_string(vp.get("Name", b""))
            bbox = tuple(float(x) for x in vp["BBox"])
            measure = resolve1(vp["Measure"])
            gpts = [float(x) for x in resolve1(measure["GPTS"])]
            lpts = [float(x) for x in resolve1(measure["LPTS"])]
            gcs = resolve1(measure["GCS"])
            epsg_raw = gcs.get("EPSG")
            try:
                epsg = int(epsg_raw) if epsg_raw is not None else None
            except Exception:
                epsg = None
            wkt_raw = gcs.get("WKT")
            wkt = _decode_pdf_string(wkt_raw) if wkt_raw is not None else None
            # Fall back: resolve EPSG from the WKT if not explicit (Esri-style
            # MVUMs publish only WKT; MN DNR Adobe-Illustrator PDFs publish both).
            if epsg is None and wkt:
                try:
                    epsg = CRS.from_wkt(wkt).to_epsg()
                except Exception:
                    epsg = None
            out.append(Viewport(name=name, bbox=bbox, gpts=gpts, lpts=lpts, epsg=epsg, wkt=wkt))
        return out


def _viewport_area(vp: Viewport) -> float:
    x0, y0, x1, y1 = vp.bbox
    return abs(x1 - x0) * abs(y1 - y0)


def _affine_from_viewport(vp: Viewport) -> tuple[Affine, int]:
    """
    Solve the 6-parameter affine that takes PDF page coords (bottom-left origin,
    in points) to the viewport's projected coordinate system, in meters.

    LPTS gives fractional positions inside the viewport BBox; convert to absolute
    page coords. GPTS gives the matching geographic corners in (lat, lon) order
    per the GeoPDF spec. We project those lon/lat pairs to the viewport's EPSG
    (typically UTM) and solve the affine in that projected space.

    Why projected space? The MVUM was drawn on a UTM grid. The four corners of
    that grid rectangle do NOT form a perfect lon/lat rectangle, so a 6-param
    affine fit directly against lon/lat has hundreds-of-meters residual at this
    latitude. Solving in UTM gives sub-meter residual.

    Returns (affine, epsg_of_projected_crs).
    """
    if vp.epsg is None:
        raise ValueError(f"Viewport {vp.name!r} has no EPSG; can't choose a projected CRS.")

    x0, y0, x1, y1 = vp.bbox
    w = x1 - x0
    h = y1 - y0
    lpts = vp.lpts
    gpts = vp.gpts
    if len(lpts) != 8 or len(gpts) != 8:
        raise ValueError(f"Expected 4 control points (8 floats each); got {len(lpts)=} {len(gpts)=}")

    # PDF page coords for each control point.
    page_pts = [(x0 + lpts[2 * i] * w, y0 + lpts[2 * i + 1] * h) for i in range(4)]
    # GPTS is (lat, lon) pairs; project to the VP's projected CRS.
    lonlat_pts = [(gpts[2 * i + 1], gpts[2 * i]) for i in range(4)]
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{vp.epsg}", always_xy=True)
    proj_pts = [tf.transform(lon, lat) for (lon, lat) in lonlat_pts]

    # Solve [x y 1] @ [[a d],[b e],[c f]] = [easting, northing] via least squares.
    A = np.array([[x, y, 1.0] for (x, y) in page_pts])
    B = np.array(proj_pts)
    sol, *_ = np.linalg.lstsq(A, B, rcond=None)
    (a, d), (b, e), (c, f) = sol[0], sol[1], sol[2]
    return Affine(a=a, b=b, c=c, d=d, e=e, f=f), vp.epsg


def build_inventory(pdf_path: str) -> Inventory:
    doc = fitz.open(pdf_path)
    try:
        page = doc[0]
        inv = Inventory(
            pdf_path=pdf_path,
            page_width=page.rect.width,
            page_height=page.rect.height,
        )
        for xref, info in doc.get_ocgs().items():
            inv.ocgs.append(OCG(xref=int(xref), name=info.get("name", "")))
    finally:
        doc.close()

    inv.viewports = _list_viewports(pdf_path)
    if not inv.viewports:
        raise RuntimeError(f"No viewports (GeoPDF georeferencing) found in {pdf_path}")

    # Main viewport = largest by area. On an MVUM that's the road map; the two
    # decorative insets (Index Map, Vicinity Map) are much smaller in page coords.
    inv.main_viewport_index = max(
        range(len(inv.viewports)), key=lambda i: _viewport_area(inv.viewports[i])
    )
    inv.affine, inv.main_epsg = _affine_from_viewport(inv.viewports[inv.main_viewport_index])
    return inv


def verify_affine(inv: Inventory, tolerance_m: float = 1.0) -> list[float]:
    """
    Round-trip: feed the four control-point page coords through the affine into
    projected (UTM) meters, then compare to the projected control-point corners.
    Returns per-corner residuals in meters.
    """
    vp = inv.viewports[inv.main_viewport_index]
    x0, y0, x1, y1 = vp.bbox
    w, h = x1 - x0, y1 - y0
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{inv.main_epsg}", always_xy=True)
    residuals: list[float] = []
    for i in range(4):
        px = x0 + vp.lpts[2 * i] * w
        py = y0 + vp.lpts[2 * i + 1] * h
        east_pred, north_pred = inv.affine.apply(px, py)
        east_true, north_true = tf.transform(vp.gpts[2 * i + 1], vp.gpts[2 * i])
        residuals.append(((east_pred - east_true) ** 2 + (north_pred - north_true) ** 2) ** 0.5)
    assert max(residuals) < tolerance_m, f"Affine residuals too large (m): {residuals}"
    return residuals


def _print_report(inv: Inventory) -> None:
    print(f"PDF: {inv.pdf_path}")
    print(f"Page size: {inv.page_width:.1f} x {inv.page_height:.1f} pt")
    print()
    print(f"=== {len(inv.ocgs)} OCG layers ===")
    for ocg in inv.ocgs:
        print(f"  xref={ocg.xref:4d}  {ocg.name}")
    print()
    print(f"=== {len(inv.viewports)} viewports ===")
    for i, vp in enumerate(inv.viewports):
        marker = "  *MAIN*" if i == inv.main_viewport_index else ""
        x0, y0, x1, y1 = vp.bbox
        print(f"  [{i}]{marker} {vp.name!r}")
        print(f"      bbox (page pt):     ({x0:.1f}, {y0:.1f}) -> ({x1:.1f}, {y1:.1f})  area={_viewport_area(vp):,.0f}")
        lats = vp.gpts[0::2]
        lons = vp.gpts[1::2]
        print(f"      geographic extent:  lat {min(lats):.4f} .. {max(lats):.4f},  lon {min(lons):.4f} .. {max(lons):.4f}")
        print(f"      CRS: EPSG:{vp.epsg}")
    print()
    a, b, c, d, e, f_ = inv.affine.as_tuple()
    print(f"=== Affine (page pt -> EPSG:{inv.main_epsg} meters) ===")
    print(f"  easting  = {a:+.6f} * x + {b:+.6f} * y + {c:+.4f}")
    print(f"  northing = {d:+.6f} * x + {e:+.6f} * y + {f_:+.4f}")
    residuals = verify_affine(inv)
    print(f"  control-point residuals (m): {[f'{r:.4f}' for r in residuals]}")
    print(f"  pixel scale: ~{abs(a):.3f} m per page point  (1 pt = 1/72 inch)")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python -m ingest.inventory <path-to-geopdf>", file=sys.stderr)
        return 2
    inv = build_inventory(argv[1])
    _print_report(inv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
