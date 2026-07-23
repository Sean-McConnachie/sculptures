"""Nest per-layer DXF cut outlines onto one rectangular sheet.

Scans a directory for ``.dxf`` files (anything else is ignored), reads their
outlines, and packs as many parts as possible onto a rectangular sheet using
axis-aligned bounding boxes (MaxRects, best-short-side-fit) with optional 90°
rotation.  One combined "mother" DXF is written back into the source directory
(``nested.dxf``) or to a custom path.

Unlike the metres-based mesh pipeline, this module works in **millimetres** —
the unit the project's DXF exports (and CNC tooling) already use.  Input DXF
coordinates are taken verbatim and assumed to be mm.

The DXF reader is deliberately minimal, matching :func:`~sculpture.exporters.
write_dxf_layer` output: LWPOLYLINE (and old-style POLYLINE/VERTEX) entities
only; bulge arcs are flattened to their chords and other entity types are
skipped.

CLI (lengths accept unit suffixes — ``1.2m`` == ``120cm`` == ``1200`` mm)::

    uv run python scripts/nest_dxf.py output/wave_parabola/layers \
        --width 1.2m --height 2.4m --spacing 10 --margin 10 --preview
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .progress import get_logger, track

# Under ``python -m`` this module runs as ``__main__``; pin the logger name so
# it stays a child of the configured ``sculpture`` root logger either way.
log = get_logger(__name__ if __name__ != "__main__" else "sculpture.nest")

Point2 = Tuple[float, float]
Outline = Tuple[List[Point2], bool]          # (vertices, closed)

DEFAULT_WIDTH_MM = 1200.0                    # 1.2 m x 2.4 m sheet
DEFAULT_HEIGHT_MM = 2400.0
DEFAULT_SPACING_MM = 10.0                    # gap between parts (router clearance)
DEFAULT_MARGIN_MM = 10.0                     # gap between parts and sheet edge
DEFAULT_OUTPUT_NAME = "nested.dxf"

_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Unit parsing
# --------------------------------------------------------------------------- #

_UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, '"': 25.4}
_LENGTH_RE = re.compile(r'^\s*([0-9]*\.?[0-9]+)\s*(mm|cm|inch|in|m|")?\s*$', re.IGNORECASE)


def parse_length(text: str) -> float:
    """Parse a length like ``1.2m``, ``120cm``, ``4in`` or ``1200`` into mm.

    A bare number is millimetres (the CNC default).
    """
    m = _LENGTH_RE.match(str(text))
    if not m:
        raise ValueError(f"cannot parse length {text!r} (try e.g. '1.2m', '450mm', '18in')")
    value, unit = m.groups()
    return float(value) * _UNIT_TO_MM[(unit or "mm").lower()]


# --------------------------------------------------------------------------- #
# Minimal DXF reading
# --------------------------------------------------------------------------- #

def _dxf_pairs(path: str) -> List[Tuple[int, str]]:
    """Read a DXF file into (group-code, value) pairs, skipping malformed lines."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read().splitlines()
    pairs: List[Tuple[int, str]] = []
    i = 0
    while i + 1 < len(raw):
        try:
            code = int(raw[i].strip())
        except ValueError:
            i += 1                            # resync on a stray line
            continue
        pairs.append((code, raw[i + 1].strip()))
        i += 2
    return pairs


def _xy_of(data: Sequence[Tuple[int, str]]) -> List[Point2]:
    """Collect (10, 20) coordinate pairs from one entity's group codes."""
    pts: List[Point2] = []
    x: Optional[float] = None
    for code, value in data:
        try:
            if code == 10:
                x = float(value)
            elif code == 20 and x is not None:
                pts.append((x, float(value)))
                x = None
        except ValueError:
            x = None
    return pts


def _flag70(data: Sequence[Tuple[int, str]]) -> int:
    for code, value in data:
        if code == 70:
            try:
                return int(value)
            except ValueError:
                return 0
    return 0


def read_dxf_outlines(path: str) -> List[Outline]:
    """Extract polyline outlines from a DXF file.

    Supports LWPOLYLINE and old-style POLYLINE/VERTEX/SEQEND.  Bulge arcs are
    flattened to chords; unsupported entity types are silently skipped.
    """
    # Group the pair stream into entities (split on group code 0).
    entities: List[Tuple[str, List[Tuple[int, str]]]] = []
    current: Optional[List[Tuple[int, str]]] = None
    for code, value in _dxf_pairs(path):
        if code == 0:
            current = []
            entities.append((value.upper(), current))
        elif current is not None:
            current.append((code, value))

    outlines: List[Outline] = []
    pl: Optional[Tuple[List[Point2], bool]] = None       # open POLYLINE
    for name, data in entities:
        if name == "LWPOLYLINE":
            pts = _xy_of(data)
            if len(pts) >= 2:
                outlines.append((pts, bool(_flag70(data) & 1)))
        elif name == "POLYLINE":
            pl = ([], bool(_flag70(data) & 1))
        elif name == "VERTEX" and pl is not None:
            pts = _xy_of(data)
            if pts:
                pl[0].append(pts[0])
        elif name == "SEQEND" and pl is not None:
            if len(pl[0]) >= 2:
                outlines.append(pl)
            pl = None
    return outlines


# --------------------------------------------------------------------------- #
# Parts
# --------------------------------------------------------------------------- #

@dataclass
class Part:
    """One input DXF, normalised so its bounding box sits at the origin."""
    name: str                                 # file stem, used as the DXF layer name
    source: str                               # original file path
    outlines: List[Outline]                   # vertices shifted so bbox min = (0, 0)
    width: float                              # bbox, mm
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height


def _make_part(name: str, source: str, outlines: List[Outline]) -> Optional[Part]:
    xs = [p[0] for pts, _ in outlines for p in pts]
    ys = [p[1] for pts, _ in outlines for p in pts]
    if not xs:
        return None
    x0, y0 = min(xs), min(ys)
    w, h = max(xs) - x0, max(ys) - y0
    if w < _EPS or h < _EPS:
        return None                           # degenerate (zero-area) outline
    shifted = [([(x - x0, y - y0) for x, y in pts], closed) for pts, closed in outlines]
    return Part(name=name, source=source, outlines=shifted, width=w, height=h)


def load_parts(directory: str, exclude: Optional[Set[str]] = None) -> List[Part]:
    """Load every ``.dxf`` in ``directory`` (non-recursive) as a :class:`Part`.

    Non-DXF files are ignored; ``exclude`` holds absolute paths to skip (the
    output file, so re-runs don't ingest a previous nest).
    """
    exclude = {os.path.abspath(p) for p in (exclude or set())}
    names = sorted(
        n for n in os.listdir(directory)
        if n.lower().endswith(".dxf")
        and os.path.abspath(os.path.join(directory, n)) not in exclude
    )
    log.info("Found %d DXF files in %s", len(names), directory)

    parts: List[Part] = []
    bad: List[str] = []
    for n in track(names, "Reading DXF files", total=len(names)):
        path = os.path.join(directory, n)
        try:
            outlines = read_dxf_outlines(path)
        except OSError as exc:
            log.warning("Skipping %s: %s", n, exc)
            bad.append(n)
            continue
        part = _make_part(os.path.splitext(n)[0], path, outlines)
        if part is None:
            bad.append(n)
        else:
            parts.append(part)
    if bad:
        log.warning("Skipped %d file(s) with no usable outline (e.g. %s)", len(bad), bad[0])
    return parts


# --------------------------------------------------------------------------- #
# MaxRects packing (axis-aligned bounding boxes)
# --------------------------------------------------------------------------- #

Rect = Tuple[float, float, float, float]      # x, y, w, h


class _MaxRects:
    """MaxRects packer, best-short-side-fit, bottom-left tie-break."""

    def __init__(self, width: float, height: float):
        self.free: List[Rect] = [(0.0, 0.0, width, height)]

    def insert(self, w: float, h: float, allow_rotate: bool) -> Optional[Tuple[float, float, bool]]:
        """Place a w x h rectangle; returns (x, y, rotated) or None if it won't fit."""
        options = [(w, h, False)]
        if allow_rotate and abs(w - h) > _EPS:
            options.append((h, w, True))
        best = None
        for fx, fy, fw, fh in self.free:
            for rw, rh, rot in options:
                if rw <= fw + _EPS and rh <= fh + _EPS:
                    key = (min(fw - rw, fh - rh), max(fw - rw, fh - rh), fy, fx)
                    if best is None or key < best[0]:
                        best = (key, fx, fy, rw, rh, rot)
        if best is None:
            return None
        _, x, y, rw, rh, rot = best
        self._split((x, y, rw, rh))
        return x, y, rot

    def _split(self, used: Rect) -> None:
        ux, uy, uw, uh = used
        out: List[Rect] = []
        for fx, fy, fw, fh in self.free:
            if (ux >= fx + fw - _EPS or ux + uw <= fx + _EPS
                    or uy >= fy + fh - _EPS or uy + uh <= fy + _EPS):
                out.append((fx, fy, fw, fh))  # no overlap — keep as-is
                continue
            if ux > fx + _EPS:                # slice left of the used rect
                out.append((fx, fy, ux - fx, fh))
            if ux + uw < fx + fw - _EPS:      # right
                out.append((ux + uw, fy, fx + fw - (ux + uw), fh))
            if uy > fy + _EPS:                # below
                out.append((fx, fy, fw, uy - fy))
            if uy + uh < fy + fh - _EPS:      # above
                out.append((fx, uy + uh, fw, fy + fh - (uy + uh)))
        self.free = _prune_contained(out)


def _prune_contained(rects: List[Rect]) -> List[Rect]:
    """Drop any free rect fully contained in another (keeping one of exact twins)."""
    def contains(a: Rect, b: Rect) -> bool:
        return (a[0] <= b[0] + _EPS and a[1] <= b[1] + _EPS
                and a[0] + a[2] >= b[0] + b[2] - _EPS
                and a[1] + a[3] >= b[1] + b[3] - _EPS)

    kept: List[Rect] = []
    for i, r in enumerate(rects):
        redundant = any(
            contains(other, r) and (j < i or not contains(r, other))
            for j, other in enumerate(rects) if j != i
        )
        if not redundant:
            kept.append(r)
    return kept


# --------------------------------------------------------------------------- #
# Nesting
# --------------------------------------------------------------------------- #

@dataclass
class Placement:
    part: Part
    x: float                                  # sheet coords of the part bbox origin, mm
    y: float
    rotated: bool                             # rotated 90° CCW

    def outlines_on_sheet(self) -> List[Outline]:
        """The part's outlines transformed into sheet coordinates."""
        placed: List[Outline] = []
        for pts, closed in self.part.outlines:
            if self.rotated:                  # (u, v) -> (h - v, u): 90° CCW, bbox at origin
                pts = [(self.part.height - v, u) for u, v in pts]
            placed.append(([(u + self.x, v + self.y) for u, v in pts], closed))
        return placed


@dataclass
class NestResult:
    width: float                              # sheet, mm
    height: float
    placements: List[Placement] = field(default_factory=list)
    unplaced: List[Part] = field(default_factory=list)

    @property
    def fill_fraction(self) -> float:
        """Placed bbox area over total sheet area."""
        used = sum(p.part.area for p in self.placements)
        return used / (self.width * self.height) if self.width * self.height > 0 else 0.0


def nest_parts(
    parts: Sequence[Part],
    width_mm: float = DEFAULT_WIDTH_MM,
    height_mm: float = DEFAULT_HEIGHT_MM,
    spacing_mm: float = DEFAULT_SPACING_MM,
    margin_mm: float = DEFAULT_MARGIN_MM,
    allow_rotate: bool = True,
) -> NestResult:
    """Pack ``parts`` onto one sheet, biggest-first, maximising covered area.

    ``spacing_mm`` separates neighbouring parts; ``margin_mm`` keeps them off
    the sheet edge.  Implemented by packing each part inflated by ``spacing``
    into the usable region inflated by the same amount — a standard identity
    that yields exactly ``spacing`` between parts and ``margin`` at the rim.
    """
    usable_w = width_mm - 2 * margin_mm + spacing_mm
    usable_h = height_mm - 2 * margin_mm + spacing_mm
    if usable_w <= 0 or usable_h <= 0:
        raise ValueError("margin leaves no usable sheet area")

    result = NestResult(width=width_mm, height=height_mm)
    packer = _MaxRects(usable_w, usable_h)
    ordered = sorted(parts, key=lambda p: (-p.area, -max(p.width, p.height), p.name))

    # Once the sheet is tight, thousands of identical layers fail the same way;
    # remember failed sizes until the free list changes again.
    failed_sizes: Set[Tuple[float, float]] = set()
    for part in track(ordered, "Nesting parts", total=len(ordered)):
        size = (round(part.width, 6), round(part.height, 6))
        if size in failed_sizes:
            result.unplaced.append(part)
            continue
        spot = packer.insert(part.width + spacing_mm, part.height + spacing_mm, allow_rotate)
        if spot is None:
            failed_sizes.add(size)
            result.unplaced.append(part)
            continue
        failed_sizes.clear()
        x, y, rotated = spot
        result.placements.append(Placement(
            part=part, x=x + margin_mm, y=y + margin_mm, rotated=rotated,
        ))

    log.info(
        "Placed %d/%d parts, %.1f%% of sheet covered (%d left over)",
        len(result.placements), len(ordered), 100.0 * result.fill_fraction,
        len(result.unplaced),
    )
    return result


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def _dxf_layer_name(name: str) -> str:
    """Sanitise a file stem into a DXF-safe layer name."""
    return re.sub(r"[^A-Za-z0-9_\-]", "_", name)[:255] or "0"


def _lwpolyline(lines: List[str], layer: str, pts: Sequence[Point2], closed: bool) -> None:
    lines += [
        "0", "LWPOLYLINE",
        "8", layer,
        "90", str(len(pts)),
        "70", "1" if closed else "0",
    ]
    for x, y in pts:
        lines += ["10", f"{x:.4f}", "20", f"{y:.4f}"]


def write_nested_dxf(result: NestResult, path: str, sheet_outline: bool = True) -> str:
    """Write all placements into one DXF (mm), one layer per source part.

    The sheet boundary goes on layer ``SHEET`` so CAM can zero off it (or
    delete it before cutting).
    """
    lines: List[str] = ["0", "SECTION", "2", "ENTITIES"]
    if sheet_outline:
        w, h = result.width, result.height
        _lwpolyline(lines, "SHEET", [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], True)
    for placement in track(result.placements, "Writing nested DXF", total=len(result.placements)):
        layer = _dxf_layer_name(placement.part.name)
        for pts, closed in placement.outlines_on_sheet():
            _lwpolyline(lines, layer, pts, closed)
    lines += ["0", "ENDSEC", "0", "EOF"]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    log.info("Wrote nested sheet: %s", path)
    return path


def preview_nest(result: NestResult, png_path: Optional[str] = None, show: bool = False) -> None:
    """Draw the nested sheet with matplotlib (optional dependency)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6 * result.height / result.width))
    ax.add_patch(plt.Rectangle((0, 0), result.width, result.height,
                               fill=False, edgecolor="black", linewidth=1.2))
    for placement in result.placements:
        for pts, closed in placement.outlines_on_sheet():
            xs = [p[0] for p in pts] + ([pts[0][0]] if closed else [])
            ys = [p[1] for p in pts] + ([pts[0][1]] if closed else [])
            ax.plot(xs, ys, linewidth=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title(f"{len(result.placements)} parts, {100 * result.fill_fraction:.1f}% covered")
    fig.tight_layout()
    if png_path:
        fig.savefig(png_path, dpi=150)
        log.info("Wrote preview: %s", png_path)
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# One-call API + CLI
# --------------------------------------------------------------------------- #

def nest_directory(
    directory: str,
    width_mm: float = DEFAULT_WIDTH_MM,
    height_mm: float = DEFAULT_HEIGHT_MM,
    spacing_mm: float = DEFAULT_SPACING_MM,
    margin_mm: float = DEFAULT_MARGIN_MM,
    allow_rotate: bool = True,
    output: Optional[str] = None,
    sheet_outline: bool = True,
) -> Tuple[NestResult, str]:
    """Nest every DXF in ``directory`` onto one sheet and write the result.

    Returns ``(result, output_path)``.  Default output is ``nested.dxf``
    inside ``directory``; both it and the chosen ``output`` path are excluded
    from the input scan so re-runs (with or without ``-o``) stay stable.
    """
    out_path = os.path.abspath(output or os.path.join(directory, DEFAULT_OUTPUT_NAME))
    parts = load_parts(
        directory,
        exclude={out_path, os.path.join(directory, DEFAULT_OUTPUT_NAME)},
    )
    if not parts:
        raise ValueError(f"no usable DXF outlines found in {directory}")
    result = nest_parts(
        parts, width_mm=width_mm, height_mm=height_mm,
        spacing_mm=spacing_mm, margin_mm=margin_mm, allow_rotate=allow_rotate,
    )
    if not result.placements:
        raise ValueError(
            f"nothing fits: smallest part is "
            f"{min(parts, key=lambda p: p.area).width:.0f} x "
            f"{min(parts, key=lambda p: p.area).height:.0f} mm"
        )
    write_nested_dxf(result, out_path, sheet_outline=sheet_outline)
    return result, out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m sculpture.nest",
        description="Nest a directory of DXF cut outlines onto one rectangular sheet.",
    )
    ap.add_argument("directory", help="directory containing the .dxf files")
    ap.add_argument("--width", default="1.2m", help="sheet width (default 1.2m; bare numbers are mm)")
    ap.add_argument("--height", default="2.4m", help="sheet height (default 2.4m)")
    ap.add_argument("--spacing", default="10mm", help="gap between parts (default 10mm)")
    ap.add_argument("--margin", default="10mm", help="gap between parts and sheet edge (default 10mm)")
    ap.add_argument("--no-rotate", action="store_true", help="disallow 90° rotation of parts")
    ap.add_argument("--no-sheet-outline", action="store_true", help="omit the SHEET boundary layer")
    ap.add_argument("-o", "--output", default=None,
                    help=f"output DXF path (default <directory>/{DEFAULT_OUTPUT_NAME})")
    ap.add_argument("--preview", action="store_true", help="also write a PNG preview next to the output")
    ap.add_argument("--show", action="store_true", help="open an interactive preview window")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.directory):
        ap.error(f"not a directory: {args.directory}")
    try:
        width, height = parse_length(args.width), parse_length(args.height)
        spacing, margin = parse_length(args.spacing), parse_length(args.margin)
    except ValueError as exc:
        ap.error(str(exc))

    log.info("Sheet %.0f x %.0f mm, spacing %.1f mm, margin %.1f mm", width, height, spacing, margin)
    try:
        result, out_path = nest_directory(
            args.directory, width_mm=width, height_mm=height,
            spacing_mm=spacing, margin_mm=margin,
            allow_rotate=not args.no_rotate, output=args.output,
            sheet_outline=not args.no_sheet_outline,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 1

    if result.unplaced:
        log.warning("%d part(s) did not fit on the sheet (first: %s)",
                    len(result.unplaced), result.unplaced[0].name)
    if args.preview or args.show:
        png = os.path.splitext(out_path)[0] + ".png"
        preview_nest(result, png_path=png if args.preview else None, show=args.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
