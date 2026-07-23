"""Nest per-layer DXF cut outlines onto rectangular sheets.

Scans a directory for ``.dxf`` files (anything else is ignored), reads their
outlines, and greedily packs the parts onto as many sheets as it takes to
place everything.  Packing is **true-shape**: each part is rasterised onto an
occupancy grid (big-int row bitmasks) and dropped bottom-left-first at a set
of candidate angles (default 0/90/180/270), so parts can nest into each
other's concave regions instead of just stacking bounding boxes.  Spacing is
enforced by dilating the stamped mask, so the guaranteed part-to-part gap is
``ceil(spacing/resolution) * resolution >= spacing``.

Outputs land in a folder (default ``<dir>/nested/``): one ``sheet_NNN.dxf``
per sheet, each with the boundary on layer ``SHEET`` and every part on a
layer named after its source file.  Parts too big for an empty sheet are
reported as unplaceable, never silently dropped.

Unlike the metres-based mesh pipeline, this module works in **millimetres** —
the unit the project's DXF exports (and CNC tooling) already use.  Input DXF
coordinates are taken verbatim and assumed to be mm.  The DXF reader is
deliberately minimal, matching :func:`~sculpture.exporters.write_dxf_layer`
output: LWPOLYLINE (and old-style POLYLINE/VERTEX) entities only; bulge arcs
are flattened to their chords and other entity types are skipped.

Identical parts (up to the raster resolution) are grouped, and a full-sheet
layout is re-stamped while the pool still contains the same mix — thousands
of repeated layers cost only a handful of real packing runs.

CLI (lengths accept unit suffixes — ``1.2m`` == ``120cm`` == ``1200`` mm)::

    uv run python scripts/nest_dxf.py output/wave_parabola/layers \
        --width 1.2m --height 2.4m --spacing 10 --resolution 4 --preview
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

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
DEFAULT_RESOLUTION_MM = 4.0                  # occupancy-grid cell size
DEFAULT_ANGLES = (0.0, 90.0, 180.0, 270.0)   # candidate part rotations, deg CCW
DEFAULT_OUTPUT_NAME = "nested"               # folder created inside the input dir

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

def _shoelace(pts: Sequence[Point2]) -> float:
    a = 0.0
    for i in range(len(pts)):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % len(pts)]
        a += x0 * y1 - x1 * y0
    return abs(a) * 0.5


@dataclass
class Part:
    """One input DXF, normalised so its bounding box sits at the origin."""
    name: str                                 # file stem, used as the DXF layer name
    source: str                               # original file path
    outlines: List[Outline]                   # vertices shifted so bbox min = (0, 0)
    width: float                              # bbox, mm
    height: float
    poly_area: float                          # material area (shoelace), mm^2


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
    area = sum(_shoelace(pts) for pts, closed in shifted if closed) or w * h
    return Part(name=name, source=source, outlines=shifted, width=w, height=h,
                poly_area=area)


def load_parts(directory: str) -> List[Part]:
    """Load every ``.dxf`` in ``directory`` (non-recursive) as a :class:`Part`.

    Non-DXF files and subdirectories (like a previous ``nested/`` output
    folder) are ignored.
    """
    names = sorted(
        n for n in os.listdir(directory)
        if n.lower().endswith(".dxf")
        and os.path.isfile(os.path.join(directory, n))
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
# Rotation + rasterisation
# --------------------------------------------------------------------------- #

def _rotate_normalized(outlines: List[Outline], angle_deg: float) -> Tuple[List[Outline], float, float]:
    """Rotate outlines CCW and shift so the new bbox min is (0, 0).

    Returns ``(outlines, width, height)``.  Used both to build placement
    masks and to emit final geometry, so the two always agree.
    """
    if angle_deg % 360.0 == 0.0:
        w = max(p[0] for pts, _ in outlines for p in pts)
        h = max(p[1] for pts, _ in outlines for p in pts)
        return outlines, w, h
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    rot = [([(x * c - y * s, x * s + y * c) for x, y in pts], closed)
           for pts, closed in outlines]
    xs = [p[0] for pts, _ in rot for p in pts]
    ys = [p[1] for pts, _ in rot for p in pts]
    x0, y0 = min(xs), min(ys)
    out = [([(x - x0, y - y0) for x, y in pts], closed) for pts, closed in rot]
    return out, max(xs) - x0, max(ys) - y0


def _rasterize(outlines: List[Outline], w_mm: float, h_mm: float, res: float) -> Tuple[List[int], int, int]:
    """Rasterise outlines onto a cell grid; bit x of ``rows[y]`` = cell (x, y).

    Conservative: every cell the boundary passes through is marked (sampled at
    res/2 steps), plus an even-odd interior fill at each row centre.
    """
    gw = max(1, math.ceil(w_mm / res - _EPS))
    gh = max(1, math.ceil(h_mm / res - _EPS))
    rows = [0] * gh
    for pts, closed in outlines:
        n = len(pts)
        edges = range(n if closed else n - 1)
        # boundary cells
        for i in edges:
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            steps = int(max(abs(x1 - x0), abs(y1 - y0)) / (res * 0.5)) + 1
            for k in range(steps + 1):
                t = k / steps
                cx = min(gw - 1, max(0, int((x0 + (x1 - x0) * t) / res)))
                cy = min(gh - 1, max(0, int((y0 + (y1 - y0) * t) / res)))
                rows[cy] |= 1 << cx
        # interior fill (even-odd crossings at the row centre)
        if closed:
            for j in range(gh):
                yc = (j + 0.5) * res
                xs: List[float] = []
                for i in range(n):
                    ax, ay = pts[i]
                    bx, by = pts[(i + 1) % n]
                    if (ay <= yc < by) or (by <= yc < ay):
                        xs.append(ax + (yc - ay) * (bx - ax) / (by - ay))
                xs.sort()
                for k in range(0, len(xs) - 1, 2):
                    a = min(gw - 1, max(0, int(xs[k] / res)))
                    b = min(gw - 1, max(0, int(xs[k + 1] / res)))
                    rows[j] |= ((1 << (b - a + 1)) - 1) << a
    return rows, gw, gh


def _runs_of(row: int) -> List[Tuple[int, int]]:
    """Decompose a row bitmask into maximal runs of set bits: (start, length)."""
    runs: List[Tuple[int, int]] = []
    shift = 0
    while row:
        tz = (row & -row).bit_length() - 1
        row >>= tz
        shift += tz
        length = (~row & (row + 1)).bit_length() - 1
        runs.append((shift, length))
        row >>= length
        shift += length
    return runs


def _run_positions(free: int, length: int) -> int:
    """Bitmask of positions p where ``free`` has >= ``length`` set bits from p."""
    r = free
    covered = 1
    while covered < length:
        step = min(covered, length - covered)
        r &= r >> step
        covered += step
    return r


@dataclass
class _Mask:
    """A part at one angle, rasterised for placement tests and stamping."""
    rows: List[int]
    w: int
    h: int
    cells: int
    row_cells: List[int]
    row_runs: List[List[Tuple[int, int]]]
    stamp: List[int]                          # rows dilated by ``dilate`` cells
    dilate: int                               # stamp offset is (-dilate, -dilate)


def _make_mask(outlines: List[Outline], w_mm: float, h_mm: float, res: float, dilate: int) -> _Mask:
    rows, gw, gh = _rasterize(outlines, w_mm, h_mm, res)
    # Chebyshev dilation by ``dilate`` cells -> guaranteed gap >= dilate*res.
    d = dilate
    horiz = []
    for r in rows:
        v = r << d                            # shift into stamp space (offset -d)
        acc = v
        for k in range(1, d + 1):
            acc |= (v << k) | (v >> k)
        horiz.append(acc)
    stamp = []
    for j in range(gh + 2 * d):
        acc = 0
        for i in range(max(0, j - 2 * d), min(gh, j + 1)):
            acc |= horiz[i]
        stamp.append(acc)
    return _Mask(
        rows=rows, w=gw, h=gh,
        cells=sum(bin(r).count("1") for r in rows),
        row_cells=[bin(r).count("1") for r in rows],
        row_runs=[_runs_of(r) for r in rows],
        stamp=stamp, dilate=d,
    )


# --------------------------------------------------------------------------- #
# Occupancy grid + bottom-left-fill search
# --------------------------------------------------------------------------- #

class _Grid:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.full = (1 << w) - 1
        self.rows = [0] * h
        self.free_rows = [self.full] * h
        self.free_counts = [w] * h
        self.free_cells = w * h

    def stamp(self, mask: _Mask, x: int, y: int) -> None:
        d = mask.dilate
        for j, v in enumerate(mask.stamp):
            gy = y - d + j
            if not v or not (0 <= gy < self.h):
                continue
            sx = x - d
            vv = (v << sx) if sx >= 0 else (v >> -sx)
            vv &= self.full
            after = self.rows[gy] | vv
            if after != self.rows[gy]:
                self.rows[gy] = after
                self.free_rows[gy] = self.full & ~after
                cnt = bin(self.free_rows[gy]).count("1")
                self.free_cells += cnt - self.free_counts[gy]
                self.free_counts[gy] = cnt


def _find_spot(grid: _Grid, masks: Sequence[Tuple[float, _Mask]]) -> Optional[Tuple[int, int, float, _Mask]]:
    """Best feasible placement across all candidate angles.

    Greedy objective: minimise the placement's top edge (``y + h`` — keeps the
    skyline low, so a wastefully-rotated tall footprint never beats a snug
    one), then leftmost.  Returns ``(x, y, angle, mask)`` in cells, or None.
    Per grid row a run of ``L`` mask cells needs ``L`` consecutive free cells,
    found for every x at once with a shift-AND trick — no per-position scan.
    """
    min_h = min(m.h for _, m in masks)
    best: Optional[Tuple[int, int, int, float, _Mask]] = None    # (top, x, y, angle, mask)
    for y in range(grid.h - min_h + 1):
        if best is not None and y + min_h > best[0]:
            break                             # nothing below can improve the top edge
        for angle, m in masks:
            if y + m.h > grid.h:
                continue
            if best is not None and y + m.h > best[0]:
                continue                      # this angle can no longer win
            # cheap necessary condition: enough free cells in every row
            if any(grid.free_counts[y + i] < m.row_cells[i] for i in range(m.h)):
                continue
            ok = (1 << (grid.w - m.w + 1)) - 1    # candidate x positions
            for i in range(m.h):
                free = grid.free_rows[y + i]
                for start, length in m.row_runs[i]:
                    ok &= _run_positions(free, length) >> start
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                x = (ok & -ok).bit_length() - 1
                if best is None or (y + m.h, x) < (best[0], best[1]):
                    best = (y + m.h, x, y, angle, m)
    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


# --------------------------------------------------------------------------- #
# Nesting
# --------------------------------------------------------------------------- #

@dataclass
class Placement:
    part: Part
    x: float                                  # sheet coords of the rotated bbox origin, mm
    y: float
    angle: float                              # CCW rotation, degrees

    def outlines_on_sheet(self) -> List[Outline]:
        """The part's outlines rotated and translated into sheet coordinates."""
        rotated, _, _ = _rotate_normalized(self.part.outlines, self.angle)
        return [([(u + self.x, v + self.y) for u, v in pts], closed)
                for pts, closed in rotated]


@dataclass
class Sheet:
    width: float                              # mm
    height: float
    placements: List[Placement] = field(default_factory=list)

    @property
    def fill_fraction(self) -> float:
        """Placed material (polygon) area over total sheet area."""
        used = sum(p.part.poly_area for p in self.placements)
        return used / (self.width * self.height) if self.width * self.height > 0 else 0.0


@dataclass
class NestResult:
    width: float
    height: float
    sheets: List[Sheet] = field(default_factory=list)
    unplaceable: List[Part] = field(default_factory=list)   # too big for an empty sheet
    leftover: List[Part] = field(default_factory=list)      # hit --max-sheets cap

    @property
    def placed(self) -> int:
        return sum(len(s.placements) for s in self.sheets)


@dataclass
class _ShapeGroup:
    """Parts identical at raster resolution share masks, caches and layouts."""
    parts: Deque[Part]
    masks: List[Tuple[float, _Mask]]          # angles that fit the empty grid
    cells: int                                # smallest mask cell count (area prefilter)


def nest_parts(
    parts: Sequence[Part],
    width_mm: float = DEFAULT_WIDTH_MM,
    height_mm: float = DEFAULT_HEIGHT_MM,
    spacing_mm: float = DEFAULT_SPACING_MM,
    margin_mm: float = DEFAULT_MARGIN_MM,
    angles: Sequence[float] = DEFAULT_ANGLES,
    resolution_mm: float = DEFAULT_RESOLUTION_MM,
    max_sheets: int = 0,
) -> NestResult:
    """Pack ``parts`` onto as many sheets as needed, biggest-first.

    Greedy bottom-left-fill on an occupancy grid: per part the candidate
    ``angles`` are tried and the lowest-then-leftmost spot wins.  A sheet is
    finished when no remaining part fits (occupancy only grows, so a shape
    that failed once cannot fit later on the same sheet); full-sheet layouts
    are re-stamped while the remaining pool still contains the same shape mix.
    """
    res = resolution_mm
    gw = int((width_mm - 2 * margin_mm) / res)
    gh = int((height_mm - 2 * margin_mm) / res)
    if gw < 1 or gh < 1:
        raise ValueError("margin leaves no usable sheet area")
    dilate = math.ceil(spacing_mm / res - _EPS) if spacing_mm > 0 else 0
    angles = list(dict.fromkeys(a % 360.0 for a in angles)) or [0.0]

    result = NestResult(width=width_mm, height=height_mm)

    # -- group parts identical at raster resolution ------------------------- #
    by_outline: Dict[tuple, List[Part]] = {}
    for part in parts:
        key = tuple((closed, tuple((round(x, 2), round(y, 2)) for x, y in pts))
                    for pts, closed in part.outlines)
        by_outline.setdefault(key, []).append(part)

    by_mask: Dict[tuple, _ShapeGroup] = {}
    for plist in track(list(by_outline.values()), "Rasterising shapes", total=len(by_outline)):
        rep = plist[0]
        base_rows, bw, bh = _rasterize(rep.outlines, rep.width, rep.height, res)
        mkey = (bw, bh, tuple(base_rows))
        group = by_mask.get(mkey)
        if group is None:
            masks = []
            for a in angles:
                outl, w, h = _rotate_normalized(rep.outlines, a)
                m = _make_mask(outl, w, h, res, dilate)
                if m.w <= gw and m.h <= gh:
                    masks.append((a, m))
            group = _ShapeGroup(parts=deque(), masks=masks,
                                cells=min((m.cells for _, m in masks), default=0))
            by_mask[mkey] = group
        group.parts.extend(sorted(plist, key=lambda p: p.name))

    groups = sorted(by_mask.values(), key=lambda g: -g.cells)
    for g in groups:
        if not g.masks:                       # doesn't fit an empty sheet at any angle
            result.unplaceable.extend(g.parts)
            g.parts.clear()
    if result.unplaceable:
        log.warning("%d part(s) are larger than the usable sheet and cannot be placed "
                    "(first: %s)", len(result.unplaceable), result.unplaceable[0].name)
    total = sum(len(g.parts) for g in groups)
    log.info("Nesting %d parts (%d distinct shapes) onto %.0f x %.0f mm sheets, "
             "%d candidate angle(s), %.1f mm grid",
             total, sum(1 for g in groups if g.parts), width_mm, height_mm,
             len(angles), res)

    # -- sheet loop --------------------------------------------------------- #
    def to_mm(cx: int, cy: int) -> Tuple[float, float]:
        return margin_mm + cx * res, margin_mm + cy * res

    remaining = total
    while remaining > 0:
        if max_sheets and len(result.sheets) >= max_sheets:
            for g in groups:
                result.leftover.extend(g.parts)
                g.parts.clear()
            log.warning("Stopped at --max-sheets=%d with %d part(s) left over",
                        max_sheets, len(result.leftover))
            break

        grid = _Grid(gw, gh)
        sheet = Sheet(width=width_mm, height=height_mm)
        layout: List[Tuple[_ShapeGroup, float, int, int]] = []
        for g in groups:
            # occupancy only grows: once this shape fails, skip its remaining copies
            while g.parts:
                if g.cells > grid.free_cells:
                    break
                spot = _find_spot(grid, g.masks)
                if spot is None:
                    break
                x, y, angle, mask = spot
                grid.stamp(mask, x, y)
                mx, my = to_mm(x, y)
                sheet.placements.append(Placement(part=g.parts.popleft(),
                                                  x=mx, y=my, angle=angle))
                layout.append((g, angle, x, y))
        if not layout:                        # cannot happen while masks fit, but be safe
            for g in groups:
                result.leftover.extend(g.parts)
                g.parts.clear()
            log.error("No part could be placed on an empty sheet; %d left over",
                      len(result.leftover))
            break
        result.sheets.append(sheet)
        remaining -= len(sheet.placements)
        log.info("Sheet %d: %d parts, %.1f%% material fill, %d part(s) remaining",
                 len(result.sheets), len(sheet.placements),
                 100 * sheet.fill_fraction, remaining)

        # -- re-stamp the same layout while the pool allows ----------------- #
        needs = Counter(id(g) for g, _, _, _ in layout)
        while remaining > 0 and all(len(g.parts) >= n for g, n in
                                    {id(g): (g, needs[id(g)]) for g, _, _, _ in layout}.values()):
            if max_sheets and len(result.sheets) >= max_sheets:
                break
            copy = Sheet(width=width_mm, height=height_mm)
            for g, angle, x, y in layout:
                mx, my = to_mm(x, y)
                copy.placements.append(Placement(part=g.parts.popleft(),
                                                 x=mx, y=my, angle=angle))
            result.sheets.append(copy)
            remaining -= len(copy.placements)
        remaining = sum(len(g.parts) for g in groups)

    log.info("Placed %d/%d parts on %d sheet(s)", result.placed, len(parts),
             len(result.sheets))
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


def write_sheet_dxf(sheet: Sheet, path: str, sheet_outline: bool = True) -> str:
    """Write one sheet's placements into a DXF (mm), one layer per source part.

    The sheet boundary goes on layer ``SHEET`` so CAM can zero off it (or
    delete it before cutting).
    """
    lines: List[str] = ["0", "SECTION", "2", "ENTITIES"]
    if sheet_outline:
        w, h = sheet.width, sheet.height
        _lwpolyline(lines, "SHEET", [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)], True)
    for placement in sheet.placements:
        layer = _dxf_layer_name(placement.part.name)
        for pts, closed in placement.outlines_on_sheet():
            _lwpolyline(lines, layer, pts, closed)
    lines += ["0", "ENDSEC", "0", "EOF"]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


# Backwards-compat alias for the v1 single-sheet API name.
write_nested_dxf = write_sheet_dxf

_SHEET_FILE_RE = re.compile(r"^sheet_\d+\.(dxf|png)$")


def write_nest_output(result: NestResult, outdir: str, sheet_outline: bool = True) -> List[str]:
    """Write every sheet as ``sheet_NNN.dxf`` inside ``outdir``.

    Stale ``sheet_*.dxf``/``.png`` files from a previous run are removed first
    so the folder never mixes two nests.
    """
    os.makedirs(outdir, exist_ok=True)
    stale = [n for n in os.listdir(outdir) if _SHEET_FILE_RE.match(n)]
    if stale:
        log.info("Removing %d stale sheet file(s) from %s", len(stale), outdir)
        for n in stale:
            os.remove(os.path.join(outdir, n))

    written: List[str] = []
    for i, sheet in enumerate(track(result.sheets, "Writing sheets", total=len(result.sheets))):
        path = os.path.join(outdir, f"sheet_{i:03d}.dxf")
        written.append(write_sheet_dxf(sheet, path, sheet_outline=sheet_outline))
    log.info("Wrote %d sheet DXF(s) -> %s/", len(written), outdir)
    return written


def preview_sheet(sheet: Sheet, index: int, png_path: Optional[str] = None, show: bool = False) -> None:
    """Draw one nested sheet with matplotlib (optional dependency)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6 * sheet.height / sheet.width))
    ax.add_patch(plt.Rectangle((0, 0), sheet.width, sheet.height,
                               fill=False, edgecolor="black", linewidth=1.2))
    for placement in sheet.placements:
        for pts, closed in placement.outlines_on_sheet():
            xs = [p[0] for p in pts] + ([pts[0][0]] if closed else [])
            ys = [p[1] for p in pts] + ([pts[0][1]] if closed else [])
            ax.plot(xs, ys, linewidth=0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("mm")
    ax.set_title(f"sheet {index}: {len(sheet.placements)} parts, "
                 f"{100 * sheet.fill_fraction:.1f}% material fill")
    fig.tight_layout()
    if png_path:
        fig.savefig(png_path, dpi=150)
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
    angles: Sequence[float] = DEFAULT_ANGLES,
    resolution_mm: float = DEFAULT_RESOLUTION_MM,
    max_sheets: int = 0,
    output: Optional[str] = None,
    sheet_outline: bool = True,
) -> Tuple[NestResult, str]:
    """Nest every DXF in ``directory`` onto sheets and write one DXF per sheet.

    Returns ``(result, output_dir)``.  Output goes to the ``output`` folder
    (default ``<directory>/nested/``); being a subdirectory, it is naturally
    excluded from the non-recursive input scan.
    """
    outdir = os.path.abspath(output or os.path.join(directory, DEFAULT_OUTPUT_NAME))
    parts = load_parts(directory)
    if not parts:
        raise ValueError(f"no usable DXF outlines found in {directory}")
    result = nest_parts(
        parts, width_mm=width_mm, height_mm=height_mm,
        spacing_mm=spacing_mm, margin_mm=margin_mm,
        angles=angles, resolution_mm=resolution_mm, max_sheets=max_sheets,
    )
    if not result.sheets:
        raise ValueError("nothing could be placed — are the parts larger than the sheet?")
    write_nest_output(result, outdir, sheet_outline=sheet_outline)
    return result, outdir


def _parse_angles(spec: str) -> List[float]:
    return [float(a) for a in spec.split(",") if a.strip() != ""]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python scripts/nest_dxf.py",
        description="Nest a directory of DXF cut outlines onto rectangular sheets.",
    )
    ap.add_argument("directory", help="directory containing the .dxf files")
    ap.add_argument("--width", default="1.2m", help="sheet width (default 1.2m; bare numbers are mm)")
    ap.add_argument("--height", default="2.4m", help="sheet height (default 2.4m)")
    ap.add_argument("--spacing", default="10mm", help="minimum gap between parts (default 10mm)")
    ap.add_argument("--margin", default="10mm", help="gap between parts and sheet edge (default 10mm)")
    ap.add_argument("--resolution", default="4mm",
                    help="occupancy-grid cell size (default 4mm; finer = tighter but slower)")
    ap.add_argument("--angles", default=None,
                    help="comma-separated candidate rotations in degrees (default 0,90,180,270)")
    ap.add_argument("--angle-step", type=float, default=None,
                    help="try every multiple of this angle instead (e.g. 45)")
    ap.add_argument("--max-sheets", type=int, default=0,
                    help="stop after this many sheets (default: as many as needed)")
    ap.add_argument("--no-sheet-outline", action="store_true", help="omit the SHEET boundary layer")
    ap.add_argument("-o", "--output", default=None,
                    help=f"output folder (default <directory>/{DEFAULT_OUTPUT_NAME}/)")
    ap.add_argument("--preview", action="store_true", help="also write a PNG per sheet")
    ap.add_argument("--show", action="store_true", help="open the first sheet in a window")
    args = ap.parse_args(argv)

    if not os.path.isdir(args.directory):
        ap.error(f"not a directory: {args.directory}")
    try:
        width, height = parse_length(args.width), parse_length(args.height)
        spacing, margin = parse_length(args.spacing), parse_length(args.margin)
        resolution = parse_length(args.resolution)
        if args.angle_step:
            angles = [k * args.angle_step for k in range(max(1, int(360 / args.angle_step)))]
        elif args.angles is not None:
            angles = _parse_angles(args.angles)
        else:
            angles = list(DEFAULT_ANGLES)
    except ValueError as exc:
        ap.error(str(exc))

    log.info("Sheet %.0f x %.0f mm, spacing %.1f mm, margin %.1f mm", width, height, spacing, margin)
    try:
        result, outdir = nest_directory(
            args.directory, width_mm=width, height_mm=height,
            spacing_mm=spacing, margin_mm=margin,
            angles=angles, resolution_mm=resolution, max_sheets=args.max_sheets,
            output=args.output, sheet_outline=not args.no_sheet_outline,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 1

    if result.unplaceable:
        log.warning("%d part(s) could not be placed on any sheet (first: %s)",
                    len(result.unplaceable), result.unplaceable[0].name)
    if args.preview:
        for i, sheet in enumerate(track(result.sheets, "Writing previews",
                                        total=len(result.sheets))):
            preview_sheet(sheet, i, png_path=os.path.join(outdir, f"sheet_{i:03d}.png"))
    if args.show:
        if len(result.sheets) > 1:
            log.info("--show displays sheet 0 of %d; use --preview for the rest",
                     len(result.sheets))
        preview_sheet(result.sheets[0], 0, show=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
