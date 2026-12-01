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

    uv run python scripts/nest_dxf.py output/wave_parabola/default/layers \
        --width 1.2m --height 2.4m --spacing 10 --resolution 4 --preview
"""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
import time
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
DEFAULT_ANGLES = (0.0, 90.0, 180.0, 270.0)   # candidate part rotations, deg CCW
DEFAULT_OUTPUT_NAME = "nested"               # folder created inside the input dir

# Effort presets: how hard to try per part.  Explicit parameters always win
# over the preset (e.g. --resolution overrides the preset's grid size).
# window_mm: how far past the first feasible row to keep collecting candidate
# positions; max_cands: how many candidates to contact-score per placement
# (1 = plain lowest-top greedy); compaction: settle-and-refill passes per sheet.
# restarts: seeded re-packs per sheet with jittered order (seed 0 is always
# the plain biggest-first order, so more restarts can only improve a sheet).
# restarts counts attempts per sheet: 0 = plain greedy, 1 = scored, 2+ = jittered.
EFFORT_PRESETS = {
    "quick":  dict(resolution_mm=4.0, window_mm=0.0,    max_cands=1,   compaction=0, restarts=1, spooning=False),
    "normal": dict(resolution_mm=3.0, window_mm=150.0,  max_cands=48,  compaction=1, restarts=2, spooning=False),
    "hard":   dict(resolution_mm=2.0, window_mm=400.0,  max_cands=96,  compaction=2, restarts=4, spooning=False),
    "max":    dict(resolution_mm=1.5, window_mm=1000.0, max_cands=160, compaction=3, restarts=8, spooning=True),
}
DEFAULT_EFFORT = "normal"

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
    outline_names: Optional[List[str]] = None  # per-outline DXF layer names (clusters)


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


def _disc_offsets(spacing_mm: float, res: float) -> List[Tuple[int, int]]:
    """Exact conservative spacing disc: per vertical cell offset ``dy``, the
    largest ``|dx|`` whose two cells can still be closer than ``spacing``.

    Two cells at offset (dx, dy) are blocked iff their minimum edge-to-edge
    distance ``res * hypot(max(|dx|-1,0), max(|dy|-1,0))`` is < spacing.  This
    guarantees a real gap >= spacing while wasting far less area than the old
    Chebyshev square (which over-blocked the diagonal corners by ~40%).
    """
    if spacing_mm <= 0:
        return [(0, 0)]                       # still block direct overlap
    s = spacing_mm / res
    out: List[Tuple[int, int]] = []
    dy = 0
    while max(dy - 1, 0) < s:
        t = math.sqrt(s * s - max(dy - 1, 0) ** 2)
        out.append((dy, int(t + 1.0 - 1e-9)))     # |dx|-1 < t  ->  |dx| <= int(t+1-eps)
        dy += 1
    return out


@dataclass
class _Mask:
    """A part at one angle, rasterised for placement tests and stamping."""
    rows: List[int]
    w: int
    h: int
    cells: int
    row_cells: List[int]
    row_runs: List[List[Tuple[int, int]]]
    stamp: List[int]                          # rows dilated by the spacing disc
    px: int                                   # stamp offset is (-px, -py)
    py: int
    dil1: Optional[List[int]] = None          # rows dilated by 1 cell, offset (-1,-1)


def _dil1(mask: _Mask) -> List[int]:
    """Mask dilated by one cell (lazy) — the part plus its touching halo."""
    if mask.dil1 is None:
        horiz = [(r << 1) | (r << 2) | r for r in mask.rows]   # offset -1
        out = [0] * (mask.h + 2)
        for i, v in enumerate(horiz):
            out[i] |= v
            out[i + 1] |= v
            out[i + 2] |= v
        mask.dil1 = out
    return mask.dil1


def _contact_score(grid: _Grid, mask: _Mask, x: int, y: int) -> int:
    """Touching-perimeter score: cells of the part's 1-cell halo that overlap
    occupied cells (weight 2) or fall off the sheet edge (weight 1).

    Part-part contact outweighs border contact — otherwise a part hugging a
    long sheet edge beats genuinely interlocking with its neighbours.
    """
    rows = _dil1(mask)
    sx = x - 1
    border = 0
    part = 0
    for j, v in enumerate(rows):
        if not v:
            continue
        gy = y - 1 + j
        if gy < 0 or gy >= grid.h:
            border += v.bit_count()           # halo row beyond the top/bottom edge
            continue
        if sx >= 0:
            vv = v << sx
        else:
            border += (v & ((1 << -sx) - 1)).bit_count()   # halo past the left edge
            vv = v >> -sx
        over = vv >> grid.w
        if over:
            border += over.bit_count()        # halo past the right edge
        part += (vv & grid.full & grid.rows[gy]).bit_count()
    return 2 * part + border


def _make_mask(outlines: List[Outline], w_mm: float, h_mm: float, res: float,
               offsets: Sequence[Tuple[int, int]]) -> _Mask:
    rows, gw, gh = _rasterize(outlines, w_mm, h_mm, res)
    px = max(dx for _, dx in offsets)
    py = max(dy for dy, _ in offsets)
    hcache: Dict[int, List[int]] = {}

    def hdil(k: int) -> List[int]:            # rows dilated horizontally by k cells
        if k not in hcache:
            out = []
            for r in rows:
                v = r << px                   # shift into stamp space (offset -px)
                acc = v
                for sft in range(1, k + 1):
                    acc |= (v << sft) | (v >> sft)
                out.append(acc)
            hcache[k] = out
        return hcache[k]

    stamp = [0] * (gh + 2 * py)
    for dy, dxmax in offsets:
        hd = hdil(dxmax)
        for i in range(gh):
            stamp[i + py + dy] |= hd[i]
            if dy:
                stamp[i + py - dy] |= hd[i]
    return _Mask(
        rows=rows, w=gw, h=gh,
        cells=sum(r.bit_count() for r in rows),
        row_cells=[r.bit_count() for r in rows],
        row_runs=[_runs_of(r) for r in rows],
        stamp=stamp, px=px, py=py,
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
        sx = x - mask.px
        for j, v in enumerate(mask.stamp):
            gy = y - mask.py + j
            if not v or not (0 <= gy < self.h):
                continue
            vv = (v << sx) if sx >= 0 else (v >> -sx)
            vv &= self.full
            after = self.rows[gy] | vv
            if after != self.rows[gy]:
                self.rows[gy] = after
                self.free_rows[gy] = self.full & ~after
                cnt = self.free_rows[gy].bit_count()
                self.free_cells += cnt - self.free_counts[gy]
                self.free_counts[gy] = cnt


def _feasible_x(grid: _Grid, m: _Mask, y: int) -> int:
    """Bitmask of feasible x positions for mask ``m`` at row ``y``.

    Per grid row a run of ``L`` mask cells needs ``L`` consecutive free cells,
    found for every x at once with a shift-AND trick — no per-position scan.
    """
    # cheap necessary condition: enough free cells in every row
    if any(grid.free_counts[y + i] < m.row_cells[i] for i in range(m.h)):
        return 0
    ok = (1 << (grid.w - m.w + 1)) - 1
    for i in range(m.h):
        free = grid.free_rows[y + i]
        for start, length in m.row_runs[i]:
            ok &= _run_positions(free, length) >> start
            if not ok:
                return 0
        if not ok:
            return 0
    return ok


def _find_spot(
    grid: _Grid,
    masks: Sequence[Tuple[float, _Mask]],
    window: int = 0,
    max_cands: int = 1,
) -> Optional[Tuple[int, int, float, _Mask]]:
    """Best feasible placement across all candidate angles.

    With ``max_cands <= 1``: plain greedy — minimise the placement's top edge
    (``y + h`` keeps the skyline low, so a wastefully-rotated tall footprint
    never beats a snug one), then leftmost.

    With ``max_cands > 1``: collect locally-touching candidate positions (run
    edges of the feasible-x bitmask) from the first feasible row up to
    ``window`` rows past it, score each by :func:`_contact_score`, and return
    the snuggest (max contact, then lowest top, then leftmost).

    Returns ``(x, y, angle, mask)`` in cells, or None.
    """
    min_h = min(m.h for _, m in masks)
    if max_cands <= 1:
        best: Optional[Tuple[int, int, int, float, _Mask]] = None   # (top, x, y, angle, mask)
        for y in range(grid.h - min_h + 1):
            if best is not None and y + min_h > best[0]:
                break                         # nothing below can improve the top edge
            for angle, m in masks:
                if y + m.h > grid.h:
                    continue
                if best is not None and y + m.h > best[0]:
                    continue                  # this angle can no longer win
                ok = _feasible_x(grid, m, y)
                if ok:
                    x = (ok & -ok).bit_length() - 1
                    if best is None or (y + m.h, x) < (best[0], best[1]):
                        best = (y + m.h, x, y, angle, m)
        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    # scored mode
    cands: List[Tuple[int, int, float, _Mask]] = []
    y_first: Optional[int] = None
    for y in range(grid.h - min_h + 1):
        if y_first is not None and (y > y_first + window or len(cands) >= max_cands):
            break
        for angle, m in masks:
            if y + m.h > grid.h:
                continue
            ok = _feasible_x(grid, m, y)
            if not ok:
                continue
            if y_first is None:
                y_first = y
            # run edges: positions touching an obstacle (or edge) left or right
            touch = (ok & ~(ok << 1)) | (ok & ~(ok >> 1))
            taken = 0
            while touch and taken < 4:
                x = (touch & -touch).bit_length() - 1
                cands.append((x, y, angle, m))
                touch &= touch - 1
                taken += 1
    if not cands:
        return None
    best_key = None
    best_cand = None
    for x, y, angle, m in cands:
        key = (-_contact_score(grid, m, x, y), y + m.h, x)
        if best_key is None or key < best_key:
            best_key, best_cand = key, (x, y, angle, m)
    return best_cand


# --------------------------------------------------------------------------- #
# Sheet packing (greedy fill + settle-and-refill compaction)
# --------------------------------------------------------------------------- #

_LayoutEntry = Tuple["_ShapeGroup", float, int, int, "_Mask"]   # (group, angle, x, y, mask)


def _grid_from(gw: int, gh: int, layout: Sequence[_LayoutEntry], skip: int = -1) -> _Grid:
    grid = _Grid(gw, gh)
    for i, (_, _, x, y, m) in enumerate(layout):
        if i != skip:
            grid.stamp(m, x, y)
    return grid


def _settle_pass(gw: int, gh: int, layout: List[_LayoutEntry],
                 window: int, max_cands: int) -> bool:
    """Re-drop every part with the others fixed; keep strictly lower spots.

    Acceptance is monotone in (top, x) so the pass always terminates; freed
    room is exploited by the refill pass that follows.
    """
    moved = False
    for i, (g, angle, x, y, m) in enumerate(layout):
        grid = _grid_from(gw, gh, layout, skip=i)
        spot = _find_spot(grid, g.masks, window=window, max_cands=max_cands)
        if spot is not None:
            nx, ny, nangle, nm = spot
            if (ny + nm.h, nx) < (y + m.h, x):
                layout[i] = (g, nangle, nx, ny, nm)
                moved = True
    return moved


def _pack_sheet(
    order: Sequence["_ShapeGroup"],
    avail: Dict[int, int],
    gw: int,
    gh: int,
    window: int,
    max_cands: int,
    compaction: int,
) -> List[_LayoutEntry]:
    """Pack one sheet from ``avail`` (counts keyed by id(group); mutated).

    A fill pass walks ``order`` biggest-first, placing copies until each shape
    stops fitting (occupancy only grows during a pass, so one failure per
    shape suffices).  ``compaction`` settle-and-refill rounds then re-drop
    parts into snugger spots and try the pool again in the space that opens.
    """
    grid = _Grid(gw, gh)

    def fill_pass(grid: _Grid) -> bool:
        added = False
        failed: set = set()
        for g in order:
            if avail.get(id(g), 0) <= 0 or id(g) in failed:
                continue
            while avail[id(g)] > 0:
                if g.cells > grid.free_cells:
                    failed.add(id(g))
                    break
                spot = _find_spot(grid, g.masks, window=window, max_cands=max_cands)
                if spot is None:
                    failed.add(id(g))
                    break
                x, y, angle, m = spot
                grid.stamp(m, x, y)
                layout.append((g, angle, x, y, m))
                avail[id(g)] -= 1
                added = True
        return added

    layout: List[_LayoutEntry] = []
    fill_pass(grid)
    for _ in range(compaction):
        moved = _settle_pass(gw, gh, layout, window, max_cands)
        grid = _grid_from(gw, gh, layout)
        added = fill_pass(grid)
        if not moved and not added:
            break
    return layout


def _jitter_order(groups: Sequence["_ShapeGroup"], rng: "random.Random") -> List["_ShapeGroup"]:
    """Shuffle groups within bands of similar size, keeping big-before-small."""
    out: List["_ShapeGroup"] = []
    band: List["_ShapeGroup"] = []
    lead = 0
    for g in groups:
        if not band or g.cells >= 0.7 * lead:
            band.append(g)
            lead = max(lead, g.cells)
        else:
            rng.shuffle(band)
            out.extend(band)
            band, lead = [g], g.cells
    rng.shuffle(band)
    out.extend(band)
    return out


def _pack_sheet_multi(
    groups: Sequence["_ShapeGroup"],
    pool: Dict[int, int],
    gw: int,
    gh: int,
    window: int,
    max_cands: int,
    compaction: int,
    restarts: int,
    seed: int,
) -> List[_LayoutEntry]:
    """Best-of-``restarts`` sheet packing; winner = most material placed.

    Attempt 0 is always the plain lowest-top greedy (no contact scoring) —
    it's near-free and guarantees the scored/jittered attempts can only
    improve on the old behaviour, never regress it.  Attempt 1 is the scored
    greedy in base order; further attempts jitter the order.
    """
    best_layout: List[_LayoutEntry] = []
    best_area = -1.0
    for attempt in range(max(1, restarts)):
        if attempt == 0:
            order: Sequence["_ShapeGroup"] = groups
            cands = 1
        elif attempt == 1:
            order, cands = groups, max_cands
        else:
            order = _jitter_order(groups, random.Random(seed * 100003 + attempt))
            cands = max_cands
        avail = dict(pool)
        layout = _pack_sheet(order, avail, gw, gh, window, cands, compaction)
        area = sum(g.area for g, *_ in layout)
        if area > best_area:
            best_area, best_layout = area, layout
    return best_layout


def _build_groups(parts: Sequence[Part], angles: Sequence[float], res: float,
                  disc: Sequence[Tuple[int, int]], gw: int, gh: int,
                  ) -> Tuple[List["_ShapeGroup"], List[Part]]:
    """Group parts identical at raster resolution; build masks per angle.

    Returns ``(groups sorted biggest-first, parts too big for an empty sheet)``.
    """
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
                m = _make_mask(outl, w, h, res, disc)
                if m.w <= gw and m.h <= gh:
                    masks.append((a, m))
            group = _ShapeGroup(parts=deque(), masks=masks,
                                cells=min((m.cells for _, m in masks), default=0),
                                area=rep.poly_area)
            by_mask[mkey] = group
        group.parts.extend(sorted(plist, key=lambda p: p.name))

    groups = sorted(by_mask.values(), key=lambda g: -g.cells)
    too_big: List[Part] = []
    for g in groups:
        if not g.masks:                       # doesn't fit an empty sheet at any angle
            too_big.extend(g.parts)
            g.parts.clear()
    return [g for g in groups if g.parts], too_big


def _nest_run(
    order: Sequence["_ShapeGroup"],
    counts0: Dict[int, int],
    gw: int,
    gh: int,
    window: int,
    max_cands: int,
    compaction: int,
    restarts: int,
    seed: int,
    max_sheets: int,
) -> List[List[_LayoutEntry]]:
    """Pack the whole pool into per-sheet layouts without consuming parts.

    Pure function of (order, counts) — re-runnable, which is what the
    annealing wrapper needs.  Full-sheet layouts are replicated while the pool
    still contains the same shape mix.
    """
    counts = dict(counts0)
    sheets: List[List[_LayoutEntry]] = []
    remaining = sum(counts.values())
    while remaining > 0:
        if max_sheets and len(sheets) >= max_sheets:
            break
        layout = _pack_sheet_multi(order, counts, gw, gh, window, max_cands,
                                   compaction, restarts, seed + len(sheets))
        if not layout:                        # cannot happen while masks fit, but be safe
            break
        for g, *_ in layout:
            counts[id(g)] -= 1
        remaining -= len(layout)
        sheets.append(layout)
        needs = Counter(id(g) for g, *_ in layout)
        while (remaining > 0 and all(counts[i] >= n for i, n in needs.items())
               and not (max_sheets and len(sheets) >= max_sheets)):
            sheets.append(layout)             # re-stamp the identical layout
            for i, n in needs.items():
                counts[i] -= n
            remaining -= len(layout)
    return sheets


def _mutate_order(order: Sequence["_ShapeGroup"], rng: "random.Random") -> List["_ShapeGroup"]:
    """Neighbour move for annealing: swap two groups or relocate one."""
    out = list(order)
    if len(out) < 2:
        return out
    i, j = rng.randrange(len(out)), rng.randrange(len(out))
    if rng.random() < 0.5:
        out[i], out[j] = out[j], out[i]
    else:
        out.insert(j, out.pop(i))
    return out


def _make_cluster(p1: Part, p2: Part, a1: float, a2: float,
                  dx_mm: float, dy_mm: float) -> Part:
    """Fuse two parts into one spooned cluster part.

    Each outline keeps its source part's name so the combined DXF still gets
    one layer per physical part.
    """
    o1, _, _ = _rotate_normalized(p1.outlines, a1)
    o2, _, _ = _rotate_normalized(p2.outlines, a2)
    outlines = list(o1) + [([(x + dx_mm, y + dy_mm) for x, y in pts], closed)
                           for pts, closed in o2]
    part = _make_part(f"{p1.name}+{p2.name}", p1.source, outlines)
    assert part is not None
    part.outline_names = [p1.name] * len(o1) + [p2.name] * len(o2)
    return part


def _spoon(groups: Sequence["_ShapeGroup"], gw: int, gh: int,
           res: float, spacing_mm: float) -> Optional[List[Part]]:
    """Pre-pass: pair identical parts that nest into much less than two bboxes.

    For each shape family with >= 2 copies, slide a second copy against the
    first (relative angles 0/90/180/270) on a coarse empty grid, scoring by
    contact; fuse pairs when the combined bbox is <= 85% of two singles.
    Coarse cells keep this cheap and stay conservative, so the intra-pair gap
    still respects ``spacing``.  Returns the new part list, or None if no
    family gained anything.
    """
    cres = max(res, 6.0)                      # search grid; conservative at any scale
    cdisc = _disc_offsets(spacing_mm, cres)
    cgw = max(1, int(gw * res / cres))
    cgh = max(1, int(gh * res / cres))
    new_parts: List[Part] = []
    gained = False
    for g in groups:
        n = len(g.parts)
        if n < 2:
            new_parts.extend(g.parts)
            continue
        rep = g.parts[0]
        masks: Dict[float, _Mask] = {}
        for a in (0.0, 90.0, 180.0, 270.0):
            outl, w, h = _rotate_normalized(rep.outlines, a)
            m = _make_mask(outl, w, h, cres, cdisc)
            if m.w <= cgw and m.h <= cgh:
                masks[a] = m
        m1 = masks.get(0.0)
        if m1 is None:
            new_parts.extend(g.parts)
            continue
        grid = _Grid(cgw, cgh)
        grid.stamp(m1, 0, 0)
        best = None                           # (key, x, y, angle, mask)
        for a2, m2 in masks.items():
            for y in range(0, min(cgh - m2.h, m1.h + 2) + 1):
                ok = _feasible_x(grid, m2, y)
                if not ok:
                    continue
                touch = (ok & ~(ok << 1)) | (ok & ~(ok >> 1))
                taken = 0
                while touch and taken < 6:
                    x = (touch & -touch).bit_length() - 1
                    touch &= touch - 1
                    taken += 1
                    if x > m1.w + 2:          # can't be adjacent to the first copy
                        continue
                    pw, ph = max(m1.w, x + m2.w), max(m1.h, y + m2.h)
                    # minimal combined bbox first — that's the material saving;
                    # contact only breaks ties between equally tight pairs
                    key = (pw * ph, -_contact_score(grid, m2, x, y), y, x)
                    if best is None or key < best[0]:
                        best = (key, x, y, a2, m2)
        paired = False
        if best is not None:
            _, x2, y2, a2, m2 = best
            pw, ph = max(m1.w, x2 + m2.w), max(m1.h, y2 + m2.h)
            if pw * ph <= 0.85 * 2 * m1.w * m1.h:
                plist = list(g.parts)
                for i in range(0, n - 1, 2):
                    new_parts.append(_make_cluster(plist[i], plist[i + 1],
                                                   0.0, a2, x2 * cres, y2 * cres))
                if n % 2:
                    new_parts.append(plist[-1])
                paired = gained = True
                log.info("Spooned %d copies of a shape into pairs "
                         "(pair bbox = %.0f%% of two singles)",
                         n - n % 2, 100.0 * pw * ph / (2 * m1.w * m1.h))
        if not paired:
            new_parts.extend(g.parts)
    return new_parts if gained else None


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


def _part_count(part: Part) -> int:
    """Physical parts represented: a spooned cluster counts its children."""
    return len(set(part.outline_names)) if part.outline_names else 1


@dataclass
class NestResult:
    width: float
    height: float
    sheets: List[Sheet] = field(default_factory=list)
    unplaceable: List[Part] = field(default_factory=list)   # too big for an empty sheet
    leftover: List[Part] = field(default_factory=list)      # hit --max-sheets cap

    @property
    def placed(self) -> int:
        return sum(_part_count(p.part) for s in self.sheets for p in s.placements)


@dataclass
class _ShapeGroup:
    """Parts identical at raster resolution share masks, caches and layouts."""
    parts: Deque[Part]
    masks: List[Tuple[float, _Mask]]          # angles that fit the empty grid
    cells: int                                # smallest mask cell count (area prefilter)
    area: float = 0.0                         # material (polygon) area, mm^2


def nest_parts(
    parts: Sequence[Part],
    width_mm: float = DEFAULT_WIDTH_MM,
    height_mm: float = DEFAULT_HEIGHT_MM,
    spacing_mm: float = DEFAULT_SPACING_MM,
    margin_mm: float = DEFAULT_MARGIN_MM,
    angles: Sequence[float] = DEFAULT_ANGLES,
    resolution_mm: Optional[float] = None,
    max_sheets: int = 0,
    effort: str = DEFAULT_EFFORT,
    seed: int = 0,
    time_budget_s: float = 0.0,
) -> NestResult:
    """Pack ``parts`` onto as many sheets as needed, biggest-first.

    Greedy placement on an occupancy grid: per part the candidate ``angles``
    are tried and the best spot wins.  ``effort`` picks preset knobs (grid
    resolution, and in higher tiers scoring/search depth); explicit parameters
    override the preset.  A sheet is finished when no remaining part fits
    (occupancy only grows, so a shape that failed once cannot fit later on the
    same sheet); full-sheet layouts are re-stamped while the remaining pool
    still contains the same shape mix.
    """
    if effort not in EFFORT_PRESETS:
        raise ValueError(f"unknown effort {effort!r} (choose from {sorted(EFFORT_PRESETS)})")
    preset = EFFORT_PRESETS[effort]
    res = resolution_mm if resolution_mm is not None else preset["resolution_mm"]
    gw = int((width_mm - 2 * margin_mm) / res)
    gh = int((height_mm - 2 * margin_mm) / res)
    if gw < 1 or gh < 1:
        raise ValueError("margin leaves no usable sheet area")
    disc = _disc_offsets(spacing_mm, res)
    window_cells = int(preset["window_mm"] / res)
    max_cands = preset["max_cands"]
    compaction = preset["compaction"]
    restarts = preset["restarts"]
    angles = list(dict.fromkeys(a % 360.0 for a in angles)) or [0.0]

    result = NestResult(width=width_mm, height=height_mm)
    groups, too_big = _build_groups(parts, angles, res, disc, gw, gh)
    result.unplaceable.extend(too_big)
    if result.unplaceable:
        log.warning("%d part(s) are larger than the usable sheet and cannot be placed "
                    "(first: %s)", len(result.unplaceable), result.unplaceable[0].name)
    total = sum(len(g.parts) for g in groups)
    log.info("Nesting %d parts (%d distinct shapes) onto %.0f x %.0f mm sheets, "
             "%d candidate angle(s), %.1f mm grid",
             total, sum(1 for g in groups if g.parts), width_mm, height_mm,
             len(angles), res)

    # -- spooning pre-pass: fuse pairs of identical parts that nest tightly - #
    if preset["spooning"] and groups:
        spooned = _spoon(groups, gw, gh, res, spacing_mm)
        if spooned is not None:
            groups, too_big = _build_groups(spooned, angles, res, disc, gw, gh)
            result.unplaceable.extend(too_big)

    # -- pack: one deterministic run, then optional annealing over the order  #
    counts0 = {id(g): len(g.parts) for g in groups}
    run = lambda order, sd, r=restarts: _nest_run(order, counts0, gw, gh, window_cells,
                                                  max_cands, compaction, r, sd, max_sheets)
    best = run(groups, seed)

    if time_budget_s > 0 and len(best) > 1:
        sheet_area = width_mm * height_mm

        def score(lays: List[List[_LayoutEntry]]) -> float:
            if not lays:
                return float("inf")
            return len(lays) + sum(g.area for g, *_ in lays[-1]) / sheet_area

        rng = random.Random(seed + 777)
        cur_order, cur_s = list(groups), score(best)
        best_s = cur_s
        t0 = time.monotonic()
        evals = 0
        while time.monotonic() - t0 < time_budget_s:
            cand = _mutate_order(cur_order, rng)
            lays = run(cand, rng.randrange(1 << 20), r=2)   # cheap decode: plain + scored
            s = score(lays)
            evals += 1
            frac = (time.monotonic() - t0) / time_budget_s
            temp = 0.5 * (0.03 / 0.5) ** min(1.0, frac)
            if s < cur_s or rng.random() < math.exp(-(s - cur_s) / temp):
                cur_order, cur_s = cand, s
            if s < best_s:
                best_s, best = s, lays
                log.info("Anneal: improved to %d sheets (score %.3f, eval %d)",
                         len(lays), s, evals)
        log.info("Anneal: %d evaluations in %.0f s, best %d sheets",
                 evals, time.monotonic() - t0, len(best))

    # -- materialise: pop concrete parts into Sheet placements --------------- #
    def to_mm(cx: int, cy: int) -> Tuple[float, float]:
        return margin_mm + cx * res, margin_mm + cy * res

    for layout in best:
        sheet = Sheet(width=width_mm, height=height_mm)
        for g, angle, x, y, _m in layout:
            mx, my = to_mm(x, y)
            sheet.placements.append(Placement(part=g.parts.popleft(),
                                              x=mx, y=my, angle=angle))
        result.sheets.append(sheet)
        log.info("Sheet %d: %d parts, %.1f%% material fill",
                 len(result.sheets),
                 sum(_part_count(p.part) for p in sheet.placements),
                 100 * sheet.fill_fraction)
    for g in groups:                          # anything left hit --max-sheets (or got stuck)
        result.leftover.extend(g.parts)
        g.parts.clear()
    if result.leftover:
        log.warning("%d part(s) left over (--max-sheets=%d)",
                    len(result.leftover), max_sheets)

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
        names = placement.part.outline_names
        for k, (pts, closed) in enumerate(placement.outlines_on_sheet()):
            layer = _dxf_layer_name(names[k] if names else placement.part.name)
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
    resolution_mm: Optional[float] = None,
    max_sheets: int = 0,
    effort: str = DEFAULT_EFFORT,
    seed: int = 0,
    time_budget_s: float = 0.0,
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
        effort=effort, seed=seed, time_budget_s=time_budget_s,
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
    ap.add_argument("--effort", default=DEFAULT_EFFORT, choices=sorted(EFFORT_PRESETS),
                    help=f"packing effort preset (default {DEFAULT_EFFORT}); "
                         "sets grid resolution and search depth")
    ap.add_argument("--resolution", default=None,
                    help="occupancy-grid cell size (overrides the effort preset; "
                         "finer = tighter but slower)")
    ap.add_argument("--angles", default=None,
                    help="comma-separated candidate rotations in degrees (default 0,90,180,270)")
    ap.add_argument("--angle-step", type=float, default=None,
                    help="try every multiple of this angle instead (e.g. 45)")
    ap.add_argument("--max-sheets", type=int, default=0,
                    help="stop after this many sheets (default: as many as needed)")
    ap.add_argument("--time-budget", type=float, default=0.0, metavar="SECONDS",
                    help="keep annealing the packing order for this long (default off)")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for restarts/annealing")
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
        resolution = parse_length(args.resolution) if args.resolution else None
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
            effort=args.effort, seed=args.seed, time_budget_s=args.time_budget,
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
