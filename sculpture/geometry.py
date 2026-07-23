"""2-D polygon utilities: profile sampling, construction and triangulation.

Conventions
-----------
* A *point* is a ``(y, z)`` tuple in metres (the plane the CNC cuts).
* A *polygon* is a list of points, **simple** (non self-intersecting),
  **closed** (the last vertex implicitly joins back to the first) and stored
  **counter-clockwise** (CCW).  Keeping a single winding convention lets the
  mesh stage derive consistent outward-facing normals.
"""
from __future__ import annotations

from typing import Callable, List, Sequence, Tuple

Point = Tuple[float, float]
Curve = Callable[[float], float]


def linspace(a: float, b: float, n: int) -> List[float]:
    """``n`` evenly spaced samples across ``[a, b]`` (inclusive)."""
    if n < 1:
        return []
    if n == 1:
        return [a]
    step = (b - a) / (n - 1)
    return [a + step * i for i in range(n)]


def signed_area(poly: Sequence[Point]) -> float:
    """Signed polygon area (shoelace).  Positive => counter-clockwise."""
    s = 0.0
    n = len(poly)
    for i in range(n):
        y0, z0 = poly[i]
        y1, z1 = poly[(i + 1) % n]
        s += y0 * z1 - y1 * z0
    return 0.5 * s


def is_ccw(poly: Sequence[Point]) -> bool:
    return signed_area(poly) > 0.0


def ensure_ccw(poly: Sequence[Point]) -> List[Point]:
    pts = list(poly)
    return pts if is_ccw(pts) else pts[::-1]


def sample_curve(curve: Curve, y_min: float, y_max: float, n: int) -> List[Point]:
    """Sample ``curve`` at ``n`` points across ``[y_min, y_max]`` (left->right)."""
    return [(y, curve(y)) for y in linspace(y_min, y_max, n)]


def closed_profile(
    curve: Curve,
    y_min: float,
    y_max: float,
    n: int,
    base_z: float,
) -> List[Point]:
    """Close a curve into a solid cross-section using a flat edge at ``base_z``.

    The curve is sampled left->right, then the region is sealed with a straight
    edge at ``z = base_z`` running back right->left.  ``base_z`` must lie
    entirely on one side of the curve over ``[y_min, y_max]`` (fully above or
    fully below), otherwise the outline self-intersects.  Use
    :func:`profile_is_simple` to check.

    Returns a CCW polygon.
    """
    top = sample_curve(curve, y_min, y_max, n)
    pts = top + [(y_max, base_z), (y_min, base_z)]
    return ensure_ccw(pts)


def _seg_cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _segments_cross(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    """True if open segments ``p1p2`` and ``p3p4`` properly cross (strict)."""
    d1 = _seg_cross(p3, p4, p1)
    d2 = _seg_cross(p3, p4, p2)
    d3 = _seg_cross(p1, p2, p3)
    d4 = _seg_cross(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def profile_is_simple(poly: Sequence[Point]) -> bool:
    """True if the closed polygon has no self-intersections.

    Checks every pair of non-adjacent edges for a proper crossing — ``O(n^2)``,
    fine for the few-hundred-vertex outlines used here.  Adjacent edges share a
    vertex by construction and are skipped; only a genuine crossing (e.g. a band
    wide enough to overlap its own neighbouring coil) is reported.
    """
    n = len(poly)
    if n < 4:
        return True
    for i in range(n):
        a1, a2 = poly[i], poly[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue  # same or adjacent edge (shared vertex)
            b1, b2 = poly[j], poly[(j + 1) % n]
            if _segments_cross(a1, a2, b1, b2):
                return False
    return True


def profile_clearance(curve: Curve, y_min: float, y_max: float, n: int, base_z: float) -> float:
    """Smallest gap between the curve and ``base_z`` over the sampled span.

    Positive means ``base_z`` stays clear of the curve everywhere (a valid,
    non-degenerate outline); <= 0 means they touch or cross.
    """
    zs = [curve(y) for y in linspace(y_min, y_max, n)]
    below = min(z - base_z for z in zs)   # base_z fully below the curve
    above = min(base_z - z for z in zs)   # base_z fully above the curve
    return max(below, above)


# --------------------------------------------------------------------------- #
# Ear-clipping triangulation (for polygon caps in the mesh stage)
# --------------------------------------------------------------------------- #

def _cross(o: Point, a: Point, b: Point) -> float:
    """Z-component of (a-o) x (b-o); 2x the signed area of triangle o,a,b."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _inside_ccw(p: Point, a: Point, b: Point, c: Point, eps: float = 1e-12) -> bool:
    """True if ``p`` is strictly inside CCW triangle ``a, b, c``.

    Points on an edge are treated as *outside* so that valid ears are not
    blocked by collinear neighbours.
    """
    return (
        _cross(a, b, p) > eps
        and _cross(b, c, p) > eps
        and _cross(c, a, p) > eps
    )


def ear_clip(poly: Sequence[Point]) -> List[Tuple[int, int, int]]:
    """Triangulate a simple polygon, returning index triples into ``poly``.

    Input must be **counter-clockwise** (as produced by :func:`closed_profile`);
    the returned triangles are CCW too, so a downstream extruder can rely on
    winding for normals.  The algorithm is O(n^2) — fine for the few-hundred
    vertex outlines used here — and fails safe: if it cannot make progress it
    returns the triangles found so far rather than looping forever.
    """
    pts = list(poly)
    n = len(pts)
    if n < 3:
        return []
    if not is_ccw(pts):
        raise ValueError("ear_clip expects a counter-clockwise polygon")

    idx = list(range(n))
    tris: List[Tuple[int, int, int]] = []
    guard = 0
    max_guard = n * n + 16

    while len(idx) > 3 and guard < max_guard:
        guard += 1
        m = len(idx)
        found = False
        for k in range(m):
            i0 = idx[(k - 1) % m]
            i1 = idx[k]
            i2 = idx[(k + 1) % m]
            a, b, c = pts[i0], pts[i1], pts[i2]
            if _cross(a, b, c) <= 0.0:      # reflex or collinear -> not an ear
                continue
            blocked = False
            for t in idx:
                if t in (i0, i1, i2):
                    continue
                if _inside_ccw(pts[t], a, b, c):
                    blocked = True
                    break
            if not blocked:
                tris.append((i0, i1, i2))
                idx.pop(k)
                found = True
                break
        if not found:
            break

    if len(idx) == 3:
        tris.append((idx[0], idx[1], idx[2]))
    return tris
