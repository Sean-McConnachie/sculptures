"""Golden-spiral unraveling — from a line to a surface (phase 2).

The unravel curve of :mod:`spiral` is the **inner edge**.  The **outer edge** is a
perpendicular offset of it by a width ``w`` (so the two edges have parallel
tangents everywhere — a parallel curve — which is why the end tab is a clean
rectangle with no extra "make the tangents parallel" solve).

The width is a single scalar per unravel parameter ``p``, interpolated between two
tunable bounds::

    w(p) = w_min + (w_max - w_min) * p        # p=0 -> w_min, p=1 -> w_max

(swap the two bounds to reverse; ``w_min`` is applied at ``p = 0`` where the coils
are dense, ``w_max`` at ``p = 1`` where the curve is straight and has room).

The closed outline is:

    inner edge  →  straight tab (length l_tab)  →  perpendicular tab end  →
    outer edge (back)  →  quadratic-Bézier tip fillet closing the θ=0 cap.

The tip fillet rounds the two corners of the blunt θ=0 cap (the "boxed edge"),
controlled by ``tip_fillet`` (arc length of the round); it is defined on the p=0
geometry scale and only lightly rounds by default.

Pure standard library (imports :mod:`spiral`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from golden_spiral import spiral

Point = Tuple[float, float]


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def width_at_p(p: float, w_min: float, w_max: float) -> float:
    """Band width at unravel parameter ``p`` (linear ``w_min`` → ``w_max``)."""
    return w_min + (w_max - w_min) * _clamp01(p)


def _offset_point(pt: Point, ang: float, w: float) -> Point:
    """Offset ``pt`` by ``w`` along the outward normal (convex side of the curve).

    The unravel curve turns left (κ > 0), so its centre of curvature is at
    ``(-sin, cos)``; the outward/convex side is ``(sin, -cos)`` — offsetting there
    never cusps, for any ``w``.
    """
    return (pt[0] + w * math.sin(ang), pt[1] - w * math.cos(ang))


def _quad_bezier(p0: Point, c: Point, p1: Point, n: int = 14) -> List[Point]:
    """Sample a quadratic Bézier ``p0 -> (control c) -> p1`` at ``n`` points."""
    out = []
    for i in range(n):
        t = i / (n - 1)
        mt = 1.0 - t
        out.append((
            mt * mt * p0[0] + 2 * mt * t * c[0] + t * t * p1[0],
            mt * mt * p0[1] + 2 * mt * t * c[1] + t * t * p1[1],
        ))
    return out


def build_surface(
    p: float,
    beta: float = 1.5,
    n: int = 800,
    r0: float = 1.0,
    w: float = None,
    w_inner: float = None,
    w_outer: float = None,
    w_min: float = 0.8,
    w_max: float = 2.5,
    l_tab: float = 6.0,
    tip_fillet: float = 0.4,
    n_bezier: int = 16,
    theta_max: float = spiral.THETA_MAX,
    unravel_type: str = "whole_length",
) -> Dict[str, object]:
    """Build the surface for unravel parameter ``p``.

    The band width **tapers along the spiral arc**: ``w_inner`` at the inner
    (coiled) tip, ``w_outer`` at the outer (straight / tab) end — the same taper
    for every panel, independent of ``p``.  If ``w_inner`` / ``w_outer`` are not
    given, the width is constant (the plot scripts' path): the explicit scalar
    ``w`` if provided, else the 1-D fallback ``width_at_p(w_min, w_max)``.

    ``unravel_type`` selects how the band unravels with ``p`` (forwarded to
    :func:`spiral.smooth_unravel_frames`): ``whole_length`` (the whole wire
    relaxes together) or ``upto_p`` (only the inner arc up to ``u = p`` peels; the
    outer coils stay locked to the pristine spiral).

    Returns a dict with ``w`` (the outer-end width) plus ``w_inner`` / ``w_outer``,
    the ``inner`` and ``outer`` edge polylines, the four ``tab`` corners, and the
    single closed ``outline`` polygon (the panel profile that feeds the mesh).
    """
    pts, angs = spiral.smooth_unravel_frames(
        p, beta=beta, n=n, r0=r0, theta_max=theta_max, unravel_type=unravel_type)
    N = len(pts)
    if w_inner is None or w_outer is None:
        w_const = w if w is not None else width_at_p(p, w_min, w_max)
        w_inner = w_outer = w_const
    denom = max(N - 1, 1)                                 # u_i = i / (N-1), 0=tip .. 1=outer
    widths = [w_inner + (w_outer - w_inner) * (i / denom) for i in range(N)]
    outer = [_offset_point(pts[i], angs[i], widths[i]) for i in range(N)]

    ds = spiral.total_length(r0, theta_max) / (N - 1)
    i_f = max(1, min(int(round(tip_fillet / ds)), N // 4))
    cap_fillet = min(tip_fillet, 0.4 * w_inner)          # tip cap uses the inner-tip width

    # --- tab at the outer (anchor) end: extend both edges along the shared
    #     tangent direction; the ends stay w apart -> a rectangle. ---
    t_end = (math.cos(angs[-1]), math.sin(angs[-1]))
    inner_end, outer_end = pts[-1], outer[-1]
    inner_tab = (inner_end[0] + l_tab * t_end[0], inner_end[1] + l_tab * t_end[1])
    outer_tab = (outer_end[0] + l_tab * t_end[0], outer_end[1] + l_tab * t_end[1])

    # --- tip fillet: round the two corners of the blunt θ=0 cap ---
    cap_dir = (math.sin(angs[0]), -math.cos(angs[0]))            # inner[0] -> outer[0]
    m_in = (pts[0][0] + cap_fillet * cap_dir[0], pts[0][1] + cap_fillet * cap_dir[1])
    m_out = (outer[0][0] - cap_fillet * cap_dir[0], outer[0][1] - cap_fillet * cap_dir[1])
    fillet_inner = _quad_bezier(m_in, pts[0], pts[i_f], n_bezier)     # cap -> corner -> inner edge
    fillet_outer = _quad_bezier(outer[i_f], outer[0], m_out, n_bezier)  # outer edge -> corner -> cap

    # --- assemble the closed outline (drop shared/duplicate join points) ---
    outline: List[Point] = []
    outline += pts[i_f:N]                       # inner edge: tip end -> anchor
    outline += [inner_tab, outer_tab]           # tab out and across
    outline += list(reversed(outer[i_f:N]))     # outer edge: anchor -> tip end
    outline += fillet_outer[1:]                 # round outer corner -> m_out
    outline += [m_in]                           # straight middle of the cap
    outline += fillet_inner[1:-1]               # round inner corner -> (implicitly) back to start

    return {
        "p": p,
        "w": w_outer,
        "w_inner": w_inner,
        "w_outer": w_outer,
        "inner": pts,
        "outer": outer,
        "outline": outline,
        "tab": [inner_end, inner_tab, outer_tab, outer_end],
    }
