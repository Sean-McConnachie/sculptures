"""Golden-spiral unraveling — the pure maths.

Model
-----
The golden spiral is the logarithmic spiral whose radius multiplies by the golden
ratio ``phi`` every quarter turn::

    r(theta) = r0 * exp(K * theta),   K = 2 * ln(phi) / pi

Sampled over ``theta`` in ``[0, 4*pi]`` (two full revolutions) and written in
Cartesian coordinates::

    S(theta) = r0 * exp(K * theta) * (cos theta, sin theta)

Because ``r' = K r`` the speed is ``|S'| = r0 * sqrt(1 + K^2) * exp(K theta)``, so
the arc length has a closed form::

    L(theta) = r0 * sqrt(1 + K^2) * (exp(K theta) - 1) / K

and the **total length** of the two-turn spiral is ``P = L(4*pi)``.

Unraveling
----------
Treat the spiral as an inextensible wire of length ``P``, coordinatised by arc
length ``s`` in ``[0, P]`` (``s = 0`` at ``theta = 0``, ``s = P`` at
``theta = 4*pi``).  A parameter ``p`` in ``[0, 1]`` splits the wire at arc length
``s* = p * P``:

* the inner part ``s in [0, p*P]`` is **straightened** into a line segment that is
  *tangent* to the remaining spiral at the detachment point (a smooth, C1 unroll);
* the outer part ``s in [p*P, P]`` stays the **original spiral** from
  ``theta_star(p)`` out to ``4*pi``.

The detachment angle solves ``L(theta_star) = p * P`` and is independent of
``r0``::

    theta_star(p) = ln(1 + p * (exp(K * 4*pi) - 1)) / K

so ``p = 0`` gives the whole spiral, ``p = 1`` gives the tangent line at
``theta = 4*pi``, and the straight length ``p*P`` plus the spiral length
``(1 - p)*P`` is always ``P``.  The ``theta = 4*pi`` end stays anchored for every
``p``; the free inner tip swings out and traces the spiral's involute.

Pure standard library — no third-party dependencies.
"""
from __future__ import annotations

import math
from typing import List, Tuple

Point = Tuple[float, float]

# Golden ratio and the spiral growth rate (r multiplies by PHI each quarter turn).
PHI = (1.0 + math.sqrt(5.0)) / 2.0
K = 2.0 * math.log(PHI) / math.pi
THETA_MAX = 4.0 * math.pi

# Cached because it appears in every length/speed expression.
_SQRT1K2 = math.sqrt(1.0 + K * K)
# exp(K * 4*pi) - 1 == phi**8 - 1; the spiral grows ~47x over the two turns.
_EXPKTMAX_M1 = math.exp(K * THETA_MAX) - 1.0


# --------------------------------------------------------------------------- #
# The base spiral
# --------------------------------------------------------------------------- #

def radius(theta: float, r0: float = 1.0) -> float:
    """Radius ``r(theta) = r0 * exp(K * theta)``."""
    return r0 * math.exp(K * theta)


def spiral_point(theta: float, r0: float = 1.0) -> Point:
    """Point ``S(theta)`` on the spiral."""
    r = radius(theta, r0)
    return (r * math.cos(theta), r * math.sin(theta))


def unit_tangent(theta: float) -> Point:
    """Unit tangent in the direction of increasing ``theta`` (independent of r0)."""
    c, s = math.cos(theta), math.sin(theta)
    return ((K * c - s) / _SQRT1K2, (K * s + c) / _SQRT1K2)


def spiral_polyline(
    n: int,
    theta0: float = 0.0,
    theta1: float = THETA_MAX,
    r0: float = 1.0,
) -> List[Point]:
    """Sample the spiral at ``n`` points over ``[theta0, theta1]`` (inclusive)."""
    if n < 2:
        return [spiral_point(theta0, r0)]
    step = (theta1 - theta0) / (n - 1)
    return [spiral_point(theta0 + step * i, r0) for i in range(n)]


# --------------------------------------------------------------------------- #
# Arc length
# --------------------------------------------------------------------------- #

def arc_length_at(theta: float, r0: float = 1.0) -> float:
    """Arc length ``L(theta)`` of the spiral from 0 to ``theta``."""
    return r0 * _SQRT1K2 * (math.exp(K * theta) - 1.0) / K


def total_length(r0: float = 1.0) -> float:
    """``P``: the spiral's arc length from ``theta = 0`` to ``theta = 4*pi``."""
    return arc_length_at(THETA_MAX, r0)


def polyline_length(pts: List[Point]) -> float:
    """Summed segment length of a polyline (the numeric arc-length check)."""
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


# --------------------------------------------------------------------------- #
# The unraveling family
# --------------------------------------------------------------------------- #

def _clamp01(p: float) -> float:
    return 0.0 if p < 0.0 else 1.0 if p > 1.0 else p


def theta_star(p: float) -> float:
    """Detachment angle where ``L(theta_star) = p * P`` (independent of r0)."""
    return math.log1p(_clamp01(p) * _EXPKTMAX_M1) / K


def free_tip(p: float, r0: float = 1.0) -> Point:
    """The free (inner) end of the unraveled wire for parameter ``p``.

    ``= D - (p*P) * T``, where ``D`` is the detachment point and ``T`` its unit
    tangent.  As ``p`` sweeps ``[0, 1]`` this traces the spiral's involute.
    """
    p = _clamp01(p)
    th = theta_star(p)
    d = spiral_point(th, r0)
    t = unit_tangent(th)
    s_split = p * total_length(r0)
    return (d[0] - s_split * t[0], d[1] - s_split * t[1])


def unravel_parts(
    p: float,
    n_spiral: int = 400,
    n_straight: int = 24,
    r0: float = 1.0,
) -> Tuple[List[Point], List[Point]]:
    """Return ``(straight_pts, spiral_pts)`` for parameter ``p``.

    * ``straight_pts`` runs from the free tip to the detachment point ``D``
      (tangent segment of arc length ``p*P``); empty when ``p == 0``.
    * ``spiral_pts`` runs from ``D`` out to ``S(4*pi)``.

    They share the point ``D``; :func:`unravel_curve` joins them without the
    duplicate.  Kept separate so callers can draw the straight and spiral parts
    in different styles.
    """
    p = _clamp01(p)
    th = theta_star(p)
    d = spiral_point(th, r0)
    t = unit_tangent(th)
    s_split = p * total_length(r0)

    straight: List[Point] = []
    if s_split > 0.0:
        tip = (d[0] - s_split * t[0], d[1] - s_split * t[1])
        m = max(n_straight, 2)
        # tip .. D inclusive
        for i in range(m):
            u = s_split * i / (m - 1)
            straight.append((tip[0] + u * t[0], tip[1] + u * t[1]))

    spiral = spiral_polyline(n_spiral, th, THETA_MAX, r0)
    return straight, spiral


def unravel_curve(
    p: float,
    n_spiral: int = 400,
    n_straight: int = 24,
    r0: float = 1.0,
) -> List[Point]:
    """The full unraveled curve for ``p`` as one polyline (free tip -> S(4*pi))."""
    straight, spiral = unravel_parts(p, n_spiral, n_straight, r0)
    if not straight:
        return spiral
    return straight + spiral[1:]      # drop the shared detachment point
