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
import re
from typing import List, Tuple

Point = Tuple[float, float]

# Golden ratio and the spiral growth rate (r multiplies by PHI each quarter turn).
PHI = (1.0 + math.sqrt(5.0)) / 2.0
K = 2.0 * math.log(PHI) / math.pi
THETA_MAX = 4.0 * math.pi          # default: two full turns


def parse_theta(expr) -> float:
    """Parse a rotation-distance expression to radians.

    Accepts a number, or a ``pi`` expression with explicit or implicit
    multiplication: ``"pi"``, ``"4*pi"``, ``"3.2pi"``, ``"4pi"``, ``"pi/2"``,
    ``"2*pi/3"``, ``6.283``.  Used for the sculpture's ``theta_max`` (how far the
    spiral winds).
    """
    if isinstance(expr, (int, float)):
        return float(expr)
    s = str(expr).strip().lower()
    if not s:
        raise ValueError("empty theta expression")
    s = re.sub(r"(?<=[\d.])\s*(?=pi)", "*", s)      # implicit mult: 4pi -> 4*pi
    try:
        val = eval(s, {"__builtins__": {}}, {"pi": math.pi})   # noqa: S307 (trusted config)
    except Exception as exc:  # pragma: no cover - surfaced to the user
        raise ValueError(f"cannot parse theta expression {expr!r}: {exc}") from exc
    return float(val)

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


def total_length(r0: float = 1.0, theta_max: float = THETA_MAX) -> float:
    """``P``: the spiral's arc length from ``theta = 0`` to ``theta_max``."""
    return arc_length_at(theta_max, r0)


def scale_for_length(P: float, theta_max: float = THETA_MAX) -> float:
    """The ``r0`` that makes the spiral's total arc length equal ``P``.

    ``total_length`` is linear in ``r0`` (every length scales with the inner
    radius), so ``r0 = P / total_length(1)``.  Pass the result as ``r0`` and the
    whole construction — points, offsets, arc length — is uniformly scaled so the
    unraveled wire is exactly ``P`` long.  This is the master size knob for the
    sculpture (e.g. ``P = 1.2`` m).  ``theta_max`` sets how far the spiral winds.
    """
    return P / total_length(1.0, theta_max)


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


# --------------------------------------------------------------------------- #
# Smooth unraveling (curvature homotopy)  [v2]
# --------------------------------------------------------------------------- #
#
# A planar curve of length P is fixed (up to a rigid placement) by its curvature
# as a function of arc length, kappa(s), s in [0, P].  Reconstruct it by
# integrating twice::
#
#     phi(s) = phi0 + integral_0^s kappa            (tangent angle)
#     point(s) = point0 + integral_0^s (cos phi, sin phi)
#
# Integrating a *unit-speed* tangent over the fixed domain [0, P] makes the
# length exactly P for ANY kappa -- so we morph the shape by morphing kappa and
# never worry about length again.
#
# The golden spiral has a reciprocal-linear curvature, and the unraveled family
# scales it down by a position-dependent retention factor that reaches 0 only at
# p = 1 (so the curve keeps some curvature everywhere until it is fully straight).

def curvature(s: float, r0: float = 1.0) -> float:
    """Golden-spiral curvature at arc length ``s``:  ``1 / (c*r0 + K*s)``."""
    return 1.0 / (_SQRT1K2 * r0 + K * s)


UNRAVEL_TYPES = ("whole_length", "upto_p")


def retention(u: float, p: float, beta: float) -> float:
    """Curvature-retention factor ``(1-p)**(1 + beta*(1-u))`` at ``u = s/P``.

    The ``whole_length`` unravel: the exponent ``1 + beta*(1-u)`` is positive for
    *every* ``u``, so the whole wire — outer coils included — loses curvature the
    instant ``p > 0`` (the outer coils open up and sweep across the stack).

    ``beta = 0`` relaxes every point equally (uniform unravel); ``beta > 0``
    relaxes the inner end (``u -> 0``) faster than the outer (``u -> 1``).  The
    exponent is always positive, so the factor is in ``(0, 1]`` for ``p < 1`` and
    exactly ``0`` at ``p = 1``.
    """
    p = _clamp01(p)
    return (1.0 - p) ** (1.0 + beta * (1.0 - u))


def retention_upto_p(u: float, p: float, beta: float) -> float:
    """Gated retention for the ``upto_p`` unravel: peel only up to arc fraction ``p``.

    A **peel front** sits at ``u = p``.  Outside it (``u >= p``) the factor is
    exactly ``1`` — the outer coils keep the spiral's own curvature and stay
    *locked* to the pristine golden spiral, so they never move (or cover
    themselves) as ``p`` grows up the stack.  Inside it (``u < p``) the inner tail
    straightens::

        R(u) = (1 - p) ** ( v * (1 + beta * v) ),   v = (p - u) / p in [0, 1]

    ``v = 0`` at the front (``u = p``) gives ``R = 1`` — continuous with the locked
    outer side (so kappa is continuous → the curve stays C2, no kink).  ``v = 1``
    at the tip (``u = 0``) gives ``R = (1-p)**(1+beta)`` — the same tip law as
    :func:`retention`.  ``p = 0`` leaves the whole spiral pristine; ``p = 1``
    drives ``R -> 0`` everywhere inside → a straight line.  ``beta`` shapes how
    fast the peeled tail straightens behind the front.
    """
    p = _clamp01(p)
    if p <= 0.0 or u >= p:
        return 1.0
    v = (p - u) / p
    return (1.0 - p) ** (v * (1.0 + beta * v))


def _retention_fn(unravel_type: str):
    """Select the retention factor for ``unravel_type`` (see :data:`UNRAVEL_TYPES`)."""
    if unravel_type == "whole_length":
        return retention
    if unravel_type == "upto_p":
        return retention_upto_p
    raise ValueError(
        f"unknown unravel_type: {unravel_type!r} (expected one of {UNRAVEL_TYPES})"
    )


def curvature_profile(
    p: float,
    beta: float = 1.5,
    n: int = 400,
    r0: float = 1.0,
    theta_max: float = THETA_MAX,
    unravel_type: str = "whole_length",
) -> Tuple[List[float], List[float]]:
    """Return ``(s_values, kappa_values)`` for ``kappa_p`` over ``[0, P]``."""
    P = total_length(r0, theta_max)
    N = max(int(n), 2)
    ds = P / N
    ss = [i * ds for i in range(N + 1)]
    ret = _retention_fn(unravel_type)
    ks = [curvature(s, r0) * ret(s / P, p, beta) for s in ss]
    return ss, ks


def total_turning(p: float, beta: float = 1.5, n: int = 400, r0: float = 1.0,
                  theta_max: float = THETA_MAX,
                  unravel_type: str = "whole_length") -> float:
    """Total turning ``integral kappa_p ds`` (theta_max at p=0, 0 at p=1)."""
    ss, ks = curvature_profile(p, beta, n, r0, theta_max, unravel_type)
    ds = ss[1] - ss[0]
    return sum(0.5 * (ks[i - 1] + ks[i]) * ds for i in range(1, len(ks)))


def smooth_unravel_frames(
    p: float,
    beta: float = 1.5,
    n: int = 800,
    r0: float = 1.0,
    theta_max: float = THETA_MAX,
    unravel_type: str = "whole_length",
) -> Tuple[List[Point], List[float]]:
    """Smooth unravel curve *and* its tangent angle at every sample.

    Returns ``(points, angles)`` where ``angles[i]`` is the tangent direction
    (radians) of the placed curve at ``points[i]`` — needed to build normals for
    the offset (outer) edge.  ``kappa_p(s) = curvature(s) * R(s/P, p, beta)`` is
    integrated to a tangent angle then to positions, and placed so the ``s = P``
    (outer) end sits at ``S(4*pi)`` with the golden spiral's ``4*pi`` tangent.
    Runs free tip (s=0) -> anchor S(4*pi) (s=P); length is P.

    ``unravel_type`` picks the retention ``R`` (see :data:`UNRAVEL_TYPES`):

    * ``whole_length`` (:func:`retention`) — the whole wire relaxes together;
    * ``upto_p`` (:func:`retention_upto_p`) — only the inner arc up to ``u = p``
      peels; the outer coils stay locked to the pristine spiral.

    Either way: ``p = 0`` reproduces the golden spiral, ``p = 1`` the straight
    tangent line at ``theta = 4*pi``, and in between it stays C2 (no kink).
    """
    p = _clamp01(p)
    P = total_length(r0, theta_max)
    N = max(int(n), 2)
    ds = P / N

    ret = _retention_fn(unravel_type)
    kappa = [curvature(i * ds, r0) * ret((i * ds) / P, p, beta)
             for i in range(N + 1)]

    # Integrate curvature -> tangent angle (cumulative trapezoid).
    phi = [0.0] * (N + 1)
    for i in range(1, N + 1):
        phi[i] = phi[i - 1] + 0.5 * (kappa[i - 1] + kappa[i]) * ds

    # Integrate the unit tangent -> raw positions (arbitrary frame).
    xs = [0.0] * (N + 1)
    ys = [0.0] * (N + 1)
    for i in range(1, N + 1):
        xs[i] = xs[i - 1] + 0.5 * ds * (math.cos(phi[i - 1]) + math.cos(phi[i]))
        ys[i] = ys[i - 1] + 0.5 * ds * (math.sin(phi[i - 1]) + math.sin(phi[i]))

    # Rigid placement: rotate so the outer tangent matches T(4*pi), then
    # translate so the outer end lands on S(4*pi).  A rotation by alpha adds
    # alpha to every tangent angle.
    t_out = unit_tangent(theta_max)
    alpha = math.atan2(t_out[1], t_out[0]) - phi[N]
    ca, sa = math.cos(alpha), math.sin(alpha)
    anchor = spiral_point(theta_max, r0)
    rox = ca * xs[N] - sa * ys[N]
    roy = sa * xs[N] + ca * ys[N]
    tx, ty = anchor[0] - rox, anchor[1] - roy
    pts = [(ca * xs[i] - sa * ys[i] + tx, sa * xs[i] + ca * ys[i] + ty)
           for i in range(N + 1)]
    angs = [phi[i] + alpha for i in range(N + 1)]
    return pts, angs


def smooth_unravel_curve(
    p: float,
    beta: float = 1.5,
    n: int = 800,
    r0: float = 1.0,
    theta_max: float = THETA_MAX,
    unravel_type: str = "whole_length",
) -> List[Point]:
    """The smooth unravel curve for ``p`` (points only).  See :func:`smooth_unravel_frames`."""
    return smooth_unravel_frames(p, beta, n, r0, theta_max, unravel_type)[0]


def smooth_free_tip(p: float, beta: float = 1.5, n: int = 800, r0: float = 1.0,
                    theta_max: float = THETA_MAX,
                    unravel_type: str = "whole_length") -> Point:
    """The free (inner) end of the smoothly unraveled curve for ``p``."""
    return smooth_unravel_curve(p, beta, n, r0, theta_max, unravel_type)[0]
