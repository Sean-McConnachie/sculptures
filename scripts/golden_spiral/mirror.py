"""Golden-spiral sculpture — mirror one band into a balanced two-arm figure.

:func:`surface.build_surface` gives a single *lopsided* band with a hardware tab
at its outer end.  A sculpture wants that mass balanced, so we add a **second
arm** by mirroring the whole band off the tab.  With the default (rotate) mode
the piece reads as a *partially-completed "S"*: two same-handed spirals sharing
one central tab, coiled at low ``p`` and straightening into a single bar at
``p = 1``.

Mirror modes (see :func:`mirror_points`):

* ``rotate`` — **180° about the tab centroid** (default).  Same handedness → an
  ``S`` / ``Z``.  A rectangle is centrally symmetric about its own centroid, so
  the rotated tab lands *exactly* on the original: the two arms share **one**
  central tab (the mount), not two.
* ``reflect`` — mirror across the tab axis (its centreline).  *Opposite*
  handedness → a mirror-symmetric "butterfly".
* ``perp`` — mirror across the line through the tab centroid *perpendicular* to
  the tab axis.

Step 2 — the **fold**.  Along the stacking axis ``p`` sweeps ``0 → 1 → 0``
(unravel, then re-ravel); the returning half is *folded the opposite way* by an
extra reflection across the tab axis, so the finished stack is symmetric
(coil → straight sheet → coil, opening the other way).  See
:func:`fold_sequence` / :func:`build_stack_panel`.

Pure standard library (operates on the point lists from :mod:`surface`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from golden_spiral import spiral, surface

Point = Tuple[float, float]

# Keys in a panel dict that hold point lists (everything the fold reflects).
_POINT_KEYS = ("arm_a", "arm_b", "inner_a", "outer_a", "inner_b", "outer_b")


# --------------------------------------------------------------------------- #
# Rigid transforms
# --------------------------------------------------------------------------- #

def rotate180(points: List[Point], center: Point) -> List[Point]:
    """Rotate ``points`` by 180° about ``center`` (the point reflection ``2C − x``)."""
    cx, cy = center
    return [(2.0 * cx - x, 2.0 * cy - y) for (x, y) in points]


def rotate(points: List[Point], center: Point, angle: float) -> List[Point]:
    """Rotate ``points`` about ``center`` by ``angle`` radians (CCW)."""
    cx, cy = center
    ca, sa = math.cos(angle), math.sin(angle)
    return [(cx + ca * (x - cx) - sa * (y - cy),
             cy + sa * (x - cx) + ca * (y - cy)) for (x, y) in points]


def reflect(points: List[Point], center: Point, angle: float) -> List[Point]:
    """Reflect ``points`` across the line through ``center`` at ``angle`` (radians)."""
    cx, cy = center
    c2, s2 = math.cos(2.0 * angle), math.sin(2.0 * angle)
    out: List[Point] = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        out.append((cx + c2 * dx + s2 * dy, cy + s2 * dx - c2 * dy))
    return out


# --------------------------------------------------------------------------- #
# Tab reference frame (the shared hub the arms mirror about)
# --------------------------------------------------------------------------- #

def tab_centroid(surf: Dict[str, object]) -> Point:
    """Centre of the tab rectangle — the mirror pivot / shared hub."""
    tab = surf["tab"]  # [inner_end, inner_tab, outer_tab, outer_end]
    return (sum(c[0] for c in tab) / 4.0, sum(c[1] for c in tab) / 4.0)


def tab_axis_angle(surf: Dict[str, object]) -> float:
    """Direction of the tab (the shared end tangent), in radians."""
    inner_end, inner_tab = surf["tab"][0], surf["tab"][1]
    return math.atan2(inner_tab[1] - inner_end[1], inner_tab[0] - inner_end[0])


def mirror_points(points: List[Point], surf: Dict[str, object], mode: str) -> List[Point]:
    """Mirror ``points`` off ``surf``'s tab per ``mode`` (rotate / reflect / perp)."""
    center = tab_centroid(surf)
    if mode == "rotate":
        return rotate180(points, center)
    if mode == "reflect":
        return reflect(points, center, tab_axis_angle(surf))
    if mode == "perp":
        return reflect(points, center, tab_axis_angle(surf) + math.pi / 2.0)
    raise ValueError(f"unknown mirror mode: {mode!r} (rotate / reflect / perp)")


# --------------------------------------------------------------------------- #
# Two-arm panel  (step 1)
# --------------------------------------------------------------------------- #

def build_panel(surf: Dict[str, object], mode: str = "rotate") -> Dict[str, object]:
    """Mirror one band ``surf`` into the balanced two-arm panel.

    ``arm_a`` is the original outline; ``arm_b`` its mirror.  With ``mode ==
    "rotate"`` the two arms share the single central tab exactly.  Edge polylines
    (``inner_*`` / ``outer_*``) are carried through for styled drawing.
    """
    return {
        "mode": mode,
        "p": surf["p"],
        "w": surf["w"],
        "pivot": tab_centroid(surf),
        "arm_a": surf["outline"],
        "arm_b": mirror_points(surf["outline"], surf, mode),
        "inner_a": surf["inner"],
        "outer_a": surf["outer"],
        "inner_b": mirror_points(surf["inner"], surf, mode),
        "outer_b": mirror_points(surf["outer"], surf, mode),
    }


# --------------------------------------------------------------------------- #
# The fold sweep  (step 2)
# --------------------------------------------------------------------------- #

def _smoothstep(x: float) -> float:
    """Hermite S-curve on ``[0,1]``: ``S(0)=0``, ``S(1)=1``, ``S'(0)=S'(1)=0``."""
    return x * x * (3.0 - 2.0 * x)


def stepped_warp(p: float, steps: int) -> float:
    """Smooth staircase on ``[0,1]``: ``steps`` stacked smoothsteps.

    Splits ``[0,1]`` into ``steps`` equal sub-intervals, each a smoothstep, so the
    result moves *slowly* (zero slope) at every ``p = j/steps`` (``j = 0..steps``)
    and quickly between. ``steps = 1`` is a single S-curve (slow only at the two
    ends); ``steps = 2`` adds one plateau at the midpoint (the ``1/4`` & ``3/4``
    slow points once mirrored across the fold). Monotonic, with ``g(0)=0``,
    ``g(1)=1``.
    """
    K = max(int(steps), 1)
    seg = min(int(p * K), K - 1)                     # segment index (clamp p=1 end)
    local = p * K - seg                              # position within it, [0,1]
    return (seg + _smoothstep(local)) / K


def fold_sequence(n_panels: int, mode: str = "reflect", p_bias: float = 1.0,
                  p_warp: str = "power", p_steps: int = 2) -> List[Tuple[float, int]]:
    """``(p, fold)`` for each panel up the stacking axis.

    ``mode`` controls how the stack sweeps ``p``:

    * ``reflect`` — ``p`` is a triangle wave ``0 → 1 → 0`` (unravel to the straight
      sheet, then re-ravel); ``fold`` is ``+1`` up and ``−1`` back, so the returning
      half is *mirrored* across the tab axis (opposite chirality → the two ends
      read as a butterfly when viewed down the stack).
    * ``same`` — the same ``0 → 1 → 0`` sweep, but ``fold`` stays ``+1``: the
      returning half re-coils in the *same* handedness, so the whole stack reads
      as one consistent rotate-``S`` (symmetric, no mirror).
    * ``none`` — ``p`` ramps ``0 → 1`` once (no return); a one-directional sweep
      from coiled to straight.

    ``p_warp`` reshapes the triangle value ``t`` (applied per half, so the
    ``0→1→0`` sweep stays symmetric); the sculpture applies it only for the
    ``upto_p`` unravel:

    * ``power`` — ``t -> t**(1/p_bias)``: ``p_bias > 1`` makes ``p`` climb steeply
      just inside each coiled tip and plateau toward the center; ``1.0`` = linear.
    * ``stepped`` — ``t -> stepped_warp(t, p_steps)``: a smooth staircase that
      moves slowly at the tips, the center, and ``p_steps − 1`` evenly-spaced
      plateaus between (``p_steps = 2`` → slow at the tips, ``1/4``, center, ``3/4``).

    ``n_panels = 1`` yields a single ``p = 0`` panel.
    """
    if n_panels < 2:
        return [(0.0, 1)]
    inv = 1.0 / p_bias
    seq: List[Tuple[float, int]] = []
    for i in range(n_panels):
        t = i / (n_panels - 1)                       # 0 .. 1 along the stack
        if mode == "none":
            p, fold = t, 1                           # p: 0 -> 1, no fold
        else:
            p = 1.0 - abs(2.0 * t - 1.0)             # 0 -> 1 -> 0
            fold = -1 if (mode == "reflect" and t > 0.5) else 1
        if p_warp == "stepped":
            p = stepped_warp(p, p_steps)             # slow at tips/center + plateaus
        elif inv != 1.0:
            p = p ** inv                             # power: fast at tips, flat at center
        seq.append((p, fold))
    return seq


def s_outline(surf: Dict[str, object]) -> List[Point]:
    """The two rotate-mirrored arms merged into ONE simple closed polygon.

    Only valid for ``rotate`` mode: the tab is centrally symmetric about its
    centroid, so the second arm shares the tab exactly and attaches on the
    *opposite* edge — the two bodies never overlap, and their union is a single
    simple region (the "S").  We splice by cutting each arm's outline at the tab
    far edge and joining through the two tab *side* edges::

        outer_tab ─(arm A body)─ inner_tab ─[side]─ inner_end ─(arm B body)─ outer_end ─[side]─ ⟲

    Arm A keeps its two tab *side* edges (inner-side and outer-side); arm B
    contributes only its coiling *body*, spliced across the tab's far edge.  The
    near and far tab edges become interior and vanish.  (``reflect`` / ``perp``
    arms overlap and cannot be merged this way — keep them as separate bodies.)
    """
    A = list(surf["outline"])
    inner_end, inner_tab, outer_tab, outer_end = surf["tab"]
    m = len(A)
    try:
        k = next(i for i, pt in enumerate(A) if pt == inner_tab)   # A[k] = inner_tab
    except StopIteration:  # pragma: no cover - guards against a surface refactor
        raise ValueError("tab corner not found in surface outline")
    # build_surface lays the tab bump as  .. inner_end, inner_tab, outer_tab, outer_end ..
    if not (A[(k - 1) % m] == inner_end
            and A[(k + 1) % m] == outer_tab
            and A[(k + 2) % m] == outer_end):
        raise ValueError("surface outline tab layout unexpected")

    # Arm A body only (outer_end -> outer edge -> tip -> inner edge -> inner_end),
    # i.e. the outline with the whole tab bump cut out — no tab edges at all.
    arm_a_body = A[k + 2:] + A[:k]
    # Arm B body is that rotated 180° about the tab; it runs inner_tab -> outer_tab.
    arm_b_body = rotate180(arm_a_body, tab_centroid(surf))
    # OA keeps arm A's body AND its two tab side edges: outer_tab -> .. -> inner_tab.
    OA = A[k + 1:] + A[:k + 1]
    return OA + arm_b_body[1:-1]      # drop arm B's shared far-edge corners


def panel_outlines(
    p: float,
    fold: int = 1,
    mode: str = "rotate",
    beta: float = 1.5,
    n: int = 800,
    r0: float = 1.0,
    rotate_angle: float = math.pi,
    theta_max: float = spiral.THETA_MAX,
    **surf_kw: object,
) -> List[List[Point]]:
    """Ready spiral-plane outline polygon(s) for one stack panel.

    Returns a list of closed polygons (in the band's own plane / units):

    * ``rotate`` at ``rotate_angle == 180°`` → ONE merged "S" polygon (the two
      arms share the tab; see :func:`s_outline`);
    * ``rotate`` at any other angle → TWO polygons (the second arm is the first
      rotated by ``rotate_angle`` about the tab centroid; the tab no longer
      coincides, so they stay separate bodies);
    * ``reflect`` / ``perp`` → TWO polygons (the two overlapping arms).

    ``fold = -1`` reflects the whole panel across the tab axis (the returning
    half of the stack, folded opposite).  ``theta_max`` sets how far the spiral
    winds.  ``surf_kw`` forwards ``w`` etc. to :func:`surface.build_surface`.
    Orientation is left as produced; the caller (or
    :func:`layers.build_layers_from_outlines`) makes each CCW.
    """
    surf = surface.build_surface(p, beta=beta, n=n, r0=r0, theta_max=theta_max, **surf_kw)
    if mode == "rotate":
        if abs(rotate_angle - math.pi) < 1e-9:
            outs = [s_outline(surf)]                       # shared-tab merged S
        else:
            outs = [surf["outline"],
                    rotate(surf["outline"], tab_centroid(surf), rotate_angle)]
    else:
        outs = [surf["outline"], mirror_points(surf["outline"], surf, mode)]
    if fold < 0:
        axis = tab_axis_angle(surf)
        center = tab_centroid(surf)
        outs = [reflect(o, center, axis) for o in outs]
    return outs


def build_stack_panel(
    p: float,
    fold: int = 1,
    mode: str = "rotate",
    beta: float = 1.5,
    n: int = 800,
    r0: float = 1.0,
    **surf_kw: object,
) -> Dict[str, object]:
    """Panel at unravel ``p`` with the fold applied (``fold = −1`` folds opposite).

    Builds the band, mirrors it into the two-arm panel, then — for ``fold < 0`` —
    reflects the whole panel across the tab axis so the returning half of the
    stack opens the other way.  ``surf_kw`` forwards ``w_min`` / ``w_max`` /
    ``l_tab`` / ``tip_fillet`` / ``n_bezier`` to :func:`surface.build_surface`.
    """
    surf = surface.build_surface(p, beta=beta, n=n, r0=r0, **surf_kw)
    panel = build_panel(surf, mode)
    panel["fold"] = fold
    if fold < 0:
        axis = tab_axis_angle(surf)
        center = panel["pivot"]
        for key in _POINT_KEYS:
            panel[key] = reflect(panel[key], center, axis)
    return panel
