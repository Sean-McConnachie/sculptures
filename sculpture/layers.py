"""Slice a profile-that-varies-along-x into discrete plywood layers.

Each :class:`Layer` is one physical panel: a flat sheet of material of a fixed
``thickness`` in ``x``, whose cut face is a 2-D ``(y, z)`` outline.  Because
plywood can only be cut with vertical walls, the outline is held constant
across the panel's thickness — it is evaluated once at the panel *centre*
``x = (x_lo + x_hi) / 2``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List

from .geometry import Point, closed_profile, ensure_ccw
from .progress import get_logger, track

log = get_logger(__name__)

# Given a layer-centre x (metres), return the profile curve for that layer.
CurveForX = Callable[[float], Callable[[float], float]]

# Given a panel index and its centre x (metres), return one or more ready-made
# closed (y, z) outlines for that panel.  See build_layers_from_outlines.
OutlineForX = Callable[[int, float], List[List[Point]]]


@dataclass
class Layer:
    """One plywood panel."""

    index: int
    x_lo: float                 # near face position along x (m)
    x_hi: float                 # far face position along x (m)
    x_center: float             # (x_lo + x_hi) / 2 (m)
    profile: List[Point]        # closed CCW (y, z) outline (m)
    meta: Dict = field(default_factory=dict)

    @property
    def thickness(self) -> float:
        return self.x_hi - self.x_lo


def build_layers(
    *,
    x_start: float,
    x_end: float,
    pitch: float,
    thickness: float,
    curve_for_x: CurveForX,
    y_min: float,
    y_max: float,
    samples: int,
    base_z: float,
) -> List[Layer]:
    """Build the ordered list of layers spanning ``[x_start, x_end]``.

    Parameters
    ----------
    x_start, x_end : float
        Extent of the sculpture along the stacking axis (m).
    pitch : float
        Centre-to-centre spacing between consecutive panels (m).  Equal to
        ``thickness`` gives a flush (glued) stack; ``thickness + gap`` leaves an
        air gap between panels.
    thickness : float
        Panel thickness along x (m), e.g. the plywood sheet thickness.
    curve_for_x : callable
        ``x_center -> curve``; supplies each panel's profile curve.
    y_min, y_max : float
        Lateral extent of the cut face (m).
    samples : int
        Number of points sampled along the curve — the coarseness knob
        (higher = finer, slower).
    base_z : float
        Flat edge used to close the profile into a solid (m).
    """
    if pitch <= 0:
        raise ValueError("pitch must be > 0")
    span = x_end - x_start
    n_layers = int(math.floor(span / pitch)) + 1
    n_layers = max(n_layers, 1)

    gap = pitch - thickness
    log.info(
        "Slicing %d layers over x=[%.3f, %.3f] m "
        "(pitch %.1f mm, thickness %.1f mm, gap %.1f mm, %d samples/layer)",
        n_layers, x_start, x_end,
        pitch * 1000.0, thickness * 1000.0, gap * 1000.0, samples,
    )

    layers: List[Layer] = []
    for i in track(range(n_layers), "Slicing layers", total=n_layers):
        x_lo = x_start + i * pitch
        x_hi = x_lo + thickness
        x_center = 0.5 * (x_lo + x_hi)
        curve = curve_for_x(x_center)
        profile = closed_profile(curve, y_min, y_max, samples, base_z)
        layers.append(
            Layer(
                index=i,
                x_lo=x_lo,
                x_hi=x_hi,
                x_center=x_center,
                profile=profile,
                meta={},
            )
        )
    return layers


def build_layers_from_outlines(
    *,
    x_start: float,
    pitch: float,
    thickness: float,
    n_layers: int,
    outline_for_x: OutlineForX,
) -> List[Layer]:
    """Build layers from ready-made ``(y, z)`` outlines instead of ``z = f(y)`` curves.

    ``build_layers`` is the convenience path for a single-valued height profile
    ``z = f(y)`` sealed against a flat base.  When a panel's cut face is instead a
    full 2-D polygon that no function ``z = f(y)`` can describe (a spiral band,
    say), supply the polygon directly here.

    Parameters
    ----------
    x_start : float
        Near face of the first panel along the stacking axis (m).
    pitch : float
        Centre-to-centre panel spacing (m); ``thickness + gap``.
    thickness : float
        Panel thickness along x (m).
    n_layers : int
        Number of panel *slots* along x (each slot may yield several bodies).
    outline_for_x : callable
        ``(index, x_center) -> [polygon, ...]``.  Each returned polygon becomes
        its own :class:`Layer` (its own watertight prism), so a panel built from
        several disjoint pieces — e.g. two mirrored arms that overlap — is
        supported.  Polygons are forced counter-clockwise for the mesh stage.
    """
    if pitch <= 0:
        raise ValueError("pitch must be > 0")
    n_layers = max(int(n_layers), 1)
    gap = pitch - thickness
    log.info(
        "Slicing %d panel slots (pitch %.1f mm, thickness %.1f mm, gap %.1f mm)",
        n_layers, pitch * 1000.0, thickness * 1000.0, gap * 1000.0,
    )

    layers: List[Layer] = []
    idx = 0
    for i in track(range(n_layers), "Slicing layers", total=n_layers):
        x_lo = x_start + i * pitch
        x_hi = x_lo + thickness
        x_center = 0.5 * (x_lo + x_hi)
        bodies = outline_for_x(i, x_center)
        for body in bodies:
            layers.append(
                Layer(
                    index=idx,
                    x_lo=x_lo,
                    x_hi=x_hi,
                    x_center=x_center,
                    profile=ensure_ccw(body),
                    meta={"slot": i, "bodies": len(bodies)},
                )
            )
            idx += 1
    return layers
