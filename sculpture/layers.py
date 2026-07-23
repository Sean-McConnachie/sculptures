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

from .geometry import Point, closed_profile
from .progress import get_logger, track

log = get_logger(__name__)

# Given a layer-centre x (metres), return the profile curve for that layer.
CurveForX = Callable[[float], Callable[[float], float]]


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
