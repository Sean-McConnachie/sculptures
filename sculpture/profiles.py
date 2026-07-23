"""Profile curves and 1-D interpolation helpers.

A *profile curve* maps a lateral coordinate ``y`` (metres) to a height ``z``
(metres).  Every layer of a sculpture is defined by one such curve, evaluated
at that layer's position along the stacking axis (``x``).

Keep functions here small and pure so they can be reused and composed across
many different sculptures.
"""
from __future__ import annotations

from typing import Callable

# A profile curve: z = f(y)
Curve = Callable[[float], float]


def lerp(t: float, v0: float, v1: float) -> float:
    """Linear blend: ``t=0`` -> ``v0``, ``t=1`` -> ``v1``."""
    return v0 + (v1 - v0) * t


def clamp01(t: float) -> float:
    return 0.0 if t < 0.0 else 1.0 if t > 1.0 else t


def interp_param(
    x: float,
    x0: float,
    x1: float,
    v0: float,
    v1: float,
    clamp: bool = True,
) -> float:
    """Linearly interpolate a scalar parameter between two anchors.

    Used, for example, to sweep the parabola coefficient ``a`` from ``v0`` at
    ``x0`` to ``v1`` at ``x1``.  With ``clamp=True`` the value is held constant
    outside ``[x0, x1]`` instead of extrapolating.
    """
    if x1 == x0:
        return v0
    t = (x - x0) / (x1 - x0)
    if clamp:
        t = clamp01(t)
    return lerp(t, v0, v1)


def parabola(a: float) -> Curve:
    """Return the curve ``z = a * y**2``.

    ``a`` carries units of 1/length (with ``y`` in metres, ``z`` is in metres).
    """
    return lambda y: a * y * y
