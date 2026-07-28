#!/usr/bin/env python3
"""Procedurally paint the material textures (seamlessly tileable).

Every pattern is a sum of periodic value noise, so each image tiles in both
axes.  Re-run after tweaking colours / ply counts:

    uv run python textures/generate_textures.py

Needs numpy + Pillow, both already present via the matplotlib dependency.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# Birch, linear-ish sRGB.  Face veneer is pale straw; edge plies alternate tone.
BIRCH = np.array([0.870, 0.760, 0.590])
GLUE = np.array([0.42, 0.33, 0.22])
ALU = np.array([0.780, 0.790, 0.800])


def periodic_noise(h: int, w: int, ch: int, cw: int, rng: np.random.Generator) -> np.ndarray:
    """Bilinear-interpolated value noise from a (ch, cw) grid, wrapping -> tileable."""
    grid = rng.random((ch, cw))
    ys = np.arange(h) * ch / h
    xs = np.arange(w) * cw / w
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = (ys - y0)[:, None]
    fx = (xs - x0)[None, :]
    # smoothstep the blend for softer cells
    fy = fy * fy * (3 - 2 * fy)
    fx = fx * fx * (3 - 2 * fx)
    y0 = y0 % ch
    x0 = x0 % cw
    y1 = (y0 + 1) % ch
    x1 = (x0 + 1) % cw
    a = grid[np.ix_(y0, x0)]
    b = grid[np.ix_(y0, x1)]
    c = grid[np.ix_(y1, x0)]
    d = grid[np.ix_(y1, x1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(h, w, cells, rng, octaves=3, gain=0.5):
    """A few octaves of periodic noise, normalised to [0, 1]."""
    out = np.zeros((h, w))
    amp, total = 1.0, 0.0
    cy, cx = cells
    for _ in range(octaves):
        out += amp * periodic_noise(h, w, cy, cx, rng)
        total += amp
        amp *= gain
        cy, cx = min(cy * 2, h), min(cx * 2, w)
    return out / total


def save(path: str, rgb: np.ndarray) -> None:
    img = Image.fromarray((np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8))
    img.save(path, quality=90)
    print(f"  {path}  {img.size[0]}x{img.size[1]}  {os.path.getsize(path) / 1024:.0f} KB")


def plywood_face(size: int = 512) -> np.ndarray:
    """Face veneer: long grain running along u (image columns)."""
    rng = np.random.default_rng(11)
    # streaks strongly elongated along columns (few cells across, many down)
    streaks = fbm(size, size, (48, 5), rng, octaves=3)
    fine = fbm(size, size, (128, 16), rng, octaves=2)
    blotch = fbm(size, size, (4, 3), rng, octaves=1)
    value = 1.0 + 0.16 * (streaks - 0.5) + 0.05 * (fine - 0.5) + 0.08 * (blotch - 0.5)
    # sparse darker grain lines
    lines = fbm(size, size, (96, 7), rng, octaves=2)
    value = np.where(lines > 0.68, value * 0.88, value)
    # slight warm/cool wander so it doesn't look synthetic
    tint = 1.0 + 0.05 * (fbm(size, size, (6, 4), rng) - 0.5)
    rgb = BIRCH[None, None, :] * value[..., None]
    rgb[..., 2] *= tint  # blue channel wander = subtle warmth variation
    return rgb


def plywood_edge(size: int = 256, n_plies: int = 13) -> np.ndarray:
    """Edge grain: n_plies laminations per repeat along v (image rows), glue lines between."""
    rng = np.random.default_rng(23)
    rows = (np.arange(size) + 0.5) / size          # v in [0, 1)
    wobble = 0.35 * (fbm(size, size, (2, 12), rng, octaves=2) - 0.5)
    t = rows[:, None] * n_plies + wobble           # ply coordinate per pixel
    ply = np.floor(t).astype(int) % n_plies
    frac = t - np.floor(t)
    # alternate long-grain / end-grain ply tone, each ply its own slight shade
    ply_tone = np.where(ply % 2 == 0, 1.0, 0.90)
    per_ply = 1.0 + 0.08 * (np.take((np.random.default_rng(5).random(n_plies) - 0.5), ply))
    value = ply_tone * per_ply
    # fine grain streaks running along u
    value = value * (1.0 + 0.07 * (fbm(size, size, (64, 6), rng, octaves=2) - 0.5))
    rgb = BIRCH[None, None, :] * value[..., None]
    # thin dark glue line at each ply boundary
    glue_w = 0.045
    glue = (frac < glue_w) | (frac > 1.0 - glue_w)
    rgb = np.where(glue[..., None], GLUE[None, None, :] * (0.9 + 0.2 * frac[..., None]), rgb)
    return rgb


def aluminium(size: int = 512) -> np.ndarray:
    """Brushed aluminium: fine streaks along u."""
    rng = np.random.default_rng(37)
    brush = fbm(size, size, (256, 10), rng, octaves=2)
    coarse = fbm(size, size, (48, 4), rng, octaves=2)
    value = 1.0 + 0.06 * (brush - 0.5) + 0.05 * (coarse - 0.5)
    return ALU[None, None, :] * value[..., None]


def main() -> None:
    print("painting textures:")
    save(os.path.join(HERE, "plywood_face", "basecolor.jpg"), plywood_face())
    save(os.path.join(HERE, "plywood_edge", "basecolor.jpg"), plywood_edge())
    save(os.path.join(HERE, "aluminium", "basecolor.jpg"), aluminium())


if __name__ == "__main__":
    main()
