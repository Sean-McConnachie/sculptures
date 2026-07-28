#!/usr/bin/env python3
"""golden_spiral, phase 4 — the sculpture: map p onto the stacking axis x.

The unravel parameter ``p`` (0 = coiled, 1 = straight) becomes the third
dimension.  Up the stacking axis ``x`` we lay one plywood panel per step, its
(y, z) cut face being the two-arm mirrored band (see ``mirror.py`` / ``surface.py``)
at that step's ``p``.  ``p`` follows the fold sweep ``0 -> 1 -> 0`` (unravel to a
straight sheet at the middle of the stack, then re-ravel with the returning half
folded to the opposite side), so the finished stack is symmetric.

Parameters live in :class:`GoldenSpiralConfig` (a pydantic model).  A design
*version* is a named JSON under ``config/golden_spiral_sculpture/``; its stem
names the output subfolder, and the effective parameters are written back beside
the geometry.  Run with ``--config <name>`` to load one; with no config the model
defaults are used under the name ``default``.

Mirror mode (``mirror_mode``, default ``rotate`` = the S):

* ``rotate`` — 180° rotation (point reflection) about the tab centroid; the two
  arms share one tab and merge into a single simple outline, so each panel is ONE
  prism / ONE cut file;
* ``reflect`` / ``perp`` — the arms overlap, so each panel is TWO prisms / two cut
  files (the STL is intentionally many bodies; see the repo notes).

Outputs (into ./output/golden_spiral/sculpture/<name>/):

    golden_spiral.stl          — solid mesh (many prisms)
    layers/layer_XXX_*.svg     — one CNC cut outline per body (mm)
    layers/layer_XXX_*.dxf     — same, as DXF
    config.json                — the effective parameters (provenance)
    golden_spiral.png          — optional matplotlib preview (--preview)

Run it:
    uv run python scripts/golden_spiral/sculpture.py
    uv run python scripts/golden_spiral/sculpture.py --config tall --preview
    uv run python scripts/golden_spiral/sculpture.py --mirror-mode reflect --q 300
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Literal

from pydantic import Field

# Make both `sculpture` (repo root) and the `golden_spiral` package importable.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(_SCRIPTS)
for _p in (_REPO_ROOT, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sculpture import (  # noqa: E402
    DesignConfig,
    build_layers_from_outlines,
    build_mesh,
    get_logger,
    output_dir,
    profile_is_simple,
    resolve_config,
    save_config,
    write_config_template,
    write_binary_stl,
    write_layer_outlines,
    write_sculpture_glb,
)
from golden_spiral import mirror, spiral  # noqa: E402

log = get_logger("sculpture.golden_spiral")

MM = 0.001
CONFIG_DIR = os.path.join(_HERE, "config")   # config lives in the sculpture's dir
OUTPUT_BASE = os.path.join(_REPO_ROOT, "output", "golden_spiral", "sculpture")


# --------------------------------------------------------------------------- #
# Versioned parameters
# --------------------------------------------------------------------------- #

class GoldenSpiralConfig(DesignConfig):
    """Every knob that defines the sculpture (defaults = the current design)."""

    # Master size: the spiral's constant arc length P.
    p_length_m: float = 1.2
    # How far the spiral winds (a pi-expression: "pi", "4*pi", "3.2pi", ...).
    theta_max: str = "4*pi"
    # Stacking axis: 18 mm ply + 18 mm gap, 1.8 m total.
    x_total_m: float = 1.8
    layer_thickness_mm: float = 18.0
    slice_gap_mm: float = 18.0
    # Band width (physical mm) tapers ALONG the spiral within every layer:
    #   w_xz_min at the inner (coiled) tip, w_xz_max at the outer (straight/tab) end.
    # The same taper on every layer; independent of the unravel p.
    w_xz_min_mm: float = 6.0
    w_xz_max_mm: float = 19.0
    l_tab_mm: float = 46.0       # hardware-tab length
    tip_fillet_mm: float = 3.0   # rounding of the blunt theta=0 cap
    # Unravel + coarseness + mirror.
    # How the band unravels as p sweeps the stack:
    #   whole_length = the whole wire relaxes together (outer coils open up too);
    #   upto_p       = peel only the inner arc up to u=p, outer coils stay locked
    #                  to the pristine spiral (they never cover themselves).
    unravel_type: Literal["whole_length", "upto_p"] = "whole_length"
    # upto_p only: how p is warped against the layer (inert for whole_length).
    #   power   — p = t**(1/upto_p_bias); >1 activates p fast near the coiled tips
    #             and plateaus toward the straight center; 1.0 = linear triangle.
    #   stepped — a smooth staircase: p moves slowly at the tips, the center, and
    #             upto_p_steps-1 evenly-spaced plateaus between (2 => 1/4 & 3/4).
    upto_p_warp: Literal["power", "stepped"] = "power"
    upto_p_bias: float = Field(default=1.0, gt=0.0)   # power warp strength
    upto_p_steps: int = Field(default=2, ge=1)        # stepped warp plateau count
    beta: float = 1.5            # inner-first unravel strength
    q: int = 200                 # spiral samples per edge (coarseness/speed)
    mirror_mode: Literal["rotate", "reflect", "perp"] = "rotate"   # per-panel arm mirror
    # Arm angle for rotate mode (180 = the merged S / 1 body; other angles = 2 bodies).
    rotate_angle_deg: float = 180.0
    # How the stack sweeps p:  same = one consistent rotate-S (symmetric re-coil);
    # reflect = returning half mirrored (butterfly look); none = one-way 0->1 sweep.
    fold_mode: Literal["same", "reflect", "none"] = "same"


def build(cfg: GoldenSpiralConfig):
    """Build the layers and mesh from a config; returns (layers, mesh, info)."""
    theta_max = spiral.parse_theta(cfg.theta_max)           # radians the spiral winds
    scale = spiral.scale_for_length(cfg.p_length_m, theta_max)   # r0 giving arc length P
    anchor = spiral.spiral_point(theta_max, scale)          # fixed y,z registration
    rotate_angle = math.radians(cfg.rotate_angle_deg)

    thickness = cfg.layer_thickness_mm * MM
    gap = cfg.slice_gap_mm * MM
    pitch = thickness + gap
    n_slots = max(int(round(cfg.x_total_m / pitch)), 1)
    # The p-vs-layer warp is an upto_p-only knob (inert for whole_length).
    warp = cfg.upto_p_warp if cfg.unravel_type == "upto_p" else "power"
    p_bias = cfg.upto_p_bias if cfg.unravel_type == "upto_p" else 1.0
    seq = mirror.fold_sequence(n_slots, mode=cfg.fold_mode, p_bias=p_bias,
                               p_warp=warp, p_steps=cfg.upto_p_steps)  # (p, fold) per slot

    # Width tapers along the arc, the same for every panel (independent of p / x):
    # w_xz_min at the inner (coiled) tip, w_xz_max at the outer (straight/tab) end.
    tab_kw = dict(w_inner=cfg.w_xz_min_mm * MM, w_outer=cfg.w_xz_max_mm * MM,
                  l_tab=cfg.l_tab_mm * MM, tip_fillet=cfg.tip_fillet_mm * MM)
    non_simple = []                                         # (slot, p) with self-overlap

    def outline_for_x(index: int, x_center: float):
        p, fold = seq[index]
        bodies = mirror.panel_outlines(
            p, fold=fold, mode=cfg.mirror_mode, beta=cfg.beta, n=cfg.q, r0=scale,
            rotate_angle=rotate_angle, theta_max=theta_max,
            unravel_type=cfg.unravel_type, **tab_kw,
        )
        out = []
        for body in bodies:
            # spiral plane (X, Y) -> panel (y, z), registered on the fixed anchor.
            poly = [(x - anchor[0], y - anchor[1]) for (x, y) in body]
            if not profile_is_simple(poly):
                non_simple.append((index, p))
            out.append(poly)
        return out

    layers = build_layers_from_outlines(
        x_start=0.0, pitch=pitch, thickness=thickness,
        n_layers=n_slots, outline_for_x=outline_for_x,
    )
    mesh = build_mesh(layers)
    info = {
        "scale": scale, "n_slots": n_slots, "seq": seq, "pitch": pitch,
        "thickness": thickness, "gap": gap, "non_simple": non_simple,
        "bodies_per_slot": len(layers) / n_slots,
        "theta_max": theta_max, "rotate_angle": rotate_angle,
        "p_bias": p_bias, "p_warp": warp,
    }
    return layers, mesh, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the golden_spiral sculpture.")
    parser.add_argument("--config", default=None,
                        help="config name or path (config/golden_spiral_sculpture/<name>.json); "
                             "its stem names the output folder. Omit for defaults ('default').")
    # Quick overrides (applied on top of the config; reflected in the saved config).
    parser.add_argument("--q", type=int, default=None,
                        help="override spiral samples per edge (coarseness/speed)")
    parser.add_argument("--mirror-mode", choices=("rotate", "reflect", "perp"), default=None,
                        help="override the second-arm mirror")
    parser.add_argument("--unravel-type", choices=("whole_length", "upto_p"), default=None,
                        help="override how the band unravels with p "
                             "(whole_length = all at once; upto_p = peel to u=p, outer locked)")
    parser.add_argument("--upto-p-warp", choices=("power", "stepped"), default=None,
                        help="upto_p only: p-vs-layer warp shape "
                             "(power = bias exponent; stepped = smooth staircase)")
    parser.add_argument("--upto-p-bias", type=float, default=None,
                        help="upto_p power warp: >1 = fast at the coiled tips, flat "
                             "at center; 1.0 = linear triangle")
    parser.add_argument("--upto-p-steps", type=int, default=None,
                        help="upto_p stepped warp: smoothstep segments per half "
                             "(2 = plateaus at 1/4 & 3/4)")
    parser.add_argument("--outdir", default=None, help="override output directory")
    parser.add_argument("--glb", action="store_true",
                        help="also write a textured GLB (plywood face/edge materials) "
                             "for showroom viewing")
    parser.add_argument("--no-svg", action="store_true", help="skip SVG cut files")
    parser.add_argument("--no-dxf", action="store_true", help="skip DXF cut files")
    parser.add_argument("--preview", action="store_true",
                        help="also render a matplotlib PNG (needs matplotlib)")
    parser.add_argument("--show", action="store_true",
                        help="open an interactive 3-D window (implies --preview)")
    args = parser.parse_args()

    # Make sure a checked-in default config exists to copy from.
    write_config_template(GoldenSpiralConfig, CONFIG_DIR)

    cfg, name = resolve_config(GoldenSpiralConfig, CONFIG_DIR, args.config)
    overrides = {}
    if args.q is not None:
        overrides["q"] = args.q
    if args.mirror_mode is not None:
        overrides["mirror_mode"] = args.mirror_mode
    if args.unravel_type is not None:
        overrides["unravel_type"] = args.unravel_type
    if args.upto_p_warp is not None:
        overrides["upto_p_warp"] = args.upto_p_warp
    if args.upto_p_bias is not None:
        overrides["upto_p_bias"] = args.upto_p_bias
    if args.upto_p_steps is not None:
        overrides["upto_p_steps"] = args.upto_p_steps
    if overrides:
        cfg = cfg.model_copy(update=overrides)
    if cfg.q < 2:
        parser.error("q must be >= 2")
    if cfg.upto_p_bias <= 0:
        parser.error("upto_p_bias must be > 0")
    if cfg.upto_p_steps < 1:
        parser.error("upto_p_steps must be >= 1")

    outdir = args.outdir or output_dir(OUTPUT_BASE, name)

    t0 = time.perf_counter()
    layers, mesh, info = build(cfg)
    t_build = time.perf_counter() - t0

    if info["non_simple"]:
        worst = ", ".join(f"slot {s} (p={p:.2f})" for s, p in info["non_simple"][:6])
        more = "" if len(info["non_simple"]) <= 6 else f" (+{len(info['non_simple']) - 6} more)"
        print(f"WARNING: {len(info['non_simple'])} outline(s) self-intersect — a band "
              f"overlaps a neighbouring coil; reduce w_xz_min_mm (the inner-tip width) "
              f"or raise p_length_m: {worst}{more}")

    os.makedirs(outdir, exist_ok=True)
    cfg_path = save_config(cfg, outdir)
    stl_path = os.path.join(outdir, "golden_spiral.stl")
    write_binary_stl(mesh, stl_path)

    glb_path = None
    if args.glb:
        glb_path = write_sculpture_glb(
            layers, os.path.join(outdir, "golden_spiral.glb"), name=f"golden_spiral_{name}",
        )

    layer_dir = os.path.join(outdir, "layers")
    outlines = write_layer_outlines(
        layers, layer_dir, svg=not args.no_svg, dxf=not args.no_dxf,
    )
    t_total = time.perf_counter() - t0

    seq = info["seq"]
    (minx, miny, minz), (maxx, maxy, maxz) = mesh.bounds()
    print("golden_spiral sculpture")
    print(f"  config / name       : {args.config or '(defaults)'}  ->  {name}")
    print(f"  mirror mode         : {cfg.mirror_mode}  (angle {cfg.rotate_angle_deg:g}°)")
    print(f"  spiral length P     : {cfg.p_length_m:.3f} m  (r0 = {info['scale'] * 1000:.3f} mm)")
    print(f"  theta_max           : {cfg.theta_max}  = {info['theta_max'] / math.pi:.3f}π")
    print(f"  panel slots         : {info['n_slots']}  "
          f"(thickness {info['thickness'] * 1000:.0f} mm, gap {info['gap'] * 1000:.0f} mm, "
          f"pitch {info['pitch'] * 1000:.0f} mm)")
    print(f"  bodies / prisms     : {len(layers)}  ({info['bodies_per_slot']:.0f} per slot)")
    utype = cfg.unravel_type
    if cfg.unravel_type == "upto_p":
        if cfg.upto_p_warp == "stepped":
            utype += f"  (p warp stepped: {cfg.upto_p_steps} step(s)/half, slow at tips/center + plateaus)"
        else:
            bias_note = ('fast at tips' if cfg.upto_p_bias > 1
                         else 'fast at center' if cfg.upto_p_bias < 1 else 'linear')
            utype += f"  (p warp power, bias {cfg.upto_p_bias:g}: {bias_note})"
    print(f"  unravel type        : {utype}")
    print(f"  fold mode           : {cfg.fold_mode}")
    print(f"  p sweep             : {seq[0][0]:.2f} -> {max(p for p, _ in seq):.2f} -> "
          f"{seq[-1][0]:.2f}")
    print(f"  band width          : {cfg.w_xz_min_mm:.0f} (inner tip) -> {cfg.w_xz_max_mm:.0f} (outer/tab) mm")
    print(f"  coarseness q        : {cfg.q} samples/edge")
    print(f"  triangles           : {len(mesh):,}")
    print(f"  bounding box (mm)   : "
          f"x[{minx*1000:.0f},{maxx*1000:.0f}] "
          f"y[{miny*1000:.0f},{maxy*1000:.0f}] "
          f"z[{minz*1000:.0f},{maxz*1000:.0f}]")
    print(f"  config              : {cfg_path}")
    print(f"  STL                 : {stl_path}")
    if glb_path:
        print(f"  GLB                 : {glb_path}")
    print(f"  cut outlines        : {len(outlines)} files in {layer_dir}/")
    print(f"  build {t_build*1000:.0f} ms   total {t_total*1000:.0f} ms")

    if args.preview or args.show:
        from sculpture.preview import preview_mesh
        png_path = os.path.join(outdir, "golden_spiral.png")
        preview_mesh(mesh, png_path=png_path, show=args.show)
        print(f"  preview PNG         : {png_path}")


if __name__ == "__main__":
    main()
