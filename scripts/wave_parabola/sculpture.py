#!/usr/bin/env python3
"""wave_parabola — first sculpture.

Each plywood layer (a slab in the x axis) has the profile ``z = a * y**2``.
The coefficient ``a`` is linearly interpolated along x:

    x = x_start  ->  a = a_at_x_start
    x = x_end    ->  a = a_at_x_end

Because plywood can only be cut with vertical walls, every panel uses a single
profile, evaluated at the panel centre ``x = (x_lo + x_hi) / 2`` and held
constant through the slab.

Parameters live in :class:`WaveParabolaConfig` (a pydantic model).  A design
*version* is a named JSON under ``scripts/wave_parabola/config/``; its stem
names the output subfolder, and the effective parameters are written back
beside the geometry.  Run with ``--config <name>`` to load one; with no config
``config/default.json`` is used if present, else the model defaults.

Outputs (into ./output/wave_parabola/<name>/):
    * wave_parabola.stl        — solid mesh, same dimensions as the assembly
    * layers/layer_XXX_*.svg   — one CNC cut outline per panel (mm)
    * layers/layer_XXX_*.dxf   — same, as DXF
    * config.json              — the effective parameters (provenance)
    * wave_parabola.png        — optional matplotlib preview (--preview)

Run it:
    uv run python scripts/wave_parabola/sculpture.py                 # default coarseness
    uv run python scripts/wave_parabola/sculpture.py --config wide --q 200
    uv run python scripts/wave_parabola/sculpture.py --q 24 --preview
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make the `sculpture` package importable when run as a plain script.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sculpture import (  # noqa: E402
    DesignConfig,
    build_layers,
    build_mesh,
    interp_param,
    output_dir,
    parabola,
    profile_clearance,
    resolve_config,
    save_config,
    write_config_template,
    write_binary_stl,
    write_layer_outlines,
)

MM = 0.001
# Design versions live beside the script, as for golden_spiral.
CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config")
OUTPUT_BASE = os.path.join(_REPO_ROOT, "output", "wave_parabola")


# --------------------------------------------------------------------------- #
# Versioned parameters  (all lengths in METRES / MM as named; exported in mm)
# --------------------------------------------------------------------------- #

class WaveParabolaConfig(DesignConfig):
    """Every knob that defines the sculpture (defaults = the current design)."""

    # Stacking axis (x): the plywood panels are stacked along here.
    x_start_m: float = 0.0
    x_end_m: float = 0.2                 # NOTE: working-copy test value (was 1.0)
    # Parabola coefficient a, swept linearly along x.
    a_at_x_start: float = 0.1
    a_at_x_end: float = 0.7
    # Cut face (y, z): what the CNC routes.
    y_half_width_m: float = 0.5          # y spans [-0.5, +0.5] m
    base_z_m: float = -0.05              # flat base sealing the solid
    # Panel geometry.
    layer_thickness_mm: float = 18.0     # plywood sheet thickness (x)
    slice_gap_mm: float = 18.0           # air gap between adjacent panels (x)
    # Coarseness: samples along the curve per layer (higher = finer, slower).
    q: int = 60


def a_for_x(cfg: WaveParabolaConfig, x_center: float) -> float:
    """Linear sweep of the parabola coefficient along x."""
    return interp_param(x_center, cfg.x_start_m, cfg.x_end_m, cfg.a_at_x_start, cfg.a_at_x_end)


def curve_for_x(cfg: WaveParabolaConfig, x_center: float):
    """Profile curve for the panel centred at ``x_center``."""
    return parabola(a_for_x(cfg, x_center))


def build(cfg: WaveParabolaConfig):
    """Build the layers and the mesh from a config."""
    thickness = cfg.layer_thickness_mm * MM
    pitch = thickness + cfg.slice_gap_mm * MM
    layers = build_layers(
        x_start=cfg.x_start_m,
        x_end=cfg.x_end_m,
        pitch=pitch,
        thickness=thickness,
        curve_for_x=lambda xc: curve_for_x(cfg, xc),
        y_min=-cfg.y_half_width_m,
        y_max=cfg.y_half_width_m,
        samples=cfg.q,
        base_z=cfg.base_z_m,
    )
    for layer in layers:
        layer.meta["a"] = a_for_x(cfg, layer.x_center)
    mesh = build_mesh(layers)
    return layers, mesh, {"thickness": thickness, "pitch": pitch}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the wave_parabola sculpture.")
    parser.add_argument("--config", default=None,
                        help="config name or path (scripts/wave_parabola/config/<name>.json); "
                             "its stem names the output folder. Omit for defaults ('default').")
    parser.add_argument("--q", type=int, default=None,
                        help="override curve samples per layer (coarseness)")
    parser.add_argument("--outdir", default=None, help="override output directory")
    parser.add_argument("--no-svg", action="store_true", help="skip SVG cut files")
    parser.add_argument("--no-dxf", action="store_true", help="skip DXF cut files")
    parser.add_argument("--preview", action="store_true",
                        help="also render a matplotlib PNG (needs matplotlib)")
    parser.add_argument("--show", action="store_true",
                        help="open an interactive 3-D window (implies --preview)")
    args = parser.parse_args()

    write_config_template(WaveParabolaConfig, CONFIG_DIR)

    cfg, name = resolve_config(WaveParabolaConfig, CONFIG_DIR, args.config)
    if args.q is not None:
        cfg = cfg.model_copy(update={"q": args.q})
    if cfg.q < 2:
        parser.error("q must be >= 2")

    outdir = args.outdir or output_dir(OUTPUT_BASE, name)

    t0 = time.perf_counter()
    layers, mesh, info = build(cfg)
    t_build = time.perf_counter() - t0

    # Sanity check: the flat base must stay clear of every parabola.
    worst = min(
        profile_clearance(curve_for_x(cfg, l.x_center),
                          -cfg.y_half_width_m, cfg.y_half_width_m, cfg.q, cfg.base_z_m)
        for l in layers
    )
    if worst <= 0:
        print(f"WARNING: base_z touches/crosses a profile (clearance {worst * 1000:.2f} mm) — "
              "outlines may self-intersect. Lower base_z_m.")

    os.makedirs(outdir, exist_ok=True)
    cfg_path = save_config(cfg, outdir)
    stl_path = os.path.join(outdir, "wave_parabola.stl")
    write_binary_stl(mesh, stl_path)

    layer_dir = os.path.join(outdir, "layers")
    outlines = write_layer_outlines(
        layers, layer_dir, svg=not args.no_svg, dxf=not args.no_dxf,
    )
    t_total = time.perf_counter() - t0

    (minx, miny, minz), (maxx, maxy, maxz) = mesh.bounds()
    print("wave_parabola")
    print(f"  config / name       : {args.config or '(defaults)'}  ->  {name}")
    print(f"  coarseness q        : {cfg.q} samples/layer")
    print(f"  layers              : {len(layers)}  "
          f"(thickness {info['thickness'] * 1000:.0f} mm, gap {cfg.slice_gap_mm:.0f} mm, "
          f"pitch {info['pitch'] * 1000:.0f} mm)")
    print(f"  a range             : {layers[0].meta['a']:.3f} -> {layers[-1].meta['a']:.3f}")
    print(f"  triangles           : {len(mesh):,}")
    print(f"  bounding box (mm)   : "
          f"x[{minx*1000:.0f},{maxx*1000:.0f}] "
          f"y[{miny*1000:.0f},{maxy*1000:.0f}] "
          f"z[{minz*1000:.0f},{maxz*1000:.0f}]")
    print(f"  config              : {cfg_path}")
    print(f"  STL                 : {stl_path}")
    print(f"  cut outlines        : {len(outlines)} files in {layer_dir}/")
    print(f"  build {t_build*1000:.0f} ms   total {t_total*1000:.0f} ms")

    if args.preview or args.show:
        from sculpture.preview import preview_mesh
        png_path = os.path.join(outdir, "wave_parabola.png")
        preview_mesh(mesh, png_path=png_path, show=args.show)
        print(f"  preview PNG         : {png_path}")


if __name__ == "__main__":
    main()
