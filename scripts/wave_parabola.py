#!/usr/bin/env python3
"""wave_parabola — first sculpture.

Each plywood layer (a slab in the x axis) has the profile ``z = a * y**2``.
The coefficient ``a`` is linearly interpolated along x:

    x = 0.0 m  ->  a = 0.1
    x = 1.0 m  ->  a = 0.7

Because plywood can only be cut with vertical walls, every panel uses a single
profile, evaluated at the panel centre ``x = (x_lo + x_hi) / 2`` and held
constant through the slab.

Outputs (into ./output/wave_parabola/):
    * wave_parabola.stl        — solid mesh, same dimensions as the assembly
    * layers/layer_XXX_*.svg   — one CNC cut outline per panel (mm)
    * layers/layer_XXX_*.dxf   — same, as DXF
    * wave_parabola.png        — optional matplotlib preview (--preview)

Run it:
    python scripts/wave_parabola.py                 # default coarseness
    python scripts/wave_parabola.py --q 200         # finer / slower
    python scripts/wave_parabola.py --q 24 --preview
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make the `sculpture` package importable when run as a plain script.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sculpture import (  # noqa: E402
    build_layers,
    build_mesh,
    interp_param,
    parabola,
    profile_clearance,
    write_binary_stl,
    write_layer_outlines,
)

# --------------------------------------------------------------------------- #
# Parameters  (all lengths in METRES; exported in millimetres)
# --------------------------------------------------------------------------- #
MM = 0.001

# Stacking axis (x): the plywood panels are stacked along here.
X_START = 0.0
X_END = 1.0

# Parabola coefficient a, swept linearly along x.
A_AT_X_START = 0.1        # a at x = X_START
A_AT_X_END = 0.7          # a at x = X_END

# Cut face (y, z): what the CNC routes.
Y_HALF_WIDTH = 0.5        # y spans [-0.5, +0.5] m
BASE_Z = -0.05            # flat base 50 mm below the parabola vertex (seals
                          # the solid; keeps every panel watertight, no pinch)

# Panel geometry — defined SEPARATELY on purpose:
LAYER_THICKNESS = 18 * MM             # plywood sheet thickness (x)
SLICE_GAP = 18 * MM                   # air gap between adjacent panels (x)
SLICE_PITCH = LAYER_THICKNESS + SLICE_GAP   # centre-to-centre spacing (x)
# NB: pitch is thickness + gap, NOT `2 * LAYER_THICKNESS * MM` — LAYER_THICKNESS
# already carries the MM factor, so multiplying by MM again collapses the pitch
# to ~0.036 mm and stacks dozens of overlapping panels.

# Coarseness: samples along the curve per layer (higher = finer, slower).
DEFAULT_Q = 60

OUTPUT_ROOT = os.path.join(_REPO_ROOT, "output", "wave_parabola")


def a_for_x(x_center: float) -> float:
    """Linear sweep of the parabola coefficient along x."""
    return interp_param(x_center, X_START, X_END, A_AT_X_START, A_AT_X_END)


def curve_for_x(x_center: float):
    """Profile curve for the panel centred at ``x_center``."""
    return parabola(a_for_x(x_center))


def build(q: int):
    """Build the layers and the mesh for a given coarseness ``q``."""
    layers = build_layers(
        x_start=X_START,
        x_end=X_END,
        pitch=SLICE_PITCH,
        thickness=LAYER_THICKNESS,
        curve_for_x=curve_for_x,
        y_min=-Y_HALF_WIDTH,
        y_max=Y_HALF_WIDTH,
        samples=q,
        base_z=BASE_Z,
    )
    # Record per-layer metadata (used to annotate the SVGs).
    for layer in layers:
        layer.meta["a"] = a_for_x(layer.x_center)

    mesh = build_mesh(layers)
    return layers, mesh


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the wave_parabola sculpture.")
    parser.add_argument("--q", type=int, default=DEFAULT_Q,
                        help=f"curve samples per layer (coarseness; default {DEFAULT_Q})")
    parser.add_argument("--outdir", default=OUTPUT_ROOT, help="output directory")
    parser.add_argument("--no-svg", action="store_true", help="skip SVG cut files")
    parser.add_argument("--no-dxf", action="store_true", help="skip DXF cut files")
    parser.add_argument("--preview", action="store_true",
                        help="also render a matplotlib PNG (needs matplotlib)")
    parser.add_argument("--show", action="store_true",
                        help="open an interactive 3-D window (implies --preview)")
    args = parser.parse_args()

    if args.q < 2:
        parser.error("--q must be >= 2")

    t0 = time.perf_counter()
    layers, mesh = build(args.q)
    t_build = time.perf_counter() - t0

    # Sanity check: the flat base must stay clear of every parabola.
    worst = min(
        profile_clearance(curve_for_x(l.x_center), -Y_HALF_WIDTH, Y_HALF_WIDTH, args.q, BASE_Z)
        for l in layers
    )
    if worst <= 0:
        print(f"WARNING: BASE_Z touches/crosses a profile (clearance {worst * 1000:.2f} mm) — "
              "outlines may self-intersect. Lower BASE_Z.")

    os.makedirs(args.outdir, exist_ok=True)
    stl_path = os.path.join(args.outdir, "wave_parabola.stl")
    write_binary_stl(mesh, stl_path)

    layer_dir = os.path.join(args.outdir, "layers")
    outlines = write_layer_outlines(
        layers, layer_dir, svg=not args.no_svg, dxf=not args.no_dxf,
    )
    t_total = time.perf_counter() - t0

    (minx, miny, minz), (maxx, maxy, maxz) = mesh.bounds()
    print("wave_parabola")
    print(f"  coarseness q        : {args.q} samples/layer")
    print(f"  layers              : {len(layers)}  "
          f"(thickness {LAYER_THICKNESS * 1000:.0f} mm, gap {SLICE_GAP * 1000:.0f} mm, "
          f"pitch {SLICE_PITCH * 1000:.0f} mm)")
    print(f"  a range             : {layers[0].meta['a']:.3f} -> {layers[-1].meta['a']:.3f}")
    print(f"  triangles           : {len(mesh):,}")
    print(f"  bounding box (mm)   : "
          f"x[{minx*1000:.0f},{maxx*1000:.0f}] "
          f"y[{miny*1000:.0f},{maxy*1000:.0f}] "
          f"z[{minz*1000:.0f},{maxz*1000:.0f}]")
    print(f"  STL                 : {stl_path}")
    print(f"  cut outlines        : {len(outlines)} files in {layer_dir}/")
    print(f"  build {t_build*1000:.0f} ms   total {t_total*1000:.0f} ms")

    if args.preview or args.show:
        from sculpture.preview import preview_mesh
        png_path = os.path.join(args.outdir, "wave_parabola.png")
        preview_mesh(mesh, png_path=png_path, show=args.show)
        print(f"  preview PNG         : {png_path}")


if __name__ == "__main__":
    main()
