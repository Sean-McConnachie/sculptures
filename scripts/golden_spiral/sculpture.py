#!/usr/bin/env python3
"""golden_spiral, phase 4 — the sculpture: map p onto the stacking axis x.

The unravel parameter ``p`` (0 = coiled, 1 = straight) becomes the third
dimension.  Up the stacking axis ``x`` we lay one plywood panel per step, its
(y, z) cut face being the two-arm mirrored band (see ``mirror.py`` / ``surface.py``)
at that step's ``p``.  ``p`` follows the fold sweep ``0 -> 1 -> 0`` (unravel to a
straight sheet at the middle of the stack, then re-ravel with the returning half
folded to the opposite side), so the finished stack is symmetric.

Dimensions (all metres internally, exported in mm):

* spiral arc length ``P`` — the master size knob (``--P``, default 1.2 m);
* ``18 mm`` plywood, ``18 mm`` air gap  ->  ``36 mm`` pitch;
* total ``1.8 m`` along x  ->  ``50`` panel slots.

Mirror mode (``--mirror-mode``, default ``rotate`` = the S):

* ``rotate`` — the two arms share one tab and merge into a single simple outline,
  so each panel is ONE prism / ONE cut file;
* ``reflect`` / ``perp`` — the arms overlap, so each panel is TWO prisms / two cut
  files (the STL is intentionally many bodies; see the repo notes).

Outputs (into ./output/golden_spiral/sculpture_stl/):

    golden_spiral.stl          — solid mesh (many prisms)
    layers/layer_XXX_*.svg     — one CNC cut outline per body (mm)
    layers/layer_XXX_*.dxf     — same, as DXF
    golden_spiral.png          — optional matplotlib preview (--preview)

Run it:
    uv run python scripts/golden_spiral/sculpture.py
    uv run python scripts/golden_spiral/sculpture.py --q 300 --preview
    uv run python scripts/golden_spiral/sculpture.py --mirror-mode reflect
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# Make both `sculpture` (repo root) and the `golden_spiral` package importable.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(_SCRIPTS)
for _p in (_REPO_ROOT, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sculpture import (  # noqa: E402
    build_layers_from_outlines,
    build_mesh,
    get_logger,
    profile_is_simple,
    write_binary_stl,
    write_layer_outlines,
)
from golden_spiral import mirror, spiral  # noqa: E402

log = get_logger("sculpture.golden_spiral")

# --------------------------------------------------------------------------- #
# Parameters  (lengths in METRES; exported in millimetres)
# --------------------------------------------------------------------------- #
MM = 0.001

# Master size: the spiral's constant arc length P.
P_LENGTH = 1.2                          # m

# Stacking axis (x): 18 mm ply + 18 mm gap, 1.8 m total.
LAYER_THICKNESS = 18 * MM
SLICE_GAP = 18 * MM
SLICE_PITCH = LAYER_THICKNESS + SLICE_GAP   # 36 mm centre-to-centre
X_TOTAL = 1.8                           # m  (envelope along x)

# Band shape (physical mm; independent of P — a plywood strip width is real).
W_MIN = 6 * MM                          # band width at the coiled end (p = 0)
W_MAX = 19 * MM                         # band width at the straight end (p = 1)
L_TAB = 46 * MM                         # hardware-tab length
TIP_FILLET = 3 * MM                     # rounding of the blunt theta=0 cap

BETA = 1.5                              # inner-first unravel strength
DEFAULT_Q = 200                         # spiral samples per edge (coarseness)
DEFAULT_MODE = "rotate"

OUTPUT_ROOT = os.path.join(_REPO_ROOT, "output", "golden_spiral", "sculpture_stl")


def build(q: int, mode: str, p_length: float, x_total: float):
    """Build the layers and mesh; returns (layers, mesh, info)."""
    scale = spiral.scale_for_length(p_length)        # r0 giving arc length P
    anchor = spiral.spiral_point(spiral.THETA_MAX, scale)   # fixed y,z registration
    n_slots = max(int(round(x_total / SLICE_PITCH)), 1)
    seq = mirror.fold_sequence(n_slots)              # (p, fold) per slot

    surf_kw = dict(w_min=W_MIN, w_max=W_MAX, l_tab=L_TAB, tip_fillet=TIP_FILLET)
    non_simple = []                                  # (slot, p) with self-overlap

    def outline_for_x(index: int, x_center: float):
        p, fold = seq[index]
        bodies = mirror.panel_outlines(
            p, fold=fold, mode=mode, beta=BETA, n=q, r0=scale, **surf_kw,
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
        x_start=0.0,
        pitch=SLICE_PITCH,
        thickness=LAYER_THICKNESS,
        n_layers=n_slots,
        outline_for_x=outline_for_x,
    )
    mesh = build_mesh(layers)
    info = {
        "scale": scale, "n_slots": n_slots, "seq": seq,
        "non_simple": non_simple, "bodies_per_slot": len(layers) / n_slots,
    }
    return layers, mesh, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the golden_spiral sculpture.")
    parser.add_argument("--q", type=int, default=DEFAULT_Q,
                        help=f"spiral samples per edge (coarseness; default {DEFAULT_Q})")
    parser.add_argument("--mirror-mode", choices=("rotate", "reflect", "perp"),
                        default=DEFAULT_MODE,
                        help=f"second-arm mirror (default {DEFAULT_MODE} = the S)")
    parser.add_argument("--P", type=float, default=P_LENGTH,
                        help=f"spiral arc length P in metres (default {P_LENGTH})")
    parser.add_argument("--x-total", type=float, default=X_TOTAL,
                        help=f"total length along x in metres (default {X_TOTAL})")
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
    layers, mesh, info = build(args.q, args.mirror_mode, args.P, args.x_total)
    t_build = time.perf_counter() - t0

    if info["non_simple"]:
        worst = ", ".join(f"slot {s} (p={p:.2f})" for s, p in info["non_simple"][:6])
        more = "" if len(info["non_simple"]) <= 6 else f" (+{len(info['non_simple']) - 6} more)"
        print(f"WARNING: {len(info['non_simple'])} outline(s) self-intersect — a band "
              f"overlaps a neighbouring coil; reduce W_MIN or P: {worst}{more}")

    os.makedirs(args.outdir, exist_ok=True)
    stl_path = os.path.join(args.outdir, "golden_spiral.stl")
    write_binary_stl(mesh, stl_path)

    layer_dir = os.path.join(args.outdir, "layers")
    outlines = write_layer_outlines(
        layers, layer_dir, svg=not args.no_svg, dxf=not args.no_dxf,
    )
    t_total = time.perf_counter() - t0

    seq = info["seq"]
    (minx, miny, minz), (maxx, maxy, maxz) = mesh.bounds()
    print("golden_spiral sculpture")
    print(f"  mirror mode         : {args.mirror_mode}")
    print(f"  spiral length P     : {args.P:.3f} m  (r0 = {info['scale'] * 1000:.3f} mm)")
    print(f"  panel slots         : {info['n_slots']}  "
          f"(thickness {LAYER_THICKNESS * 1000:.0f} mm, gap {SLICE_GAP * 1000:.0f} mm, "
          f"pitch {SLICE_PITCH * 1000:.0f} mm)")
    print(f"  bodies / prisms     : {len(layers)}  ({info['bodies_per_slot']:.0f} per slot)")
    print(f"  p sweep             : {seq[0][0]:.2f} -> {max(p for p, _ in seq):.2f} -> "
          f"{seq[-1][0]:.2f}  (fold flips at the midpoint)")
    print(f"  band width          : {W_MIN * 1000:.0f} -> {W_MAX * 1000:.0f} mm")
    print(f"  coarseness q        : {args.q} samples/edge")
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
        png_path = os.path.join(args.outdir, "golden_spiral.png")
        preview_mesh(mesh, png_path=png_path, show=args.show)
        print(f"  preview PNG         : {png_path}")


if __name__ == "__main__":
    main()
