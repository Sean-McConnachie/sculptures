#!/usr/bin/env python3
"""golden_spiral, phase 3 — plot the *sculpture* shape (still plots only).

Phase 2 gave a single lopsided band (see ``plot_explore.py`` / ``surface.py``).
This script takes on the shape of the actual structure, which is two mirrorings:

  Step 1 — mirror the band off its hardware tab into a balanced two-arm figure.
           The default ``rotate`` mode (180° about the tab centroid) reads as a
           *partially-completed "S"*: two same-handed spirals sharing one central
           tab, coiled at low p and straightening to a single bar at p = 1.

  Step 2 — the fold: up the stacking axis p sweeps 0 → 1 → 0 (unravel to the
           straight sheet, then re-ravel), with the returning half folded to the
           opposite side.  The finished stack is symmetric.

Reuses ``spiral`` / ``surface`` unchanged; the mirroring/fold live in
``mirror.py``.  Everything is still in spiral units (real mm come at the mesh
stage).

Figures written to ``output/golden_spiral/sculpture/``:

    panel.png            the two-arm "S" panel at one p (filled, tab + pivot)
    mirror_modes.png     rotate vs reflect vs perp at one p (confirm the S)
    fold_sequence.png    one panel per stack step, p: 0→1→0 with the fold flip
    stack_overlay.png    every panel outline overlaid, coloured up the stack

Run it:
    uv run python scripts/golden_spiral/plot_sculpture.py
    uv run python scripts/golden_spiral/plot_sculpture.py --p 0.35 --panels 11 --show
    uv run python scripts/golden_spiral/plot_sculpture.py --mirror-mode reflect
"""
from __future__ import annotations

import argparse
import math
import os
import sys

# Make both `sculpture` (repo root) and the `golden_spiral` package importable
# when this file is run directly.
_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
_REPO_ROOT = os.path.dirname(_SCRIPTS)
for _p in (_REPO_ROOT, _SCRIPTS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sculpture.progress import get_logger          # noqa: E402
from golden_spiral import mirror, surface           # noqa: E402

log = get_logger("sculpture.golden_spiral")

DEFAULT_BETA = 1.5
DEFAULT_PANEL_P = 0.35          # a nice partial "S" for the single-panel figure
DEFAULT_PANELS = 9
MIRROR_MODES = ("rotate", "reflect", "perp")
OUTPUT_ROOT = os.path.join(_REPO_ROOT, "output", "golden_spiral", "sculpture")

_ARM_FILL = "#1f77b4"
_ARM_EDGE = "#12507f"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _xy(points):
    """Split a list of (x, y) tuples into ([x...], [y...]) for matplotlib."""
    return [q[0] for q in points], [q[1] for q in points]


def _save(fig, outdir, name, dpi, show):
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    log.info("wrote %s", path)
    if not show:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return path


def _shared_limits(curves, pad_frac=0.04):
    allx = [q[0] for pts in curves for q in pts]
    ally = [q[1] for pts in curves for q in pts]
    pad = pad_frac * max(max(allx) - min(allx), max(ally) - min(ally))
    return (min(allx) - pad, max(allx) + pad), (min(ally) - pad, max(ally) + pad)


def _draw_panel(ax, panel, fill=_ARM_FILL, edge=_ARM_EDGE, lw=1.1, alpha=0.30):
    """Fill both arms (they merge at the shared tab) and outline them."""
    for arm in ("arm_a", "arm_b"):
        x, y = _xy(panel[arm])
        ax.fill(x, y, color=fill, alpha=alpha, lw=0)
        ax.plot(x, y, color=edge, lw=lw)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_panel(plt, p, mode, beta, n, r0, sp):
    """The two-arm panel at a single p: filled arms, edges, shared tab, pivot."""
    surf = surface.build_surface(p, beta=beta, n=n, r0=r0, **sp)
    panel = mirror.build_panel(surf, mode)

    fig, ax = plt.subplots(figsize=(11, 8))
    _draw_panel(ax, panel, alpha=0.28, lw=1.3)

    # Edges, styled: original arm solid, mirrored arm dashed (same colours).
    ax.plot(*_xy(panel["inner_a"]), color="#1f77b4", lw=1.6, label="inner edge")
    ax.plot(*_xy(panel["outer_a"]), color="#ff7f0e", lw=1.6, label="outer edge (offset w)")
    ax.plot(*_xy(panel["inner_b"]), color="#1f77b4", lw=1.2, ls="--")
    ax.plot(*_xy(panel["outer_b"]), color="#ff7f0e", lw=1.2, ls="--")

    tab = surf["tab"] + [surf["tab"][0]]
    ax.plot(*_xy(tab), color="#2ca02c", lw=1.8, label="shared central tab")
    px, py = panel["pivot"]
    ax.plot([px], [py], "kx", ms=9, mew=2, label="mirror pivot (tab centroid)")

    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"Two-arm sculpture panel — mode={mode}, p={p:.2f}  "
                 f"(w = {surf['w']:.2f}, β = {beta:g})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left", fontsize=8)
    return fig


def fig_mirror_modes(plt, p, beta, n, r0, sp):
    """rotate vs reflect vs perp at one p, so the 'S' choice is easy to confirm."""
    surf = surface.build_surface(p, beta=beta, n=n, r0=r0, **sp)
    panels = {m: mirror.build_panel(surf, m) for m in MIRROR_MODES}
    xlim, ylim = _shared_limits([pl["arm_a"] + pl["arm_b"] for pl in panels.values()])
    notes = {"rotate": "180° about tab — S / same handedness  (default)",
             "reflect": "mirror across tab axis — butterfly / opposite",
             "perp": "mirror perp. to tab axis"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    for ax, mode in zip(axes, MIRROR_MODES):
        _draw_panel(ax, panels[mode])
        px, py = panels[mode]["pivot"]
        ax.plot([px], [py], "kx", ms=8, mew=2)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.set_title(f"{mode}\n{notes[mode]}", fontsize=10)
    fig.suptitle(f"Mirror modes at p = {p:.2f} — 'rotate' is the partial S",
                 y=1.02, fontsize=13)
    fig.tight_layout()
    return fig


def fig_fold_sequence(plt, panels_n, mode, beta, n, r0, sp):
    """One panel per stack step: p sweeps 0→1→0 with the fold flipping halfway."""
    seq = mirror.fold_sequence(panels_n)
    panels = [mirror.build_stack_panel(p, fold=f, mode=mode, beta=beta, n=n, r0=r0, **sp)
              for (p, f) in seq]
    xlim, ylim = _shared_limits([pl["arm_a"] + pl["arm_b"] for pl in panels])

    cols = min(len(panels), 5)
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.6 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax, panel, (p, f) in zip(axes, panels, seq):
        _draw_panel(ax, panel, lw=0.9)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        leg = "up ↑" if f > 0 else "down ↓"
        ax.set_title(f"p = {p:.2f}   fold {leg}", fontsize=9)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Fold sweep up the stack: p 0→1→0, returning half folded opposite "
                 f"(mode={mode}, β={beta:g})", y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


def fig_stack_overlay(plt, panels_n, mode, beta, n, r0, sp):
    """Every panel outline overlaid, coloured by position up the stack."""
    seq = mirror.fold_sequence(panels_n)
    panels = [mirror.build_stack_panel(p, fold=f, mode=mode, beta=beta, n=n, r0=r0, **sp)
              for (p, f) in seq]
    xlim, ylim = _shared_limits([pl["arm_a"] + pl["arm_b"] for pl in panels])

    fig, ax = plt.subplots(figsize=(11, 9))
    cmap = plt.get_cmap("viridis")
    for i, panel in enumerate(panels):
        color = cmap(i / max(len(panels) - 1, 1))
        for arm in ("arm_a", "arm_b"):
            ax.plot(*_xy(panel[arm]), color=color, lw=1.0, alpha=0.85)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, len(panels) - 1))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("panel index up the stacking axis")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"All {len(panels)} panel outlines overlaid (mode={mode}, β={beta:g})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the golden-spiral sculpture shape.")
    parser.add_argument("--p", type=float, default=DEFAULT_PANEL_P,
                        help=f"p for the single-panel figures (default {DEFAULT_PANEL_P})")
    parser.add_argument("--panels", type=int, default=DEFAULT_PANELS,
                        help=f"panels up the stack for the fold sweep (default {DEFAULT_PANELS})")
    parser.add_argument("--mirror-mode", choices=MIRROR_MODES, default="rotate",
                        help="step-1 mirror geometry (default rotate = the partial S)")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA,
                        help=f"inner-first strength (0 = uniform; default {DEFAULT_BETA})")
    parser.add_argument("--n", type=int, default=800,
                        help="samples along each edge (default 800)")
    parser.add_argument("--r0", type=float, default=1.0,
                        help="spiral scale r(0) (default 1.0; real mm comes later)")
    parser.add_argument("--outdir", default=OUTPUT_ROOT, help="output directory")
    parser.add_argument("--dpi", type=int, default=140, help="PNG resolution")
    parser.add_argument("--show", action="store_true", help="open interactive windows")
    # Surface (phase 2) parameters — passed straight through to build_surface.
    parser.add_argument("--w-min", type=float, default=0.8,
                        help="band width at p=0 (dense/coiled end; default 0.8)")
    parser.add_argument("--w-max", type=float, default=2.5,
                        help="band width at p=1 (straight end; default 2.5)")
    parser.add_argument("--l-tab", type=float, default=6.0,
                        help="length of the hardware tab (default 6.0)")
    parser.add_argument("--tip-fillet", type=float, default=0.4,
                        help="arc length of the θ=0 tip fillet (default 0.4)")
    args = parser.parse_args()

    p = min(max(args.p, 0.0), 1.0)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.outdir, exist_ok=True)
    sp = {"w_min": args.w_min, "w_max": args.w_max,
          "l_tab": args.l_tab, "tip_fillet": args.tip_fillet}
    log.info("sculpture: mode=%s, panels=%d, β=%g, width %g→%g, tab %g, tip_fillet %g",
             args.mirror_mode, args.panels, args.beta,
             args.w_min, args.w_max, args.l_tab, args.tip_fillet)

    seq = mirror.fold_sequence(args.panels)
    log.info("fold sweep (p, fold) up the stack:")
    for i, (pp, ff) in enumerate(seq):
        log.info("  panel %2d:  p=%.3f  fold=%+d", i, pp, ff)

    fig_panel(plt, p, args.mirror_mode, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "panel.png", args.dpi, args.show)

    fig_mirror_modes(plt, p, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "mirror_modes.png", args.dpi, args.show)

    fig_fold_sequence(plt, args.panels, args.mirror_mode, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "fold_sequence.png", args.dpi, args.show)

    fig_stack_overlay(plt, args.panels, args.mirror_mode, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "stack_overlay.png", args.dpi, args.show)

    print(f"golden_spiral sculpture plots -> {args.outdir}/")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
