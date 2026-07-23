#!/usr/bin/env python3
"""golden_spiral, phase 1 — explore the unraveling maths with plots only.

This script renders diagnostic figures (no STL / mesh yet) so we can eyeball the
model and confirm the numbers before turning it into a sculpture.  See
``spiral.py`` for the maths.

Figures written to ``output/golden_spiral/plots/``:

    base_spiral.png            the plain golden spiral, 0 -> 4*pi, with the
                               arc-length split points marked
    unravel_family.png         several p overlaid, straight vs spiral coloured,
                               plus the involute traced by the free tips
    unravel_small_multiples.png one panel per p, each annotated with its
                               numerically measured length vs P
    diagnostics.png            theta_star(p) and the straight/spiral length split

Run it:
    uv run python scripts/golden_spiral/plot_explore.py
    uv run python scripts/golden_spiral/plot_explore.py --p 0 .5 1 --show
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
from golden_spiral import spiral                     # noqa: E402

log = get_logger("sculpture.golden_spiral")

DEFAULT_P_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
OUTPUT_ROOT = os.path.join(_REPO_ROOT, "output", "golden_spiral", "plots")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _xy(points):
    """Split a list of (x, y) tuples into ([x...], [y...]) for matplotlib."""
    return [p[0] for p in points], [p[1] for p in points]


def _save(fig, outdir, name, dpi, show):
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    log.info("wrote %s", path)
    if not show:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_base_spiral(plt, n, r0):
    """The plain golden spiral with the p = 1/4, 1/2, 3/4 split points marked."""
    fig, ax = plt.subplots(figsize=(7, 7))
    xs, ys = _xy(spiral.spiral_polyline(n, r0=r0))
    ax.plot(xs, ys, color="#1f77b4", lw=2, label="golden spiral, 0 → 4π")

    for p in (0.25, 0.5, 0.75):
        th = spiral.theta_star(p)
        d = spiral.spiral_point(th, r0)
        ax.plot([d[0]], [d[1]], "o", color="#d62728", ms=7)
        # Place the label below markers in the upper half (clear of the title).
        below = d[1] > 0
        ax.annotate(f"s = {p:.2f}·P", d, textcoords="offset points",
                    xytext=(8, -12 if below else 6),
                    va="top" if below else "bottom",
                    fontsize=9, color="#d62728")

    ax.plot([0], [0], "k+", ms=10)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"Golden spiral (P ≈ {spiral.total_length(r0):.2f} at r0={r0:g})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper left")
    return fig


def fig_unravel_family(plt, p_values, n, r0):
    """Overlay the unraveling curves; colour straight vs spiral; show the involute."""
    fig, ax = plt.subplots(figsize=(9, 9))
    cmap = plt.get_cmap("viridis")
    anchor = spiral.spiral_point(spiral.THETA_MAX, r0)

    for i, p in enumerate(p_values):
        color = cmap(i / max(len(p_values) - 1, 1))
        straight, sp = spiral.unravel_parts(p, n_spiral=n, r0=r0)
        sx, sy = _xy(sp)
        ax.plot(sx, sy, color=color, lw=2, label=f"p = {p:.2f}")
        if straight:
            tx, ty = _xy(straight)
            ax.plot(tx, ty, color=color, lw=1.6, ls="--")
            ax.plot([straight[0][0]], [straight[0][1]], "o", color=color, ms=5)

    # Involute: locus of the free tips as p sweeps 0 -> 1.
    tips = [spiral.free_tip(p, r0) for p in
            [j / 200 for j in range(201)]]
    ix, iy = _xy(tips)
    ax.plot(ix, iy, color="0.5", lw=1, ls=":", label="free-tip involute")

    ax.plot([anchor[0]], [anchor[1]], "k*", ms=14, label="anchor S(4π)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title("Unraveling family — solid = spiral part, dashed = straight part")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def fig_small_multiples(plt, p_values, n, r0):
    """One panel per p, each annotated with measured length vs P."""
    P = spiral.total_length(r0)
    cols = 3
    rows = (len(p_values) + cols - 1) // cols

    # Shared limits so every panel is the same size and directly comparable —
    # you watch the same-length wire straighten in a fixed frame.
    curves = {p: spiral.unravel_parts(p, n_spiral=n, r0=r0) for p in p_values}
    allx = [q[0] for st, sp in curves.values() for q in (*st, *sp)]
    ally = [q[1] for st, sp in curves.values() for q in (*st, *sp)]
    pad = 0.05 * max(max(allx) - min(allx), max(ally) - min(ally))
    xlim = (min(allx) - pad, max(allx) + pad)
    ylim = (min(ally) - pad, max(ally) + pad)

    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.6 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax, p in zip(axes, p_values):
        straight, sp = curves[p]
        sx, sy = _xy(sp)
        ax.plot(sx, sy, color="#1f77b4", lw=2)
        if straight:
            tx, ty = _xy(straight)
            ax.plot(tx, ty, color="#ff7f0e", lw=2)
            ax.plot([straight[0][0]], [straight[0][1]], "o", color="#ff7f0e", ms=5)

        measured = spiral.polyline_length(spiral.unravel_curve(p, n_spiral=n, r0=r0))
        th = spiral.theta_star(p)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.set_title(
            f"p = {p:.2f}   θ* = {th / math.pi:.2f}π\n"
            f"L = {measured:.3f}   (P = {P:.3f})",
            fontsize=9,
        )

    for ax in axes[len(p_values):]:
        ax.axis("off")
    fig.suptitle("Length is conserved: L ≈ P for every p", y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


def fig_diagnostics(plt, n, r0):
    """theta_star(p) and the straight/spiral length split vs p."""
    P = spiral.total_length(r0)
    ps = [j / n for j in range(n + 1)]
    ths = [spiral.theta_star(p) / math.pi for p in ps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ps, ths, color="#9467bd", lw=2)
    ax1.set_title("Detachment angle θ*(p)")
    ax1.set_xlabel("p")
    ax1.set_ylabel("θ*  (multiples of π)")
    ax1.grid(True, alpha=0.3)

    ax2.plot(ps, [p * P for p in ps], color="#ff7f0e", lw=2, label="straight = p·P")
    ax2.plot(ps, [(1 - p) * P for p in ps], color="#1f77b4", lw=2,
             label="spiral = (1−p)·P")
    ax2.axhline(P, color="0.4", ls="--", lw=1, label="total = P")
    ax2.set_title("Arc-length split (sums to P)")
    ax2.set_xlabel("p")
    ax2.set_ylabel("arc length")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the golden-spiral unraveling maths.")
    parser.add_argument("--p", type=float, nargs="+", default=DEFAULT_P_VALUES,
                        metavar="P", help="p values to draw (0..1)")
    parser.add_argument("--n", type=int, default=600,
                        help="samples along the spiral per curve (default 600)")
    parser.add_argument("--r0", type=float, default=1.0,
                        help="spiral scale r(0) (default 1.0; real mm comes later)")
    parser.add_argument("--outdir", default=OUTPUT_ROOT, help="output directory")
    parser.add_argument("--dpi", type=int, default=140, help="PNG resolution")
    parser.add_argument("--show", action="store_true", help="open interactive windows")
    args = parser.parse_args()

    p_values = [min(max(p, 0.0), 1.0) for p in args.p]

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.outdir, exist_ok=True)
    P = spiral.total_length(args.r0)
    log.info("golden spiral: K=%.6f, P=%.4f (r0=%g), growth e^{4πK}=%.2f×",
             spiral.K, P, args.r0, math.exp(spiral.K * spiral.THETA_MAX))

    # A quick numeric length audit to the log — the point of this phase.
    log.info("length audit (measured vs P):")
    for p in p_values:
        measured = spiral.polyline_length(spiral.unravel_curve(p, n_spiral=args.n, r0=args.r0))
        log.info("  p=%.2f  θ*=%.3fπ  L=%.4f  (Δ=%+.2e)",
                 p, spiral.theta_star(p) / math.pi, measured, measured - P)

    fig_base_spiral(plt, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "base_spiral.png", args.dpi, args.show)

    fig_unravel_family(plt, p_values, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "unravel_family.png", args.dpi, args.show)

    fig_small_multiples(plt, p_values, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "unravel_small_multiples.png", args.dpi, args.show)

    fig_diagnostics(plt, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "diagnostics.png", args.dpi, args.show)

    print(f"golden_spiral plots -> {args.outdir}/")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
