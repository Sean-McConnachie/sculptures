#!/usr/bin/env python3
"""golden_spiral, phase 1 — explore the unraveling maths with plots only.

This script renders diagnostic figures (no STL / mesh yet) so we can eyeball the
model and confirm the numbers before turning it into a sculpture.  See
``spiral.py`` for the maths.

The curve family is the smooth *curvature-homotopy* unravel (v2): the golden
spiral's curvature ``kappa_0(s)`` is scaled by a position-dependent retention
factor ``(1-p)**(1 + beta*(1-s/P))`` that only reaches zero at ``p = 1`` — so the
curve stays curved everywhere until it is fully straight.  ``--beta`` sets how
strongly the inner end leads the unravel (0 = uniform).  The original tangent
model (v1) is kept for the side-by-side comparison figure.

Figures written to ``output/golden_spiral/plots/``:

    base_spiral.png            the plain golden spiral, 0 -> 4*pi
    unravel_family.png         several p overlaid, plus the free-tip locus
    unravel_small_multiples.png one panel per p, annotated with measured length
    curvature_profiles.png     kappa_p(s) relaxing toward 0 as p -> 1
    compare_v1_v2.png          v1 tangent (kink) vs v2 smooth unravel
    diagnostics.png            total turning and curvature retention vs p

Run it:
    uv run python scripts/golden_spiral/plot_explore.py
    uv run python scripts/golden_spiral/plot_explore.py --beta 2.5 --p 0 .5 1 --show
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
from golden_spiral import spiral, surface            # noqa: E402

log = get_logger("sculpture.golden_spiral")

DEFAULT_P_VALUES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
DEFAULT_BETA = 1.5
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


def _shared_limits(curves, pad_frac=0.05):
    allx = [q[0] for pts in curves for q in pts]
    ally = [q[1] for pts in curves for q in pts]
    pad = pad_frac * max(max(allx) - min(allx), max(ally) - min(ally))
    return (min(allx) - pad, max(allx) + pad), (min(ally) - pad, max(ally) + pad)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #

def fig_base_spiral(plt, n, r0):
    """The plain golden spiral with the s = 1/4, 1/2, 3/4 · P points marked."""
    fig, ax = plt.subplots(figsize=(7, 7))
    xs, ys = _xy(spiral.spiral_polyline(n, r0=r0))
    ax.plot(xs, ys, color="#1f77b4", lw=2, label="golden spiral, 0 → 4π")

    for p in (0.25, 0.5, 0.75):
        d = spiral.spiral_point(spiral.theta_star(p), r0)
        ax.plot([d[0]], [d[1]], "o", color="#d62728", ms=7)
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


def fig_unravel_family(plt, p_values, beta, n, r0):
    """Overlay the smooth unravel for several p, plus the free-tip locus."""
    fig, ax = plt.subplots(figsize=(9, 9))
    cmap = plt.get_cmap("viridis")
    anchor = spiral.spiral_point(spiral.THETA_MAX, r0)

    for i, p in enumerate(p_values):
        color = cmap(i / max(len(p_values) - 1, 1))
        x, y = _xy(spiral.smooth_unravel_curve(p, beta=beta, n=n, r0=r0))
        ax.plot(x, y, color=color, lw=2, label=f"p = {p:.2f}")
        ax.plot([x[0]], [y[0]], "o", color=color, ms=5)

    tips = [spiral.smooth_free_tip(j / 120, beta=beta, n=n, r0=r0)
            for j in range(121)]
    tx, ty = _xy(tips)
    ax.plot(tx, ty, color="0.5", lw=1, ls=":", label="free-tip locus")

    ax.plot([anchor[0]], [anchor[1]], "k*", ms=14, label="anchor S(4π)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.25)
    ax.set_title(f"Smooth unravel family (β = {beta:g}) — curved everywhere until p = 1")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="lower right", fontsize=8)
    return fig


def fig_small_multiples(plt, p_values, beta, n, r0):
    """One panel per p in a shared frame, annotated with measured length vs P."""
    P = spiral.total_length(r0)
    cols = 3
    rows = (len(p_values) + cols - 1) // cols

    curves = {p: spiral.smooth_unravel_curve(p, beta=beta, n=n, r0=r0) for p in p_values}
    xlim, ylim = _shared_limits(curves.values())

    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.6 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]

    for ax, p in zip(axes, p_values):
        x, y = _xy(curves[p])
        ax.plot(x, y, color="#1f77b4", lw=2)
        ax.plot([x[0]], [y[0]], "o", color="#ff7f0e", ms=5)
        measured = spiral.polyline_length(curves[p])
        turning = spiral.total_turning(p, beta=beta, n=n, r0=r0) / math.pi
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.2)
        ax.set_title(
            f"p = {p:.2f}   turning = {turning:.2f}π\n"
            f"L = {measured:.3f}   (P = {P:.3f})",
            fontsize=9,
        )

    for ax in axes[len(p_values):]:
        ax.axis("off")
    fig.suptitle(f"Length is conserved: L ≈ P for every p (β = {beta:g})",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


def fig_curvature_profiles(plt, p_values, beta, n, r0):
    """kappa_p(s) vs normalised arc length — the relaxation, made explicit."""
    P = spiral.total_length(r0)
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("viridis")

    # Log scale: kappa_0 spans ~0.95 (inner tip) down to ~0.02 (anchor), and each
    # p shifts the whole profile down multiplicatively.  p = 1 is kappa == 0 (the
    # floor), so it can't be drawn on a log axis — noted in the title instead.
    for i, p in enumerate(p_values):
        color = cmap(i / max(len(p_values) - 1, 1))
        ss, ks = spiral.curvature_profile(p, beta=beta, n=n, r0=r0)
        if max(ks) <= 0.0:
            continue
        us = [s / P for s in ss]
        ax.semilogy(us, ks, color=color, lw=2, label=f"p = {p:.2f}")

    ax.set_title(f"Curvature κ_p(s) relaxes toward 0 as p → 1 (β = {beta:g})\n"
                 "κ > 0 everywhere for p < 1 (no straight segment / kink); p = 1 is κ ≡ 0")
    ax.set_xlabel("u = s / P   (0 = free inner tip, 1 = anchor)")
    ax.set_ylabel("curvature κ  (log scale)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    return fig


def fig_compare_v1_v2(plt, beta, n, r0, p_demo=(0.35, 0.7)):
    """Side by side: v1 tangent (kink) vs v2 smooth unravel, at a couple of p."""
    fig, axes = plt.subplots(1, len(p_demo), figsize=(6.2 * len(p_demo), 6.2))
    axes = axes if hasattr(axes, "__len__") else [axes]

    for ax, p in zip(axes, p_demo):
        straight, sp = spiral.unravel_parts(p, n_spiral=n, r0=r0)
        if straight:
            sx, sy = _xy(straight)
            ax.plot(sx, sy, color="0.55", lw=2, ls="--", label="v1 straight (kink)")
        vx, vy = _xy(sp)
        ax.plot(vx, vy, color="0.55", lw=2, label="v1 spiral part")

        cx, cy = _xy(spiral.smooth_unravel_curve(p, beta=beta, n=n, r0=r0))
        ax.plot(cx, cy, color="#d62728", lw=2.2, label="v2 smooth unravel")
        ax.plot([cx[0]], [cy[0]], "o", color="#d62728", ms=5)

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"p = {p:.2f}")
        ax.legend(fontsize=8, loc="best")

    fig.suptitle(f"v1 tangent extension vs v2 smooth unravel (β = {beta:g})",
                 y=1.02, fontsize=12)
    fig.tight_layout()
    return fig


def fig_diagnostics(plt, beta, n, r0):
    """Total turning and curvature retention vs p."""
    ps = [j / n for j in range(n + 1)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    turning = [spiral.total_turning(p, beta=beta, n=200, r0=r0) / math.pi for p in ps]
    ax1.plot(ps, turning, color="#9467bd", lw=2, label=f"β = {beta:g}")
    ax1.plot(ps, [4.0 * (1 - p) for p in ps], color="0.6", lw=1.5, ls="--",
             label="uniform β = 0  (4π·(1−p))")
    ax1.set_title("Total turning ∫κ_p ds")
    ax1.set_xlabel("p")
    ax1.set_ylabel("turning (multiples of π)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(ps, [spiral.retention(0.0, p, beta) for p in ps], color="#ff7f0e",
             lw=2, label="inner tip  (u = 0)")
    ax2.plot(ps, [spiral.retention(0.5, p, beta) for p in ps], color="#2ca02c",
             lw=2, label="middle  (u = 0.5)")
    ax2.plot(ps, [spiral.retention(1.0, p, beta) for p in ps], color="#1f77b4",
             lw=2, label="anchor  (u = 1)")
    ax2.set_title("Curvature retention (1−p)^(1+β(1−u))")
    ax2.set_xlabel("p")
    ax2.set_ylabel("fraction of κ₀ retained")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    return fig


def fig_surface_p0(plt, beta, n, r0, sp):
    """The p = 0 surface: filled band, inner/outer edges, tab, and a tip-fillet zoom."""
    s = surface.build_surface(0.0, beta=beta, n=n, r0=r0, **sp)
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(14, 7),
                                  gridspec_kw={"width_ratios": [2, 1]})

    ox, oy = _xy(s["outline"])
    ax.fill(ox, oy, color="#1f77b4", alpha=0.18, lw=0)
    ix, iy = _xy(s["inner"]); ax.plot(ix, iy, color="#1f77b4", lw=1.8, label="inner edge")
    oex, oey = _xy(s["outer"]); ax.plot(oex, oey, color="#ff7f0e", lw=1.8, label="outer edge (offset w)")
    tx, ty = _xy(s["tab"] + [s["tab"][0]]); ax.plot(tx, ty, color="#2ca02c", lw=1.5, ls="--", label="hardware tab")
    ax.plot([s["inner"][0][0]], [s["inner"][0][1]], "k.", ms=8)
    ax.set_aspect("equal"); ax.grid(True, alpha=0.25)
    ax.set_title(f"p = 0 surface  (w = {s['w']:.2f}, β = {beta:g})")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(loc="upper left", fontsize=8)

    # Zoom on the θ=0 tip fillet.
    tip = s["inner"][0]
    r = 3.0 * max(s["w"], 1.0)
    axz.fill(ox, oy, color="#1f77b4", alpha=0.18, lw=0)
    axz.plot(ix, iy, color="#1f77b4", lw=1.8)
    axz.plot(oex, oey, color="#ff7f0e", lw=1.8)
    axz.plot([tip[0]], [tip[1]], "k.", ms=8)
    axz.set_xlim(tip[0] - r, tip[0] + r)
    axz.set_ylim(tip[1] - r, tip[1] + r)
    axz.set_aspect("equal"); axz.grid(True, alpha=0.25)
    axz.set_title(f"tip fillet zoom (tip_fillet = {sp['tip_fillet']:g})")
    return fig


def fig_surface_multiples(plt, p_values, beta, n, r0, sp):
    """Surface outline across p, filled, in a shared frame."""
    cols = 3
    rows = (len(p_values) + cols - 1) // cols
    surfs = {p: surface.build_surface(p, beta=beta, n=n, r0=r0, **sp) for p in p_values}
    xlim, ylim = _shared_limits([s["outline"] for s in surfs.values()])

    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 4.6 * rows))
    axes = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax, p in zip(axes, p_values):
        s = surfs[p]
        ox, oy = _xy(s["outline"])
        ax.fill(ox, oy, color="#1f77b4", alpha=0.30, lw=0)
        ax.plot(ox, oy, color="#1f77b4", lw=1.0)
        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_aspect("equal"); ax.grid(True, alpha=0.2)
        ax.set_title(f"p = {p:.2f}   w = {s['w']:.2f}", fontsize=9)
    for ax in axes[len(p_values):]:
        ax.axis("off")
    fig.suptitle(f"Unraveling surface (w: {sp['w_min']:g} → {sp['w_max']:g}, β = {beta:g})",
                 y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Plot the golden-spiral unraveling maths.")
    parser.add_argument("--p", type=float, nargs="+", default=DEFAULT_P_VALUES,
                        metavar="P", help="p values to draw (0..1)")
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA,
                        help=f"inner-first strength (0 = uniform; default {DEFAULT_BETA})")
    parser.add_argument("--n", type=int, default=800,
                        help="samples along each curve (default 800)")
    parser.add_argument("--r0", type=float, default=1.0,
                        help="spiral scale r(0) (default 1.0; real mm comes later)")
    parser.add_argument("--outdir", default=OUTPUT_ROOT, help="output directory")
    parser.add_argument("--dpi", type=int, default=140, help="PNG resolution")
    parser.add_argument("--show", action="store_true", help="open interactive windows")
    # Surface (phase 2) parameters.
    parser.add_argument("--w-min", type=float, default=0.8,
                        help="band width at p=0 (dense/coiled end; default 0.8)")
    parser.add_argument("--w-max", type=float, default=2.5,
                        help="band width at p=1 (straight end; default 2.5)")
    parser.add_argument("--l-tab", type=float, default=6.0,
                        help="length of the hardware tab (default 6.0)")
    parser.add_argument("--tip-fillet", type=float, default=0.4,
                        help="arc length of the θ=0 tip fillet (default 0.4)")
    args = parser.parse_args()

    p_values = [min(max(p, 0.0), 1.0) for p in args.p]

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.outdir, exist_ok=True)
    P = spiral.total_length(args.r0)
    log.info("golden spiral: K=%.6f, P=%.4f (r0=%g), growth e^{4πK}=%.2f×, β=%g",
             spiral.K, P, args.r0, math.exp(spiral.K * spiral.THETA_MAX), args.beta)

    # Numeric length audit — the point of this phase.  Smooth curves must still
    # measure to P for every p (length is conserved by construction).
    log.info("length audit (smooth unravel, measured vs P):")
    for p in p_values:
        pts = spiral.smooth_unravel_curve(p, beta=args.beta, n=args.n, r0=args.r0)
        measured = spiral.polyline_length(pts)
        turning = spiral.total_turning(p, beta=args.beta, n=args.n, r0=args.r0) / math.pi
        log.info("  p=%.2f  turning=%.3fπ  L=%.4f  (Δ=%+.2e)",
                 p, turning, measured, measured - P)

    fig_base_spiral(plt, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "base_spiral.png", args.dpi, args.show)

    fig_unravel_family(plt, p_values, args.beta, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "unravel_family.png", args.dpi, args.show)

    fig_small_multiples(plt, p_values, args.beta, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "unravel_small_multiples.png", args.dpi, args.show)

    fig_curvature_profiles(plt, p_values, args.beta, min(args.n, 400), args.r0)
    _save(plt.gcf(), args.outdir, "curvature_profiles.png", args.dpi, args.show)

    fig_compare_v1_v2(plt, args.beta, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "compare_v1_v2.png", args.dpi, args.show)

    fig_diagnostics(plt, args.beta, args.n, args.r0)
    _save(plt.gcf(), args.outdir, "diagnostics.png", args.dpi, args.show)

    # --- surface (phase 2) ---
    sp = {"w_min": args.w_min, "w_max": args.w_max,
          "l_tab": args.l_tab, "tip_fillet": args.tip_fillet}
    log.info("surface: width %g → %g, tab %g, tip_fillet %g",
             args.w_min, args.w_max, args.l_tab, args.tip_fillet)

    fig_surface_p0(plt, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "surface_p0.png", args.dpi, args.show)

    fig_surface_multiples(plt, p_values, args.beta, args.n, args.r0, sp)
    _save(plt.gcf(), args.outdir, "surface_multiples.png", args.dpi, args.show)

    print(f"golden_spiral plots -> {args.outdir}/")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
