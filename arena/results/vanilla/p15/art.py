"""Cyanotype: Marbles, Thread and Key.

A simulated sun-print.  Seven glass marbles, a cotton thread and a small key lie on
cyanotype-coated watercolour paper under an oblique sun.  The clear marbles are
ray-traced as ball lenses; their focused light over-exposes (bronzes) a spot in the
middle of their own pale shadow.  The milk-glass marble is the control.

Pipeline (2048^2 float, 1x unit = 0.125 mm):
  1. calibrate the sun elevation: trace a unit sphere (n = 1.52) at 42..56 deg and keep
     the angle that puts the least-confusion disc on the paper (it lands on 49 deg);
  2. direct sun past every sphere: exact overlap of the sun disc with each sphere's
     angular disc, so penumbrae are sharp at the contact point and soft at the far end;
  3. light through the clear marbles: ~3.3M rays on one shared grid, nearest-sphere
     hits, vector Snell in and out, Fresnel weights, up to two spheres in a row,
     absorbed by the milk marble, deposited bilinearly on the paper;
  4. thread and key: rasterised at their heights into overlapping bins, shifted along
     the sun by z cot(theta) and blurred by the same sun disc; skylight occlusion from
     their footprints and the projected solid angle (R/L)^3 of each sphere;
  5. E = 0.85 sun + 0.15 sky -> D = 1 - exp(-1.204 E) -> Prussian-blue LUT, bronzing
     at heavy over-exposure, brushed coating with dry-brush ends, cold-press paper.
"""
import math

from statistics import NormalDist

import numpy as np
from PIL import Image, ImageDraw

SS = 2                      # supersampling factor (work at 2048^2)
N_GLASS = 1.52
AZ = math.radians(30.0)     # rays' horizontal direction: 30 deg below +x (image y is down)
SUN_ALPHA = 0.05            # effective angular radius of the sun disc (rad)
SUN_F, SKY_F = 0.85, 0.15
K_RESP = 1.204              # D = 1 - exp(-K E): open paper (E=1) -> D = 0.70

# marbles: contact point (x, y), radius R (1x px), clear?
MARBLES = [
    (277.5, 575.0, 90.0, True),    # A
    (369.2, 465.7, 55.0, True),    # B  (gap to A = 2 sqrt(Ra Rb) + 2, just off A's sun line)
    (177.5, 737.5, 42.5, True),    # C
    (362.5, 790.0, 65.0, False),   # D  milk glass
    (530.0, 575.0, 37.5, True),    # E
    (215.0, 425.0, 47.5, True),    # F
    (502.5, 850.0, 32.5, True),    # G
]
THREAD_PTS = [(165, 335), (232, 228), (330, 196), (430, 205), (500, 262), (497, 345), (440, 378), (388, 330),
              (385, 245), (442, 168), (568, 134), (700, 208), (826, 194), (870, 322), (800, 452), (862, 598),
              (846, 752)]
# arches as (from, to, peak): the spline parameter runs 0..len-1 through the points above
THREAD_ARCH = [(0.55, 2.35, 22.0), (12.0, 13.0, 64.0), (14.0, 15.0, 40.0)]
KEY_TIP = (648.0, 884.0)
KEY_TOWARD = (890.0, 782.0)
COAT = (60, 56, 968, 972)

PAPER = np.array([236, 233, 222], np.float32)
LUT_D = np.array([0.0, 0.35, 0.70, 1.0], np.float32)
LUT_C = np.array([[236, 233, 222], [122, 168, 206], [24, 62, 128], [8, 28, 70]], np.float32)
BRONZE = np.array([44, 32, 20], np.float32)


# --------------------------------------------------------------------------- helpers
def _sl(axis, a, b):
    s = [slice(None), slice(None)]
    s[axis] = slice(a, b)
    return tuple(s)


def _box1d(a, r, axis):
    if r <= 0:
        return a
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = a.shape[axis]
    return ((c[_sl(axis, 2 * r + 1, 2 * r + 1 + n)] - c[_sl(axis, 0, n)]) / (2 * r + 1)).astype(np.float32)


def _gauss1d(a, sigma, axis):
    r = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(a, pad, mode="edge")
    n = a.shape[axis]
    out = np.zeros(a.shape, np.float32)
    for i, kv in enumerate(k):
        out += np.float32(kv) * p[_sl(axis, i, i + n)]
    return out


def gblur(a, sigma):
    a = a.astype(np.float32)
    if sigma < 0.25:
        return a
    if sigma < 2.5:
        return _gauss1d(_gauss1d(a, sigma, 0), sigma, 1)
    n = 3
    wi = math.sqrt(12 * sigma * sigma / n + 1)
    wl = int(wi)
    if wl % 2 == 0:
        wl -= 1
    m = round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4))
    for i in range(n):
        r = ((wl if i < m else wl + 2) - 1) // 2
        a = _box1d(_box1d(a, r, 0), r, 1)
    return a


def vnoise(rng, h, w, sy, sx):
    """Smooth value noise, unit std, correlation lengths sy, sx (px)."""
    gh, gw = int(h / sy) + 4, int(w / sx) + 4
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    img = Image.fromarray(g, "F").resize((int(round(gw * sx)), int(round(gh * sy))), Image.BICUBIC)
    a = np.asarray(img)[:h, :w]
    return (a - a.mean()) / (a.std() + 1e-6)


def lut(x, xs, ys):
    """Piecewise-linear lookup in float32 (np.interp would allocate float64)."""
    out = np.full(x.shape, ys[0], np.float32)
    for k in range(len(xs) - 1):
        span = float(xs[k + 1] - xs[k])
        out += np.float32((ys[k + 1] - ys[k]) / span) * np.clip(x - np.float32(xs[k]), 0, span)
    return out


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# --------------------------------------------------------------------------- optics
def _refract(D, Nn, eta):
    cosi = -(D * Nn).sum(1)
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    cost = np.sqrt(np.maximum(k, 0.0))
    T = eta * D + (eta * cosi - cost)[:, None] * Nn
    return T, cosi, cost, k < 0


def _fresnel(cosi, cost, n1, n2):
    rs = ((n1 * cosi - n2 * cost) / (n1 * cosi + n2 * cost + 1e-12)) ** 2
    rp = ((n1 * cost - n2 * cosi) / (n1 * cost + n2 * cosi + 1e-12)) ** 2
    return 1.0 - 0.5 * (rs + rp)


def _nearest(O, D, C, Rr, skip):
    """Index and distance of the nearest sphere hit along each ray (inf if none)."""
    oc = O[:, None, :] - C[None, :, :]
    b = np.einsum("nmk,nk->nm", oc, D)
    disc = b * b - (np.einsum("nmk,nmk->nm", oc, oc) - (Rr * Rr)[None, :])
    t = -b - np.sqrt(np.maximum(disc, 0.0))
    ok = (disc > 0) & (t > 1e-7) & (np.arange(len(C))[None, :] != skip[:, None])
    t = np.where(ok, t, np.inf)
    j = np.argmin(t, 1)
    return j, t[np.arange(len(O)), j]


def trace(O, D, C, Rr, clear, first, passes=2):
    """Trace rays through spheres, nearest hit first, refracting up to `passes` times.
    `first` is the sphere each ray meets first (rays start just in front of it).  Rays that
    miss it are dropped (direct light is counted analytically).  Returns paper hits, weights."""
    N, M = len(O), len(C)
    O = O.copy()
    D = D.copy()
    w = np.ones(N)
    alive = np.ones(N, bool)
    last = np.full(N, -1)
    act = np.arange(N)                 # rays that may still meet a sphere
    for p in range(passes + 1):
        if len(act) == 0:
            break
        if p == 0:
            Oa, Da = O[act], D[act]
            j = first[act].copy()
            oc = Oa - C[j]
            b = (oc * Da).sum(1)
            disc = b * b - ((oc * oc).sum(1) - Rr[j] ** 2)
            tj = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            tj = np.where(tj > 1e-7, tj, np.inf)
            miss = np.nonzero(~np.isfinite(tj))[0]       # grid margin: may still meet a neighbour
            if len(miss):
                j[miss], tj[miss] = _nearest(O[act[miss]], D[act[miss]], C, Rr, last[act[miss]])
        else:
            j, tj = _nearest(O[act], D[act], C, Rr, last[act])
        h = np.isfinite(tj)
        if p == 0:
            alive[act[~h]] = False
        if p == passes:                # a third sphere in a row: lost (very rare)
            alive[act[h]] = False
            break
        alive[act[h & ~clear[j]]] = False          # the milk-glass marble absorbs
        sel = h & clear[j]
        idx, jj, ts = act[sel], j[sel], tj[sel]
        cc, rr = C[jj], Rr[jj][:, None]
        P = O[idx] + ts[:, None] * D[idx]
        D1, ci, ct, _ = _refract(D[idx], (P - cc) / rr, 1.0 / N_GLASS)
        T1 = _fresnel(ci, ct, 1.0, N_GLASS)
        oc2 = P - cc
        b2 = (oc2 * D1).sum(1)
        c2 = (oc2 * oc2).sum(1) - rr[:, 0] ** 2
        t2 = -b2 + np.sqrt(np.maximum(b2 * b2 - c2, 0.0))
        P2 = P + t2[:, None] * D1
        D2, ci2, ct2, tir = _refract(D1, -(P2 - cc) / rr, N_GLASS)
        T2 = _fresnel(ci2, ct2, N_GLASS, 1.0)
        w[idx] *= T1 * T2 * (~tir)
        O[idx] = P2
        D[idx] = D2 / np.linalg.norm(D2, axis=1)[:, None]
        last[idx] = jj
        act = idx
    keep = alive & (D[:, 2] < -1e-6)
    t = -O[keep, 2] / D[keep, 2]
    P = O[keep] + t[:, None] * D[keep]
    return P[:, 0], P[:, 1], w[keep]


def sun_vector(theta):
    return np.array([math.cos(theta) * math.cos(AZ), math.cos(theta) * math.sin(AZ), -math.sin(theta)])


def perp_basis(d):
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1, d)
    return e1, e2


def calibrate_elevation():
    """For a unit sphere (n=1.52) resting on z=0, find the elevation that minimises the
    radius holding 50% of the transmitted energy on the paper."""
    n = 100_000
    i = np.arange(n) + 0.5
    r = np.sqrt(i / n)
    ph = i * math.pi * (3 - math.sqrt(5))
    C = np.array([[0.0, 0.0, 1.0]])
    best = None
    for deg in range(42, 57):
        th = math.radians(deg)
        d = sun_vector(th)
        e1, e2 = perp_basis(d)
        O = (r * np.cos(ph))[:, None] * e1 + (r * np.sin(ph))[:, None] * e2 + C - 3 * d
        x, y, w = trace(O, np.repeat(d[None], n, 0), C, np.array([1.0]), np.array([True]),
                        np.zeros(n, np.int64), passes=1)
        cx, cy = _wmedian(x, w), _wmedian(y, w)
        rr = np.hypot(x - cx, y - cy)
        o = np.argsort(rr)
        cw = np.cumsum(w[o])
        r50 = rr[o][np.searchsorted(cw, 0.5 * cw[-1])]
        if best is None or r50 < best[0]:
            best = (r50, th)
    return best[1]


def _wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return x[o][np.searchsorted(cw, 0.5 * cw[-1])]


def splat(img, x, y, w):
    """Bilinear deposit of weights w at (x, y) into img (in place)."""
    H, W = img.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        m = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        img += np.bincount(yi[m] * W + xi[m], weights=(w * ww)[m], minlength=H * W).reshape(H, W)


# --------------------------------------------------------------------------- objects
def thread_path(rng, sc):
    """Return (x, y, z) samples (1x units) of the thread, densely spaced, free end first."""
    P = np.array(THREAD_PTS, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    xs, ys, zs = [], [], []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        m = max(8, int(np.linalg.norm(p2 - p1) * sc * 1.5))
        t = np.linspace(0, 1, m, endpoint=False)[:, None]
        pts = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                     + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
        uu = (i - 1) + t[:, 0]
        z = np.zeros(m)
        for u0, u1, peak in THREAD_ARCH:
            f = np.clip((uu - u0) / (u1 - u0), 0, 1)
            z += peak * 0.5 * (1 - np.cos(2 * math.pi * f))
        xs.append(pts[:, 0]); ys.append(pts[:, 1]); zs.append(z)
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    # where the thread crosses itself the later strand bridges over the earlier one
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    step = 6
    xi, yi, si = x[::step], y[::step], s[::step]
    ax_, ay_, bx_, by_ = xi[:-1], yi[:-1], xi[1:], yi[1:]
    for b in range(2, len(xi) - 1):
        a = np.arange(b - 1)
        a = a[si[b] - si[a] >= 40]
        if len(a) and _seg_cross(ax_[a], ay_[a], bx_[a], by_[a], xi[b], yi[b], xi[b + 1], yi[b + 1]).any():
            z += 9.0 * np.exp(-0.5 * ((s - si[b]) / 22.0) ** 2)
    # the tail bunches into a tangle: six overlapping loops around (826, 764), under the rim of the key's bow
    cx, cy = 826.0, 764.0
    px, py = x[-1], y[-1]
    hd = math.atan2(y[-1] - y[-2], x[-1] - x[-2])
    tx, ty = [], []
    for i in range(6):
        r = rng.uniform(8.0, 16.0)
        ox, oy = cx + rng.uniform(-20, 6), cy + rng.uniform(-15, 6)
        sgn = 1.0 if rng.random() < 0.7 else -1.0
        sweep = rng.uniform(1.6, 2.3) * math.pi
        n = int(sweep * r * sc)
        for k in range(n):
            # steer gently toward the loop's centre while turning at curvature 1/r
            want = math.atan2(oy - py, ox - px) - sgn * 0.5 * math.pi
            diff = (want - hd + math.pi) % (2 * math.pi) - math.pi
            hd += sgn / (r * sc) + 0.08 * diff / sc + 0.01 * rng.standard_normal()
            px += math.cos(hd) / sc
            py += math.sin(hd) / sc
            tx.append(px); ty.append(py)
    tx, ty = np.array(tx), np.array(ty)
    f = np.linspace(0, 1, len(tx))
    tz = 24.0 * np.clip(1.25 * f, 0, 1) ** 0.8 * (1 - 0.15 * np.sin(f * 37.0) ** 2)
    return (np.concatenate([x, tx]), np.concatenate([y, ty]), np.concatenate([z, tz]))


def _seg_cross(ax, ay, bx, by, cx, cy, dx, dy):
    d1 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    d2 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    d3 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    d4 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    return (d1 * d2 < 0) & (d3 * d4 < 0)


def key_shapes():
    """Key outline pieces in key-local coordinates (u along the axis from the bit tip, v across;
    +v is the side the bit hangs on).  Returns (solid polygons, hole polygons)."""
    def circ(u0, v0, r, n=72):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return list(zip(u0 + r * np.cos(a), v0 + r * np.sin(a)))

    def rect(u0, u1, v0, v1):
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

    def rrect(u0, u1, v0, v1, r, n=8):
        pts = []
        for cu, cv, a0 in ((u1 - r, v0 + r, -0.5 * math.pi), (u1 - r, v1 - r, 0.0),
                           (u0 + r, v1 - r, 0.5 * math.pi), (u0 + r, v0 + r, math.pi)):
            for a in np.linspace(a0, a0 + 0.5 * math.pi, n):
                pts.append((cu + r * math.cos(a), cv + r * math.sin(a)))
        return pts

    solids = [
        circ(232, 0, 46, 180),                                   # bow
        [(178, -7.5), (196, -13), (196, 13), (178, 7.5)],         # neck flaring into the bow
        rrect(172, 184, -11, 11, 3),                              # collar
        rrect(160, 167, -9, 9, 2.5),                              # second, thinner collar
        [(20, -6.2), (176, -7.2), (176, 7.2), (20, 6.2)],         # shaft, slightly tapered
        rrect(-1, 37, -6.5, 8, 1.5),                              # barrel end inside the bit
        rrect(0, 36, 6, 52, 2.0),                                 # bit
        circ(-1.5, 0, 7.5, 40),                                   # pin end
    ]
    holes = [rect(10 - 3, 10 + 3, 52 - 18, 54), rect(24 - 3, 24 + 3, 52 - 18, 54)]
    clover = [circ(232 + 16 * math.cos(a), 16 * math.sin(a), 13, 64) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi)]
    clover.append(circ(232, 0, 10, 40))
    return solids, holes, clover


def coating(rng, H, W, sc, x1u, y1u, tooth):
    """Coverage (0..1) and density factor of the brushed sensitiser.  Strokes run along x:
    their dry ends make bristle fingers at left and right, their sides the top/bottom edges."""
    inv = np.array([NormalDist().inv_cdf(min(max(1 - q, 1e-4), 1 - 1e-4)) for q in np.linspace(0, 1, 257)])

    def side():
        slow = vnoise(rng, H, 1, 60 * sc, 1)[:, 0]
        mid = vnoise(rng, H, 1, 12 * sc, 1)[:, 0]
        clump = vnoise(rng, H, 1, 4 * sc, 1)[:, 0]
        return 5 * slow + 4 * mid, 9 * clump
    lw, lc = side()
    rw, rc = side()
    # each horizontal pass of the brush starts and stops at its own place
    yr = np.arange(H) / sc
    num = np.zeros((2, H))
    den = np.full(H, 1e-6)
    y = COAT[1] - 30.0
    while y < COAT[3] + 30:
        hgt = rng.uniform(120, 210)
        wgt = smoothstep(y, y + 14, yr) * smoothstep(y + hgt, y + hgt - 14, yr)
        num[0] += wgt * rng.uniform(-16, 12)
        num[1] += wgt * rng.uniform(-16, 12)
        den += wgt
        y += hgt - rng.uniform(10, 30)
    lw = lw + num[0] / den
    rw = rw + num[1] / den
    s = np.minimum(x1u - (COAT[0] + lw)[:, None] + lc[:, None], (COAT[2] - rw)[:, None] - x1u + rc[:, None])
    b_row = vnoise(rng, H, 1, 0.9 * sc, 1)[:, 0]
    b_clump = vnoise(rng, H, 1, 5.0 * sc, 1)[:, 0]
    bris = (0.42 * b_row[:, None] + 0.45 * b_clump[:, None] + 0.35 * vnoise(rng, H, W, 0.9 * sc, 60 * sc)
            + 0.3 * vnoise(rng, H, W, 6 * sc, 35 * sc))
    bris /= bris.std()
    bris = bris + 0.45 * tooth                              # a dry brush catches on the paper's peaks
    reach = np.clip(0.9 + 0.4 * vnoise(rng, H, 1, 110 * sc, 1)[:, 0], 0.35, 1.6)   # some passes run drier
    inv32 = inv.astype(np.float32)
    thr = inv32[(smoothstep(-38 * reach[:, None], 30, s) * 256 + 0.5).astype(np.int32)]
    cov = smoothstep(-0.3, 0.3, bris - thr)
    cov = np.maximum(cov, smoothstep(26, 34, s))
    dens = 0.72 + 0.28 * smoothstep(-12, 34, s)          # a starved brush prints paler
    top = (COAT[1] + 3 * vnoise(rng, 1, W, 1, 150 * sc)[0] + 1.5 * vnoise(rng, 1, W, 1, 25 * sc)[0]
           + 0.5 * vnoise(rng, 1, W, 1, 3 * sc)[0])
    bot = (COAT[3] + 3 * vnoise(rng, 1, W, 1, 150 * sc)[0] + 1.5 * vnoise(rng, 1, W, 1, 25 * sc)[0]
           + 0.5 * vnoise(rng, 1, W, 1, 3 * sc)[0])
    dt, db = y1u - top[None, :], bot[None, :] - y1u
    cov = cov * smoothstep(-0.7, 0.7, dt) * smoothstep(-0.7, 0.7, db)
    dens = dens * (1 + 0.05 * np.exp(-((dt - 2.5) / 2.0) ** 2) + 0.05 * np.exp(-((db - 2.5) / 2.0) ** 2))
    # overlapping horizontal strokes: slightly denser where two strokes overlap
    y = COAT[1] - 10.0
    rows = []
    while y < COAT[3]:
        w = rng.uniform(170, 240)
        rows.append((y + w, rng.uniform(-0.015, 0.015)))
        y += w - rng.uniform(15, 30)
    band = np.zeros(H, np.float32)
    yr = np.arange(H) / sc
    prev = COAT[1] - 10.0
    for yb, off in rows:
        band += off * smoothstep(prev, prev + 8, yr) * smoothstep(yb, yb - 8, yr)
        band += 0.025 * np.exp(-((yr - (yb - 10)) / 7.0) ** 2)
        prev = yb - 20
    streak = vnoise(rng, H, W, 3 * sc, 220 * sc) + 0.5 * vnoise(rng, H, W, 0.9 * sc, 120 * sc)
    dens = dens * (1.0 + 0.025 * np.clip(streak / 2.2, -1, 1)) * (1 + band[:, None])
    dens = dens * (1 + 0.022 * vnoise(rng, H, W, 90 * sc, 90 * sc) + 0.012 * vnoise(rng, H, W, 18 * sc, 18 * sc))
    # a few drops of sensitiser flicked into the margins by the brush
    drops = Image.new("L", (W, H), 0)
    dd = ImageDraw.Draw(drops)
    for _ in range(8):
        side = rng.integers(4)
        if side == 0:
            x, y = rng.uniform(COAT[0] - 50, COAT[0] - 6), rng.uniform(COAT[1], COAT[3])
        elif side == 1:
            x, y = rng.uniform(COAT[2] + 6, COAT[2] + 48), rng.uniform(COAT[1], COAT[3])
        elif side == 2:
            x, y = rng.uniform(COAT[0], COAT[2]), rng.uniform(COAT[1] - 44, COAT[1] - 8)
        else:
            x, y = rng.uniform(COAT[0], COAT[2]), rng.uniform(COAT[3] + 8, COAT[3] + 44)
        r = rng.uniform(0.5, 1.8) * sc
        dd.ellipse([x * sc - r, y * sc - r * rng.uniform(0.7, 1.0), x * sc + r, y * sc + r], fill=int(rng.uniform(150, 255)))
    cov = np.maximum(cov, gblur(np.asarray(drops, np.float32) / 255.0, 0.6))
    inner = (s > 40) & (dt > 12) & (db > 12)
    dens = dens / dens[inner].mean()                  # open, fully coated sky prints at D = 0.70
    return cov.astype(np.float32), dens.astype(np.float32)


# --------------------------------------------------------------------------- render
def render(width, height, seed):
    rng = np.random.default_rng([seed, 0])      # marble jitter and ray sampling
    rng_t = np.random.default_rng([seed, 1])    # thread, fibres, dust
    rng_c = np.random.default_rng([seed, 2])    # the brushed coating
    rng_p = np.random.default_rng([seed, 3])    # the paper
    sc = width * SS / 1024.0          # 2x pixels per 1x unit
    W, H = width * SS, height * SS

    theta = calibrate_elevation()
    d = sun_vector(theta)
    cot = math.cos(theta) / math.sin(theta)
    sin_t = math.sin(theta)
    az = np.array([math.cos(AZ), math.sin(AZ)])
    s_dir = -d

    # marbles in 2x units, +-0.5 px jitter
    jit = rng.uniform(-0.5, 0.5, (len(MARBLES), 2))
    C = np.array([[(m[0] + jit[i, 0]) * sc, (m[1] + jit[i, 1]) * sc, m[2] * sc] for i, m in enumerate(MARBLES)])
    Rr = C[:, 2].copy()
    clear = np.array([m[3] for m in MARBLES])

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # ---- direct sun past the spheres (soft disc-overlap penumbra) + sky occlusion
    T_dir = np.ones((H, W), np.float32)
    O_sky = np.zeros((H, W), np.float32)
    milk_glow = np.zeros((H, W), np.float32)
    for i in range(len(C)):
        cx, cy, R = C[i]
        ex, ey = cx + R * cot * az[0], cy + R * cot * az[1]
        rad = R / sin_t + SUN_ALPHA * 2.2 * R / sin_t ** 2 + 6
        x0, x1 = int(max(0, ex - rad)), int(min(W, ex + rad + 1))
        y0, y1 = int(max(0, ey - rad)), int(min(H, ey + rad + 1))
        X = xx[y0:y1, x0:x1].astype(np.float64)
        Y = yy[y0:y1, x0:x1].astype(np.float64)
        vx, vy, vz = cx - X, cy - Y, np.full(X.shape, R)
        L = np.sqrt(vx * vx + vy * vy + vz * vz)
        beta = np.arcsin(np.clip(R / L, 0, 1))
        dot = (vx * s_dir[0] + vy * s_dir[1] + vz * s_dir[2]) / L
        crx = (vy * s_dir[2] - vz * s_dir[1]) / L
        cry = (vz * s_dir[0] - vx * s_dir[2]) / L
        crz = (vx * s_dir[1] - vy * s_dir[0]) / L
        gam = np.arctan2(np.sqrt(crx * crx + cry * cry + crz * crz), dot)
        u = np.clip((beta - gam) / SUN_ALPHA, -1, 1)
        blocked = 1 - (np.arccos(u) - u * np.sqrt(1 - u * u)) / math.pi
        T_dir[y0:y1, x0:x1] *= (1 - blocked).astype(np.float32)
        # skylight: projected solid angle of a sphere resting on the plane = (R/L)^3
        rad2 = 4.5 * R
        x0, x1 = int(max(0, cx - rad2)), int(min(W, cx + rad2 + 1))
        y0, y1 = int(max(0, cy - rad2)), int(min(H, cy + rad2 + 1))
        L2 = np.sqrt((xx[y0:y1, x0:x1] - cx) ** 2 + (yy[y0:y1, x0:x1] - cy) ** 2 + R * R)
        O_sky[y0:y1, x0:x1] += (R / L2) ** 3 * (0.55 if clear[i] else 0.9)
        if not clear[i]:
            rho2 = (xx[y0:y1, x0:x1] - (cx + 0.3 * R * az[0])) ** 2 + (yy[y0:y1, x0:x1] - (cy + 0.3 * R * az[1])) ** 2
            milk_glow[y0:y1, x0:x1] += 0.025 * np.exp(-rho2 / (2 * (1.0 * R) ** 2))

    # ---- light traced through the clear marbles
    e1, e2 = perp_basis(d)
    pitch = 0.13 * sc
    order = np.argsort(C @ d)               # upstream first
    cu, cv = C @ e1, C @ e2
    starts_u, starts_v, starts_s, starts_i = [], [], [], []
    taken = []
    for i in order:
        R = Rr[i] + 3.0
        gu = np.arange(math.floor((cu[i] - R) / pitch), math.ceil((cu[i] + R) / pitch) + 1) * pitch
        gv = np.arange(math.floor((cv[i] - R) / pitch), math.ceil((cv[i] + R) / pitch) + 1) * pitch
        U, V = np.meshgrid(gu, gv)
        U, V = U.ravel(), V.ravel()
        m = (U - cu[i]) ** 2 + (V - cv[i]) ** 2 < R * R
        for k in taken:
            m &= (U - cu[k]) ** 2 + (V - cv[k]) ** 2 >= (Rr[k] + 3.0) ** 2
        taken.append(i)
        if not clear[i]:
            continue                       # rays that meet the milk marble first are absorbed
        U, V = U[m], V[m]
        starts_u.append(U); starts_v.append(V)
        starts_s.append(np.full(len(U), C[i] @ d - Rr[i] - 2.0))
        starts_i.append(np.full(len(U), i, np.int64))
    Su, Sv, Ss = np.concatenate(starts_u), np.concatenate(starts_v), np.concatenate(starts_s)
    Si = np.concatenate(starts_i)
    nray = len(Su)
    wscale = pitch * pitch / sin_t
    chunk = 100_000                 # keeps every per-chunk array small enough to be recycled
    hx, hy, hw = [], [], []
    for a in range(0, nray, chunk):
        b = min(nray, a + chunk)
        n = b - a
        O = Su[a:b, None] * e1 + Sv[a:b, None] * e2 + Ss[a:b, None] * d
        rj = SUN_ALPHA * np.sqrt(rng.random(n))
        pj = rng.random(n) * 2 * math.pi
        Dv = d[None, :] + (rj * np.cos(pj))[:, None] * e1 + (rj * np.sin(pj))[:, None] * e2
        Dv /= np.linalg.norm(Dv, axis=1)[:, None]
        px, py, w = trace(O, Dv, C, Rr, clear, Si[a:b], passes=2)
        hx.append(px.astype(np.float32)); hy.append(py.astype(np.float32)); hw.append((w * wscale).astype(np.float32))
    # deposit everything once, in a window around the marbles (stray far rays carry ~nothing)
    gx0 = int(max(0, (C[:, 0] - 3 * Rr).min()))
    gy0 = int(max(0, (C[:, 1] - 3 * Rr).min()))
    gx1 = int(min(W, (C[:, 0] + 5 * Rr).max()))
    gy1 = int(min(H, (C[:, 1] + 5 * Rr).max()))
    win = np.zeros((gy1 - gy0, gx1 - gx0), np.float64)
    splat(win, np.concatenate(hx).astype(np.float64) - gx0, np.concatenate(hy).astype(np.float64) - gy0,
          np.concatenate(hw).astype(np.float64))
    del hx, hy, hw
    win = win.astype(np.float32)
    t_sharp = gblur(win, 1.0)
    t_soft = gblur(win, 3.0 * sc)
    mix = smoothstep(0.25, 1.5, t_soft)          # sparse scattered light: smooth the grain away
    traced = np.zeros((H, W), np.float32)
    traced[gy0:gy1, gx0:gx1] = t_soft + (t_sharp - t_soft) * mix
    del win, t_sharp, t_soft, mix

    # ---- thread and key: height-binned occluders
    zbins = np.linspace(0, 64, 6)
    dz = zbins[1] - zbins[0]
    bins = [Image.new("L", (W, H), 0) for _ in zbins]
    draws = [ImageDraw.Draw(b) for b in bins]
    tx, ty, tz = thread_path(rng_t, sc)
    shift = cot * az
    pxs = (tx + tz * shift[0]) * sc
    pys = (ty + tz * shift[1]) * sc
    def put(pts, zm, width, alpha=1.0):
        for k, zk in enumerate(zbins):
            wk = max(0.0, 1 - abs(zm - zk) / dz) * alpha
            if wk > 0:
                draws[k].line(pts, fill=int(round(255 * wk)), width=width, joint="curve")

    sarc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(tx), np.diff(ty)))])
    fray = int(np.searchsorted(sarc, 13.0))        # the free end untwists into three strands
    seg = 4
    for s0 in range(fray, len(tx) - 1, seg):
        s1 = min(len(tx), s0 + seg + 1)
        twist = 1.0 + 0.12 * math.sin(sarc[s0] * 2 * math.pi / 2.6)
        put(list(zip(pxs[s0:s1].tolist(), pys[s0:s1].tolist())), float(tz[s0:s1].mean()),
            max(2, int(round(3 * sc * twist))))
    tang = np.array([tx[fray] - tx[fray + 6], ty[fray] - ty[fray + 6]])
    tang /= np.linalg.norm(tang)
    nrm = np.array([-tang[1], tang[0]])
    for sp in (-1.0, 0.0, 1.0):
        bend = rng_t.normal(0, 0.15)
        pts = []
        for t in np.linspace(0, 1, 12):
            L = 13.0 * t + rng_t.uniform(-1, 3) * t
            off = sp * (1.0 + 4.0 * t ** 1.5) + bend * 6 * t * t
            pts.append(((tx[fray] + tang[0] * L + nrm[0] * off) * sc, (ty[fray] + tang[1] * L + nrm[1] * off) * sc))
        put(pts, 0.0, max(1, int(round(1.1 * sc))), 0.9)
    # cotton fuzz: short hairs leaving the thread
    for _ in range(320):
        i = int(rng_t.integers(fray, len(tx) - 2))
        tg = np.array([tx[i + 1] - tx[i], ty[i + 1] - ty[i]])
        tg /= np.linalg.norm(tg) + 1e-9
        ang = math.atan2(tg[1], tg[0]) + rng_t.choice([-1, 1]) * rng_t.uniform(0.35, 1.4)
        L = rng_t.uniform(2.0, 7.0)
        cur = rng_t.normal(0, 0.5)
        x0 = tx[i] + tz[i] * shift[0]
        y0 = ty[i] + tz[i] * shift[1]
        pts = [((x0 + math.cos(ang + cur * t) * L * t) * sc, (y0 + math.sin(ang + cur * t) * L * t) * sc)
               for t in np.linspace(0, 1, 5)]
        put(pts, float(tz[i]), 1, rng_t.uniform(0.35, 0.8))
    # loose cotton fibres shed by the thread, and a little dust, lying on the paper
    for _ in range(4):
        i = int(rng_t.integers(fray, len(tx) - 400))
        x0 = tx[i] + rng_t.uniform(-40, 40)
        y0 = ty[i] + rng_t.uniform(-40, 40)
        ang, cur = rng_t.uniform(0, 2 * math.pi), rng_t.normal(0, 2.0)
        L = rng_t.uniform(14, 34)
        pts = [((x0 + L * t * math.cos(ang + cur * t * t)) * sc, (y0 + L * t * math.sin(ang + cur * t * t)) * sc)
               for t in np.linspace(0, 1, 16)]
        put(pts, 1.0, 1, rng_t.uniform(0.6, 0.9))
    for _ in range(7):
        x0, y0 = rng_t.uniform(COAT[0] + 40, COAT[2] - 40), rng_t.uniform(COAT[1] + 20, COAT[3] - 20)
        r = rng_t.uniform(0.5, 1.3) * sc
        draws[0].ellipse([x0 * sc - r, y0 * sc - r * rng_t.uniform(0.6, 1), x0 * sc + r, y0 * sc + r], fill=230)
    thread_bins = [np.asarray(b, np.float32) / 255.0 for b in bins]

    # key: affine map (u, v) -> image, with height z(u) = 24 u / 232 (bow on the tangle)
    ax = np.array(KEY_TOWARD) - np.array(KEY_TIP)
    eu = ax / np.linalg.norm(ax)
    ev = np.array([-eu[1], eu[0]])
    solids, holes, clover = key_shapes()
    key_bins = [np.zeros((H, W), np.float32) for _ in zbins]
    thick = 6.0
    for layer in range(3):
        zoff = thick * layer / 2

        def to_img(pts, zoff=zoff):
            out = []
            for u, v in pts:
                z = 24.0 * u / 232.0 + zoff
                x = KEY_TIP[0] + u * eu[0] + v * ev[0] + z * shift[0]
                y = KEY_TIP[1] + u * eu[1] + v * ev[1] + z * shift[1]
                out.append((x * sc, y * sc))
            return out
        im = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(im)
        for p in solids:
            dr.polygon(to_img(p), fill=255)
        for p in holes + clover:
            dr.polygon(to_img(p), fill=0)
        bb_ = im.getbbox()
        if bb_ is None:
            continue
        x0, y0, x1, y1 = bb_
        mask = np.asarray(im.crop(bb_), np.float32) / 255.0
        # height of each pixel: invert the affine map for u
        A = np.array([[eu[0] + 24.0 / 232.0 * shift[0], ev[0]], [eu[1] + 24.0 / 232.0 * shift[1], ev[1]]])
        Ai = np.linalg.inv(A)
        bx = (xx[y0:y1, x0:x1] / sc - KEY_TIP[0] - zoff * shift[0])
        by = (yy[y0:y1, x0:x1] / sc - KEY_TIP[1] - zoff * shift[1])
        zz = 24.0 * (Ai[0, 0] * bx + Ai[0, 1] * by) / 232.0 + zoff
        for k, zk in enumerate(zbins):
            wk = np.clip(1 - np.abs(zz - zk) / dz, 0, 1) * mask
            np.maximum(key_bins[k][y0:y1, x0:x1], wk, out=key_bins[k][y0:y1, x0:x1])

    occ_sun = np.zeros((H, W), np.float32)
    occ_sky = np.zeros((H, W), np.float32)
    for k, zk in enumerate(zbins):
        b = np.maximum(thread_bins[k], key_bins[k])
        rows = np.nonzero(b.max(1) > 0)[0]
        if len(rows) == 0:
            continue
        cols = np.nonzero(b.max(0) > 0)[0]
        sig = (SUN_ALPHA * zk / (2 * sin_t) * 1.2 + 0.5) * sc
        sig2 = (0.6 * zk + 1.5) * sc
        sx, sy = int(round(zk * shift[0] * sc)), int(round(zk * shift[1] * sc))
        m = int(3.5 * sig2) + abs(sx) + abs(sy) + 4      # blur only the occupied window
        ya, yb = max(0, rows[0] - m), min(H, rows[-1] + m + 1)
        xa, xb = max(0, cols[0] - m), min(W, cols[-1] + m + 1)
        win = b[ya:yb, xa:xb]
        occ_sun[ya:yb, xa:xb] += gblur(win, sig)
        # sky footprint: the vertical projection (undo the sun shift), blurred wide
        occ_sky[ya:yb, xa:xb] += gblur(np.roll(np.roll(win, -sy, 0), -sx, 1), sig2)
    del thread_bins, key_bins, bins, draws
    T_obj = 1 - np.clip(occ_sun, 0, 1)

    # ---- exposure
    S_sun = T_dir * T_obj + traced
    S_sky = 1 - np.clip(O_sky + occ_sky, 0, 1) * 0.8
    E = (SUN_F * S_sun + SKY_F * S_sky + milk_glow).astype(np.float32)
    E = np.maximum(E, 0)
    del S_sun, S_sky, T_obj, T_dir, traced, occ_sun, occ_sky, O_sky, milk_glow

    # ---- coating, brush streaks, paper
    x1u, y1u = xx / sc, yy / sc
    # cold-press tooth: a height field, lit from the upper left; valleys hold more sensitiser
    tooth = 0.65 * vnoise(rng_p, H, W, 6 * sc, 6 * sc) + 0.35 * vnoise(rng_p, H, W, 2 * sc, 2 * sc)
    cov, dens = coating(rng_c, H, W, sc, x1u, y1u, tooth)
    fine = gblur(rng_p.standard_normal((H, W)).astype(np.float32), 0.7 * sc)
    fine /= fine.std() + 1e-6
    fib = Image.new("L", (W, H), 128)
    fd = ImageDraw.Draw(fib)
    for _ in range(400):
        x0, y0 = rng_p.uniform(0, W), rng_p.uniform(0, H)
        ang = rng_p.uniform(0, 2 * math.pi)
        ln = rng_p.uniform(8, 30) * sc
        bend = rng_p.normal(0, 0.4)
        pts = []
        for t in np.linspace(0, 1, 8):
            a2 = ang + bend * t
            pts.append((x0 + math.cos(a2) * ln * t, y0 + math.sin(a2) * ln * t))
        fd.line(pts, fill=int(128 + rng_p.choice([-1, 1]) * rng_p.uniform(20, 60)), width=1)
    fibre = (np.asarray(fib, np.float32) - 128) / 60.0
    fibre = gblur(fibre, 0.5)

    gx = np.zeros_like(tooth)
    gy = np.zeros_like(tooth)
    gx[:, 1:-1] = tooth[:, 2:] - tooth[:, :-2]
    gy[1:-1, :] = tooth[2:, :] - tooth[:-2, :]
    shade = -(gx + gy)
    shade /= shade.std() + 1e-6

    Dn = 1 - np.exp(-K_RESP * E)
    Dn = Dn * cov * dens * (1 + 0.05 * fibre) * (1 - 0.015 * tooth)
    Dn = np.clip(Dn, 0, 1)
    del gx, gy
    # over-exposure bronzing: grows with log exposure and catches unevenly on the paper's tooth
    lnE = np.log(np.maximum(E, 1e-3))
    bz = (0.85 * smoothstep(math.log(4.0), math.log(60.0), lnE) * cov
          * np.clip(0.8 + 0.25 * tooth, 0.45, 1.1)).astype(np.float32)
    del lnE
    lum = (1 + 0.022 * shade).astype(np.float32)
    grain = (2.5 * fine + 4 * fibre * (1 - Dn)).astype(np.float32)
    out = np.empty((height, width, 3), np.float32)
    for c in range(3):                      # one channel at a time keeps the peak memory low
        ch = lut(Dn, LUT_D, LUT_C[:, c])
        ch = (ch * (1 - bz) + BRONZE[c] * bz) * lum + grain
        out[..., c] = ch.reshape(height, SS, width, SS).mean(axis=(1, 3))   # 2x2 box downsample
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
