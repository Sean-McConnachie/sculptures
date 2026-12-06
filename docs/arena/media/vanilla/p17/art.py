"""Miura-ori, Half-Folded, Under a Window.

A square of cream paper, pre-creased with one Miura-ori pattern, lies on a
walnut table in low afternoon sun.  The fold angle grows from 3 degrees on the
top and left margins to 63 degrees at the far corner, and every cell is a true
Miura-ori cell at its local fold angle (Schenk & Guest kinematics), so the
sheet shrinks in plan exactly where it folds.  A window's mullion and transom
throw a cross of shadow over it.  The transom's shadow plane is oblique, so it
breaks into a zigzag over the folds (a light-section profile); the mullion is
vertical, its shadow plane contains the line of sight, and it stays straight.

Everything is computed per pixel at 2x in one image frame and downsampled.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

SQ2 = math.sqrt(2.0)


# ----------------------------------------------------------------------------- helpers
def _sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _box(a, r, axis):
    n = a.shape[axis]
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float64)
    if axis == 0:
        out = c[2 * r + 1:2 * r + 1 + n] - c[:n]
    else:
        out = c[:, 2 * r + 1:2 * r + 1 + n] - c[:, :n]
    return (out / (2 * r + 1)).astype(np.float32)


def _blur(a, sigma):
    """Separable Gaussian-like blur (5-tap for small sigma, 3 box passes otherwise)."""
    a = a.astype(np.float32)
    if sigma <= 0.05:
        return a
    if sigma < 1.3:
        xs = np.arange(-2, 3, dtype=np.float64)
        k = np.exp(-0.5 * (xs / sigma) ** 2)
        k /= k.sum()
        n0, n1 = a.shape
        p = np.pad(a, [(2, 2), (0, 0)], mode="edge")
        a = sum(float(k[i]) * p[i:i + n0] for i in range(5))
        p = np.pad(a, [(0, 0), (2, 2)], mode="edge")
        a = sum(float(k[i]) * p[:, i:i + n1] for i in range(5))
        return a.astype(np.float32)
    r = max(1, int(round((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0)))
    for ax in (0, 1):
        for _ in range(3):
            a = _box(a, r, ax)
    return a


def _up(g, shape):
    """Bicubic upsample of a small float grid to `shape` (rows, cols)."""
    im = Image.fromarray(np.ascontiguousarray(g, dtype=np.float32), "F")
    return np.array(im.resize((shape[1], shape[0]), Image.BICUBIC), dtype=np.float32)


def _noise(rng, cells, shape):
    """Smooth unit-ish value noise: random grid of `cells` (rows, cols) upsampled."""
    g = rng.standard_normal((cells[0] + 3, cells[1] + 3)).astype(np.float32)
    big = _up(g, (int(shape[0] * (cells[0] + 3) / cells[0]), int(shape[1] * (cells[1] + 3) / cells[1])))
    oy = (big.shape[0] - shape[0]) // 2
    ox = (big.shape[1] - shape[1]) // 2
    return big[oy:oy + shape[0], ox:ox + shape[1]]


def _gather(tex, fx, fy):
    """Bilinear sample of tex (C, N, M) at float coords fx (col), fy (row)."""
    n, m = tex.shape[1], tex.shape[2]
    fx = np.clip(fx, 0.0, m - 1.001)
    fy = np.clip(fy, 0.0, n - 1.001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    ax = (fx - x0).astype(np.float32)
    ay = (fy - y0).astype(np.float32)
    out = []
    for c in range(tex.shape[0]):
        t = tex[c]
        top = t[y0, x0] * (1 - ax) + t[y0, x0 + 1] * ax
        bot = t[y0 + 1, x0] * (1 - ax) + t[y0 + 1, x0 + 1] * ax
        out.append(top * (1 - ay) + bot * ay)
    return out


def _raster(tx, ty, attrs, hd, wd):
    """Rasterise triangles (tx, ty: (T, 3)) with linear attributes (A, T, 3)."""
    na = attrs.shape[0]
    out = np.zeros((na, hd, wd), np.float32)
    cov = np.zeros((hd, wd), bool)
    for t in range(tx.shape[0]):
        x0, x1, x2 = (float(v) for v in tx[t])
        y0, y1, y2 = (float(v) for v in ty[t])
        xa = max(int(math.floor(min(x0, x1, x2))), 0)
        xb = min(int(math.ceil(max(x0, x1, x2))), wd - 1)
        ya = max(int(math.floor(min(y0, y1, y2))), 0)
        yb = min(int(math.ceil(max(y0, y1, y2))), hd - 1)
        if xa > xb or ya > yb:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-9:
            continue
        gx = np.arange(xa, xb + 1, dtype=np.float32)[None, :] - x2
        gy = np.arange(ya, yb + 1, dtype=np.float32)[:, None] - y2
        l0 = ((y1 - y2) * gx + (x2 - x1) * gy) / den
        l1 = ((y2 - y0) * gx + (x0 - x2) * gy) / den
        l2 = 1.0 - l0 - l1
        ins = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        if not ins.any():
            continue
        sub = (slice(ya, yb + 1), slice(xa, xb + 1))
        cov[sub] |= ins
        for k in range(na):
            v = l0 * attrs[k, t, 0] + l1 * attrs[k, t, 1] + l2 * attrs[k, t, 2]
            o = out[k][sub]
            o[ins] = v[ins]
    return out, cov


def _lin(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


# ----------------------------------------------------------------------------- walnut
def _walnut(rng, hd, wd, k, lit_scale):
    """Albedo (3, hd, wd) of an oiled walnut top, grain running along x.

    Growth bands are the level sets of a slowly wandering coordinate, with soft
    peaked latewood profiles of random strength; fibre streaks are noise
    stretched along the grain, and the open pores are short dark dashes that
    crowd into the earlywood.
    """
    y = (np.arange(hd, dtype=np.float32) / k)[:, None]
    x = (np.arange(wd, dtype=np.float32) / k)[None, :]
    shp = (hd, wd)
    g = (y + _noise(rng, (4, 2), shp) * 38.0 + _noise(rng, (10, 5), shp) * 9.0
         + _noise(rng, (34, 10), shp) * 2.2 + 0.00005 * (x - 500.0) ** 2)
    q = g / (10.5 * (1.0 + 0.32 * _noise(rng, (5, 3), shp)))
    del g
    n = np.floor(q)
    ringamp = rng.uniform(0.15, 1.0, 512).astype(np.float32)[(n.astype(np.int64) % 512)]
    late = (0.5 - 0.5 * np.cos(6.2831853 * (q - n))) ** 1.7 * ringamp
    del q, n, ringamp
    streak = (_noise(rng, (hd // 3, max(wd // 120, 2)), shp) * 0.55
              + _noise(rng, (hd // 10, max(wd // 330, 2)), shp))
    band = _noise(rng, (9, 2), shp)
    pores = _sstep(1.45, 2.25, _noise(rng, (hd // 2, wd // 13), shp) + 0.55 * (1.0 - late))
    tone = 0.58 - 0.20 * late + 0.09 * streak + 0.15 * band - 0.34 * pores
    del streak, pores, late
    t = np.clip(tone, 0.0, 1.0)
    del tone
    dark = _lin((36, 24, 18))
    mid = _lin((57, 38, 26))
    light = _lin((84, 57, 37))
    cool = _lin((48, 36, 34))
    coolmix = np.clip(0.5 * _noise(rng, (3, 2), shp), 0.0, 0.45)
    lo = np.clip(t * 2.0, 0.0, 1.0)
    hi = np.clip(t * 2.0 - 1.0, 0.0, 1.0)
    out = []
    for c in range(3):
        dk, md, lt, co = float(dark[c]), float(mid[c]), float(light[c]), float(cool[c])
        base = dk + (md - dk) * lo + (lt - md) * hi
        base = base * (1.0 - coolmix) + co * coolmix * (0.6 + 0.8 * t)
        out.append((base * (1.0 / float(lit_scale[c]))).astype(np.float32))
    return out


# ----------------------------------------------------------------------------- render
def render(width, height, seed):
    rng = np.random.default_rng(seed)
    ss = 2
    wd, hd = width * ss, height * ss
    k = wd / 1024.0                     # design px (1x @1024) -> working px
    f32 = np.float32

    # ---------------- light and colour (linear)
    elev = math.radians(28.0)
    ce, se_, te = math.cos(elev), math.sin(elev), math.tan(elev)
    lx, ly, lz = -ce / SQ2, -ce / SQ2, se_
    dsx, dsy, dsz = -0.45, -0.45, 0.77           # mean direction of the window's skylight
    dn = math.sqrt(dsx * dsx + dsy * dsy + dsz * dsz)
    sun = (1.00, 0.81, 0.50)
    sky = tuple(0.35 * c for c in (0.42, 0.39, 0.72))
    amb = tuple(0.05 * c for c in (0.45, 0.36, 0.30))
    paper = (0.85, 0.825, 0.63)
    e_flat = [sun[c] * se_ + sky[c] * (0.70 + 0.30 * dsz / dn) + amb[c] for c in range(3)]
    expo = 0.64 / (paper[1] * e_flat[1])
    lit_scale = [expo * e for e in e_flat]

    # ---------------- walnut table (built first so its temporaries are gone early)
    wal = _walnut(rng, hd, wd, k, lit_scale)

    # ---------------- Miura-ori sheet (design units = 1x px of the 1024 frame)
    sheet = 850.0
    nu, nv = 30, 20
    a_ = sheet / nu                    # zigzag-line spacing (a-edge, along u)
    s0 = sheet / nv                    # row height
    gam = math.radians(65.0)           # parallelogram acute angle
    b_ = s0 / math.sin(gam)            # b-edge (zigzag segment) length
    v0 = s0 / math.tan(gam)            # flat zig offset
    ox, oy, rot = 132.0, 75.0, math.radians(6.0)
    th0, th1 = math.radians(1.3), math.radians(63.0)
    fs0, fs1, alpha = 0.40, 0.80, 1.3
    sg, tg = math.sin(gam), math.tan(gam)

    def fold(u, v):
        uu_ = np.clip(u / sheet, 1e-4, 1.15)
        vv_ = np.clip(v / sheet, 1e-4, 1.15)
        s = np.exp((alpha * np.log(uu_) + np.log(vv_)) / (alpha + 1.0))
        return th0 + (th1 - th0) * _sstep(fs0, fs1, s)

    def kin(th_):                       # Schenk & Guest: H, L, S, V
        dd = np.sqrt(1.0 + (np.cos(th_) * tg) ** 2)
        return (a_ * np.sin(th_) * sg, a_ * np.sqrt(1.0 - (np.sin(th_) * sg) ** 2),
                b_ * np.cos(th_) * tg / dd, b_ / dd)

    ii = np.arange(-2, nu + 3)
    jj = np.arange(-2, nv + 3)
    gi, gj = np.meshgrid(ii, jj)
    par = np.mod(gj, 2).astype(np.float64) - 0.5
    gu = gi * a_ + v0 * par
    gv = gj * s0
    th_base = fold(gu, gv)
    th = th_base + rng.standard_normal(gu.shape) * (math.radians(0.45) + 0.035 * th_base)
    th = np.clip(th, math.radians(0.5), math.radians(78.0))
    hh, _, _, vz = kin(th)
    le = kin(0.5 * (th[:, :-1] + th[:, 1:]))[1]
    px = np.concatenate([np.zeros((len(jj), 1)), np.cumsum(le, axis=1)], axis=1)
    px -= px[:, 2:3]
    px = px + vz * par
    se = kin(0.5 * (th[:-1, :] + th[1:, :]))[2]
    qy = np.concatenate([np.zeros((1, len(ii))), np.cumsum(se, axis=0)], axis=0)
    qy -= qy[2:3, :]
    zv = hh * (np.mod(gi, 2) == 1)
    cr, sr = math.cos(rot), math.sin(rot)
    ix = (ox + px * cr - qy * sr + rng.normal(0.0, 0.35, px.shape)) * k    # hand-folding error
    iy = (oy + px * sr + qy * cr + rng.normal(0.0, 0.35, px.shape)) * k

    def corners(arr):
        a00 = arr[:-1, :-1].ravel(); a10 = arr[:-1, 1:].ravel()
        a11 = arr[1:, 1:].ravel(); a01 = arr[1:, :-1].ravel()
        return np.concatenate([np.stack([a00, a10, a11], 1), np.stack([a00, a11, a01], 1)], 0)

    attrs = np.stack([corners(zv * k), corners(gu), corners(gv), corners(th)], 0)
    (zg, uu, vv, thp), cov = _raster(corners(ix), corners(iy), attrs, hd, wd)
    del attrs

    def gmag(f, lo, hi):
        fy, fx = np.gradient(f)
        return np.clip(np.sqrt(fx * fx + fy * fy), lo, hi)

    # soft sheet mask from sheet-space distances (1 px ramp)
    gum = gmag(uu, 0.4 / k, 3.0 / k)
    dist = np.minimum(uu, sheet - uu) / gum
    del gum
    gvm = gmag(vv, 0.4 / k, 3.0 / k)
    dist = np.minimum(dist, np.minimum(vv, sheet - vv) / gvm)
    del gvm
    mask = (np.clip(dist + 0.5, 0.0, 1.0) * cov).astype(f32)
    del dist, cov

    # crease coordinates: w = zigzag-line index, rv = row index
    tv = vv / (2.0 * s0)
    w = (uu - v0 * (2.0 * np.abs(tv - np.floor(tv + 0.5)) - 0.5)) / a_
    del tv
    wr = np.round(w)
    d_zig = (np.abs(w - wr) / gmag(w, 0.4 / (k * a_), 3.0 / (k * a_))).astype(f32)
    mountain = np.mod(wr, 2) == 1
    del wr
    rv = vv / s0
    d_row = (np.abs(rv - np.round(rv)) / gmag(rv, 0.4 / (k * s0), 3.0 / (k * s0))).astype(f32)
    foldamt = np.clip((thp - th0) / (th1 - th0), 0.0, 1.0).astype(f32)
    # crease memory: every crease is a narrow kink, a ridge if mountain, a groove if valley.
    # zig-turn (row) segments alternate: mountain iff floor(w) + row is even.
    row_m = np.mod(np.floor(w) + np.round(rv), 2) == 0
    wc = 2.4 * k
    ctab = rng.uniform(0.45, 1.15, (2, nv + 8, nu + 8)).astype(f32)   # hand-scored: uneven
    ri = np.clip(np.floor(rv).astype(np.int32) + 4, 0, nv + 7)
    wi = np.clip(np.round(w).astype(np.int32) + 4, 0, nu + 7)
    cz = ctab[0][ri, wi]
    ri = np.clip(np.round(rv).astype(np.int32) + 4, 0, nv + 7)
    wi = np.clip(np.floor(w).astype(np.int32) + 4, 0, nu + 7)
    crz = ctab[1][ri, wi]
    del ri, wi
    crease = (np.where(mountain, cz, -cz) * np.clip(1.0 - d_zig / wc, 0.0, 1.0) ** 2
              + np.where(row_m, 0.8 * crz, -0.8 * crz) * np.clip(1.0 - d_row / wc, 0.0, 1.0) ** 2).astype(f32)
    del row_m, cz, crz

    # facet bow: hand-folded facets are never quite planar
    m_i = np.floor(w).astype(np.int32)
    r_i = np.floor(rv).astype(np.int32)
    fw = w - m_i
    fv = rv - r_i
    del w, rv
    bowtab = rng.standard_normal((nv + 8, nu + 8)).astype(f32)
    bow = bowtab[np.clip(r_i + 4, 0, nv + 7), np.clip(m_i + 4, 0, nu + 7)] * (0.10 + 0.30 * np.sin(thp))
    del m_i, r_i, thp
    bow *= 16.0 * fw * (1.0 - fw) * fv * (1.0 - fv)
    del fw, fv

    # ---------------- sheet-space textures (they move and compress with the paper)
    ns = int(math.ceil(sheet * k)) + 8
    fine = _blur(rng.standard_normal((ns, ns)).astype(f32), 0.8)
    fine /= float(fine.std()) + 1e-9
    mid = _noise(rng, (ns // 40, ns // 40), (ns, ns))
    mid /= float(mid.std()) + 1e-9
    cock = _noise(rng, (4, 4), (ns, ns))
    cock /= float(np.abs(cock).max()) + 1e-9
    fib = Image.new("L", (ns, ns), 128)
    dr = ImageDraw.Draw(fib)
    for _ in range(3200):
        x0 = rng.uniform(0, ns); y0 = rng.uniform(0, ns)
        ang = rng.uniform(0, math.pi)
        ln = rng.uniform(6, 20) * k * 0.5
        bend = rng.uniform(-0.6, 0.6)
        pts = []
        for s in range(4):
            f = s / 3.0
            aa = ang + bend * (f - 0.5)
            pts.append((x0 + math.cos(aa) * ln * f, y0 + math.sin(aa) * ln * f))
        dr.line(pts, fill=int(128 + rng.choice([-1, 1]) * rng.uniform(25, 60)), width=1)
    # pencil: the layout ticks on the flat top and left margins
    pen = Image.new("L", (ns, ns), 0)
    pd = ImageDraw.Draw(pen)
    pw = max(1, int(round(0.95 * k)))
    for i in range(1, nu):
        uc = i * a_ - 0.5 * v0
        ln = rng.uniform(7.0, 11.0)
        y0 = rng.uniform(2.5, 4.0)
        dx = math.tan(math.radians(rng.normal(0.0, 2.5))) * ln
        x0 = uc + rng.normal(0.0, 0.35)
        pd.line([(x0 * k, y0 * k), ((x0 + dx) * k, (y0 + ln) * k)], fill=int(rng.uniform(150, 215)), width=pw)
    for j in range(1, nv):
        vc = j * s0
        ln = rng.uniform(7.0, 11.0)
        x0 = rng.uniform(2.5, 4.0)
        dy = math.tan(math.radians(rng.normal(0.0, 2.5))) * ln
        y0 = vc + rng.normal(0.0, 0.35)
        pd.line([(x0 * k, y0 * k), ((x0 + ln) * k, (y0 + dy) * k)], fill=int(rng.uniform(150, 215)), width=pw)
    tex = np.stack([fine, mid, cock,
                    (np.array(fib, dtype=f32) - 128.0) / 128.0,
                    np.array(pen, dtype=f32) / 255.0], 0)
    del fine, mid, cock, fib, pen
    t_fine, t_mid, t_cock, t_fib, t_pen = _gather(tex, uu * k, vv * k)
    del tex

    # ---------------- height field (working px)
    zw = (4.5 * np.exp(-((sheet - uu) ** 2 + vv ** 2) * (1.0 / (2 * 130.0 ** 2)))
          + 2.6 * np.exp(-(uu ** 2 + (sheet - vv) ** 2) * (1.0 / (2 * 110.0 ** 2)))
          + 1.0 * np.exp(-(uu ** 2 + vv ** 2) * (1.0 / (2 * 100.0 ** 2))))
    del uu, vv
    zw += 2.8 * (0.5 + 0.5 * t_cock)        # the sheet never lies quite flat
    del t_cock
    zw *= 1.0 - _sstep(0.05, 0.40, foldamt)       # folded valleys rest on the table
    z = zg + (0.6 + zw + bow + 0.12 * crease) * k + (0.018 * t_fine + 0.035 * t_mid)
    del zg, zw, bow, t_mid, crease
    z = (z * mask).astype(f32)

    # normals (creases rounded by a ~1 working-px blur)
    zs = _blur(z, 0.9)
    zy, zx = np.gradient(zs)
    nz = (1.0 / np.sqrt(zx * zx + zy * zy + 1.0)).astype(f32)
    nx = -zx * nz
    ny = -zy * nz
    del zx, zy
    lam = np.clip(nx * lx + ny * ly + nz * lz, 0.0, None)
    skyf = 0.70 + (0.30 / dn) * (nx * dsx + ny * dsy + nz * dsz)

    # ---------------- cast shadows: horizon scan along the exact image diagonal
    # (scanned on the same rounded surface the normals come from, so ridges agree)
    kmax = int(float(zs.max()) / (te * SQ2)) + 4
    best = np.full(z.shape, -1.0, f32)
    tmp = np.empty(z.shape, f32)
    for s in range(1, kmax + 1):
        t = tmp[s:, s:]
        np.subtract(zs[:-s, :-s], zs[s:, s:], out=t)
        t *= 1.0 / (s * SQ2)
        np.maximum(best[s:, s:], t, out=best[s:, s:])
    del tmp, zs
    rsun = math.radians(0.55)
    vsun = 1.0 - _sstep(math.tan(elev - rsun), math.tan(elev + rsun), best)
    del best

    # ---------------- window: mullion (vertical: shadow along the light azimuth) + transom
    cx, cy = 480.0 * k, 580.0 * k
    phi = math.radians(-5.0)
    shift = z * (1.0 / (te * SQ2))
    xg = np.arange(wd, dtype=f32)[None, :]
    yg = np.arange(hd, dtype=f32)[:, None]
    p0x = xg + shift - cx
    p0y = yg + shift - cy
    del shift
    hw_t, pen_t, hw_m = 15.0 * k, 4.0 * k, 15.0 * k
    d = np.abs(-math.sin(phi) * p0x + math.cos(phi) * p0y)
    win = 1.0 - _sstep(hw_t - pen_t, hw_t + pen_t, d)
    halo = 1.0 - _sstep(hw_t, hw_t + 75.0 * k, d)     # skylight through the window is cut too
    pm = (3.0 + 0.004 * np.clip((p0x + p0y) / (SQ2 * k) + 800.0, 0.0, 2000.0)) * k
    d = np.abs(p0x - p0y) * (1.0 / SQ2)
    del p0x, p0y
    win = np.maximum(win, 1.0 - _sstep(hw_m - pm, hw_m + pm, d))
    halo = 1.0 - 0.20 * np.maximum(halo, 1.0 - _sstep(hw_m, hw_m + 75.0 * k, d))
    del d, pm
    vsun *= 1.0 - win

    # paper-thickness rim: cut edges that face the sun catch a thin line of light
    gmy, gmx = np.gradient(mask)
    edge = np.sqrt(gmx * gmx + gmy * gmy)
    rim = np.clip(edge * 1.3, 0.0, 1.0) * np.clip((gmx + gmy) / (SQ2 * (edge + 1e-6)), 0.0, 1.0) * vsun
    del gmx, gmy, edge, win

    # ---------------- ambient occlusion, contact shadow
    ao = np.clip(1.0 - (0.022 / k) * np.maximum(_blur(z, 12.0 * k) - z, 0.0), 0.5, 1.0)
    ao *= np.clip(1.0 - (0.05 / k) * np.maximum(_blur(z, 3.0 * k) - z, 0.0), 0.6, 1.0)
    sh = int(2 * k)
    ao *= 1.0 - 0.30 * _blur(np.roll(np.roll(mask, sh, 0), sh, 1), 3.0 * k) * (1.0 - mask)
    ao *= halo
    del halo
    del z

    # ---------------- one-bounce interreflection across the valleys
    esun = (lam * vsun * mask).astype(f32)
    th_h = np.sqrt(nx * nx + ny * ny) + 1e-6
    ux = nx / th_h
    uy = ny / th_h
    del th_h, nx, ny
    acc = np.zeros_like(esun)
    for r, wt in ((7.0, 0.3), (14.0, 0.4), (22.0, 0.3)):
        sx = np.clip(xg + (r * k) * ux, 0, wd - 1).astype(np.int32)
        sy = np.clip(yg + (r * k) * uy, 0, hd - 1).astype(np.int32)
        acc += wt * esun[sy, sx]
        del sx, sy
    del ux, uy
    tilt = (1.0 - nz) * mask
    del nz
    bounce = _blur(0.40 * tilt * acc, 2.0 * k) * mask
    del acc
    # warm light thrown onto the table by the raised, sunlit facets
    bounce += _blur(esun * tilt, 9.0 * k) * 0.9 * (1.0 - mask)
    del esun, tilt

    # ---------------- paper albedo modulation: fibre, creases, pencil
    sig = 0.75 * k
    prof = np.exp(-(d_zig / sig) ** 2)
    del d_zig
    ptint = (1.0 + 0.015 * t_fine + 0.03 * t_fib) * (1.0 - (0.05 + 0.10 * foldamt) * np.where(mountain, 0.0, prof))
    ptint *= 1.0 - 0.03 * np.exp(-(d_row / sig) ** 2)
    whiten = (0.04 + 0.12 * foldamt) * np.where(mountain, prof, 0.0)
    del prof, d_row, mountain, foldamt, t_fib
    graph = np.clip(t_pen * (0.62 + 0.25 * np.clip(t_fine, -1.0, 1.0)), 0.0, 1.0)
    del t_pen, t_fine

    # exposure, window falloff and the highlight shoulder are applied at 2x; the 2x2 box
    # resolve cannot ring, so bright paper never throws a dark halo onto the dark wood
    yy = (np.arange(hd, dtype=f32)[:, None] / hd - 0.40) ** 2
    xx = (np.arange(wd, dtype=f32)[None, :] / wd - 0.42) ** 2
    gain = expo * (1.0 - 0.45 * (xx + yy))
    del xx, yy
    knee = 0.80
    chans = []
    mp = np.maximum(mask, 0.85 * rim)
    for c in range(3):
        alb = paper[c] * ptint
        alb += (0.98 - alb) * whiten
        alb += (0.30 - alb) * graph
        alb = mp * alb + (1.0 - mp) * wal[c]
        irr = sun[c] * (lam * vsun + 0.55 * rim) + (sky[c] * skyf + amb[c]) * ao + (sun[c] * paper[c]) * bounce
        alb *= irr
        del irr
        alb *= gain
        hiv = alb > knee
        alb[hiv] = knee + (1.0 - knee) * (1.0 - np.exp(-(alb[hiv] - knee) / (1.0 - knee)))
        del hiv
        im = Image.fromarray(alb.astype(f32), "F").resize((width, height), Image.BOX)
        del alb
        chans.append(np.array(im, dtype=f32))
        wal[c] = None
    img = np.clip(np.stack(chans, -1), 0.0, 1.0)

    # sRGB, grain
    out = _srgb(img) * 255.0
    out += rng.normal(0.0, 1.1, (height, width, 1)) + rng.normal(0.0, 0.4, (height, width, 3))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)
