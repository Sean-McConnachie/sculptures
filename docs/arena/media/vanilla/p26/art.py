"""One Day, Burned Seven Times.

A cyanotype exposed for one whole day (21 June, latitude 51.5 N) under eight glass
marbles.  Seven clear marbles acted as burning glasses; one milk-glass marble did not.
Everything below is computed: the sun's path, a ray trace of a unit ball lens
(n = 1.52) at every minute of the day, the shadow fans, the burn, the paper.

Scale invariance: a sphere of radius R resting on paper casts the same shadow and
focuses the same light in units of R, so the optics are traced once for a unit
sphere and resampled for every marble.

Picture constants (chosen by looking, stated here so the record can be checked):
- burn threshold T = traced peak irradiance at sun elevation 31 deg (~7x beam);
- a passing cumulus passes no direct beam (the shoulder focus is ~1600x beam, so a
  thinner cloud would not interrupt the burn); clouds 07:56-08:52, 09:52-11:05 and
  15:16-16:10 give visible gaps of about 42, 32 and 43 px on A;
- char colour follows log10 of the dose above threshold, which spans four decades;
- a full day of open sky prints at density 0.70; burning ignores heat conduction,
  so small marbles burn as readily as large ones.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ----------------------------------------------------------------------------- sun
LAT, DEC = 51.5, 23.44           # latitude, solar declination on 21 June
N_GLASS = 1.52
T_START, T_END = 270, 1170       # 04:30 .. 19:30 solar time, minutes
T_MOVE = 13 * 60 + 35            # someone moves marble B
CLOUDS = [(476, 532), (592, 665), (916, 970)]   # 07:56-08:52, 09:52-11:05, 15:16-16:10
CLOUD_BEAM = 0.0                 # a thick cumulus passes no direct beam (sky light remains)
TH_EXPO = 12.0                   # shadows traced for sun elevation >= 12 deg
TH_BURN = 27.0                   # burn grid traced for >= 27 deg (nothing burns below T_THETA)
T_THETA = 31.0                   # burn threshold = traced peak irradiance at this elevation
HOLE_LOG = 3.68                  # log10 of the dose that burns through to the backing

# ----------------------------------------------------------------------------- unit grids
PITCH = 0.0105                   # ray lattice pitch (R units) in the plane normal to the sun
DU, UE0, UE1, VE0, VE1 = 0.02, -6.0, 6.0, -2.5, 2.5          # exposure grid (u east, v north)
DF, UF0, UF1, VF0, VF1 = 0.006, -2.6, 2.6, -1.0, 0.9         # burn grid

# ----------------------------------------------------------------------------- marbles
# name: (x, y, R) at 1x, y down.  B is moved at 13:35 to B2.  D is opaque milk glass.
MARBLES = {
    "A": (512, 742, 150),
    "B": (236, 330, 74),
    "C": (748, 236, 53),
    "G": (676, 424, 46),
    "E": (872, 560, 41),
    "F": (150, 560, 36),
    "H": (392, 150, 26),
}
B_MOVED = (276, 388)
MILK = (512, 352, 50)

LUT_PTS = [(0.0, (236, 233, 222)), (0.35, (122, 168, 206)), (0.70, (24, 62, 128)), (1.0, (8, 28, 70))]
SLATE = np.array([38, 40, 46], np.float32)


# ============================================================================= helpers
def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _gblur(a, s):
    """Separable Gaussian blur of a 2-D float array (edge padded)."""
    if s < 0.3:
        return a
    a = np.asarray(a, np.float32)
    if s > 6.0:
        k = int(s // 3)
        h, w = a.shape
        hh, ww = (h // k) * k, (w // k) * k
        small = a[:hh, :ww].reshape(hh // k, k, ww // k, k).mean(axis=(1, 3))
        small = _gblur(small, s / k)
        im = Image.fromarray(small.astype(np.float32), "F").resize((w, h), Image.BILINEAR,
                                                                   box=(0, 0, w / k, h / k))
        return np.asarray(im, np.float32)
    r = int(3.0 * s + 0.5)
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-x * x / (2 * s * s))
    k /= k.sum()
    h, w = a.shape
    p = np.pad(a, ((r, r), (0, 0)), mode="edge")
    out = np.zeros_like(a)
    for i in range(2 * r + 1):
        out += k[i] * p[i:i + h]
    p = np.pad(out, ((0, 0), (r, r)), mode="edge")
    out = np.zeros_like(a)
    for i in range(2 * r + 1):
        out += k[i] * p[:, i:i + w]
    return out


def _vnoise(rng, h, w, cy, cx):
    """Smooth value noise, unit std, with feature size cy x cx pixels."""
    gh, gw = int(h / cy) + 4, int(w / cx) + 4
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    im = Image.fromarray(g, "F").resize((w, h), Image.BICUBIC, box=(1.0, 1.0, 1.0 + w / cx, 1.0 + h / cy))
    a = np.asarray(im, np.float32)
    return (a - a.mean()) / (a.std() + 1e-6)


def _sample(m, u0, v0, d, u, v, outside):
    """Bilinear gather of map m (rows = v, cols = u, cell centres at u0+(i+.5)d)."""
    ny, nx = m.shape
    fx = (u - u0) / d - 0.5
    fy = (v - v0) / d - 0.5
    inside = (fx >= 0) & (fx <= nx - 1) & (fy >= 0) & (fy <= ny - 1)
    fx = np.clip(fx, 0, nx - 1.0001)
    fy = np.clip(fy, 0, ny - 1.0001)
    ix = fx.astype(np.int32)
    iy = fy.astype(np.int32)
    tx = (fx - ix).astype(np.float32)
    ty = (fy - iy).astype(np.float32)
    flat = m.ravel()
    i0 = iy * nx + ix
    top = flat[i0] * (1 - tx) + flat[i0 + 1] * tx
    bot = flat[i0 + nx] * (1 - tx) + flat[i0 + nx + 1] * tx
    out = top * (1 - ty) + bot * ty
    return np.where(inside, out, np.float32(outside)).astype(np.float32)


# ============================================================================= sun
def _sun(tmin):
    h = np.radians(15.0 * (np.asarray(tmin, np.float64) / 60.0 - 12.0))
    phi, dec = math.radians(LAT), math.radians(DEC)
    se = -math.cos(dec) * np.sin(h)
    sn = math.cos(phi) * math.sin(dec) - math.sin(phi) * math.cos(dec) * np.cos(h)
    su = math.sin(phi) * math.sin(dec) + math.cos(phi) * math.cos(dec) * np.cos(h)
    return se, sn, su


def _meinel(su):
    am = 1.0 / np.maximum(su, 1e-3)
    return 0.7 ** (am ** 0.678)


def _cloud(tmin):
    f = np.ones_like(tmin)
    ramp = 1.5                                   # 90 s cosine ramps
    for a, b in CLOUDS:
        x = np.clip((tmin - (a - ramp / 2)) / ramp, 0, 1)
        y = np.clip(((b + ramp / 2) - tmin) / ramp, 0, 1)
        c = np.minimum(0.5 - 0.5 * np.cos(np.pi * x), 0.5 - 0.5 * np.cos(np.pi * y))
        f = f * (1 - (1 - CLOUD_BEAM) * c)
    return f


# ============================================================================= tracer
def _ray_pool(rng, n):
    """Lattices of rays over the unit disc (normal to the sun), each with a random offset.

    Each ray is described in its meridional plane: the exit point (ze along the beam,
    re radial) and the deviation psi toward the axis, plus the two-surface Fresnel weight.
    """
    g = np.arange(-1.0 - PITCH, 1.0 + PITCH, PITCH)
    pool = []
    for _ in range(n):
        ox, oy = rng.uniform(0, PITCH, 2)
        a = (g[None, :] + ox) * np.ones((g.size, 1))
        b = (g[:, None] + oy) * np.ones((1, g.size))
        a, b = a.ravel(), b.ravel()
        r2 = a * a + b * b
        m = r2 < 1.0
        a, b, r2 = a[m], b[m], r2[m]
        rho = np.sqrt(r2)
        inc = np.arcsin(rho)
        ref = np.arcsin(rho / N_GLASS)
        psi = 2.0 * (inc - ref)
        ze, re = np.cos(2 * ref - inc), np.sin(2 * ref - inc)
        ci, ct = np.cos(inc), np.cos(ref)
        rs = ((ci - N_GLASS * ct) / (ci + N_GLASS * ct)) ** 2
        rp = ((ct - N_GLASS * ci) / (ct + N_GLASS * ci)) ** 2
        tr = 1.0 - 0.5 * (rs + rp)
        safe = np.maximum(rho, 1e-9)
        al = np.where(rho > 0, a / safe, 1.0)
        be = np.where(rho > 0, b / safe, 0.0)
        f32 = np.float32
        pool.append(tuple(x.astype(f32) for x in (al, be, ze, re, np.cos(psi), np.sin(psi), tr * tr)))
    return pool


def _hits(ray, gam, se, sn, su):
    """Paper hits (u east, v north) of one lattice for the sun vector (se, sn, su)."""
    al, be, ze, re, cp, sp, w = ray
    st = np.float32(su)
    ctt = math.hypot(se, sn)
    ax, ay = -se / ctt, -sn / ctt             # anti-sun horizontal unit vector
    cg, sg = np.float32(math.cos(gam)), np.float32(math.sin(gam))
    a2 = al * cg - be * sg
    b2 = al * sg + be * cg
    ct = np.float32(ctt)
    den = cp * st + sp * b2 * ct
    num = 1.0 - ze * st + re * b2 * ct        # exit height
    ok = den > 1e-4
    ell = num / np.where(ok, den, 1.0)
    m = re - ell * sp
    xp = (ze + ell * cp) * ct + m * b2 * st
    yp = m * a2
    u = xp * np.float32(ax) - yp * np.float32(ay)
    v = xp * np.float32(ay) + yp * np.float32(ax)
    return u[ok], v[ok], w[ok]


def _deposit(acc, u, v, w, u0, v0, d, pad):
    """Bincount rays into a sub-box of grid acc; returns (box slice, counts) or None."""
    ny, nx = acc.shape
    iu = np.floor((u - u0) / d).astype(np.int32)
    iv = np.floor((v - v0) / d).astype(np.int32)
    m = (iu >= 0) & (iu < nx) & (iv >= 0) & (iv < ny)
    if not m.any():
        return None
    iu, iv, w = iu[m], iv[m], w[m]
    x0, x1 = max(int(iu.min()) - pad, 0), min(int(iu.max()) + pad + 1, nx)
    y0, y1 = max(int(iv.min()) - pad, 0), min(int(iv.max()) + pad + 1, ny)
    bw, bh = x1 - x0, y1 - y0
    c = np.bincount((iv - y0) * bw + (iu - x0), weights=w, minlength=bw * bh).reshape(bh, bw)
    return (slice(y0, y1), slice(x0, x1)), c.astype(np.float32)


def _blur121(c):
    p = np.pad(c, 1, mode="constant")
    p = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]


def _calibrate(pool, rng):
    """Peak traced irradiance (x beam) against elevation; T = the value at T_THETA."""
    table = {}
    for th in (24, 27, 29, 31, 33, 36, 40, 44, 46, 48, 52, 56, 60):
        r = math.radians(th)
        su, se, sn = math.sin(r), math.cos(r), 0.0       # sun in the east (any azimuth will do)
        ib = _meinel(su) / _meinel(math.sin(math.radians(61.94)))
        peaks = []
        for k in range(4):
            u, v, w = _hits(pool[k], rng.uniform(0, 2 * math.pi), se, sn, su)
            tmp = np.zeros((400, 900), np.float32)
            res = _deposit(tmp, u, v, w * (PITCH * PITCH / (DF * DF)), -2.7, -1.2, DF, 2)
            peaks.append(float(_blur121(res[1]).max()))
        table[th] = ib * float(np.mean(peaks))
    return table


def _trace(rng):
    pool = _ray_pool(rng, 16)
    table = _calibrate(pool, rng)
    ks = sorted(table)
    thr = float(np.exp(np.interp(T_THETA, ks, [math.log(table[k]) for k in ks])))
    print("peak irradiance (x beam) by elevation:",
          ", ".join(f"{k}:{table[k]:.1f}" for k in ks), f"| T = {thr:.2f} at {T_THETA} deg")

    nue, nve = int(round((UE1 - UE0) / DU)), int(round((VE1 - VE0) / DU))
    nuf, nvf = int(round((UF1 - UF0) / DF)), int(round((VF1 - VF0) / DF))
    ue = (UE0 + (np.arange(nue) + 0.5) * DU).astype(np.float32)
    ve = (VE0 + (np.arange(nve) + 0.5) * DU).astype(np.float32)
    UG, VG = np.meshgrid(ue, ve)
    R2P1 = UG * UG + VG * VG + 1.0

    shade = [np.zeros((nve, nue), np.float32) for _ in range(2)]    # beam lost to shadow
    light = [np.zeros((nve, nue), np.float32) for _ in range(2)]    # traced light (x beam)
    burn = [np.zeros((nvf, nuf), np.float32) for _ in range(2)]
    wsum = [0.0, 0.0]

    tm = np.arange(T_START, T_END + 1, 1.0) + rng.uniform(-0.5, 0.5, T_END - T_START + 1)
    se_a, sn_a, su_a = _sun(tm)
    ib_a = _meinel(su_a) / _meinel(np.float64(math.sin(math.radians(90 - LAT + DEC))))
    cl_a = _cloud(tm)
    th_a = np.degrees(np.arcsin(su_a))
    k_ray = PITCH * PITCH
    for j in range(tm.size):
        th = th_a[j]
        if th < TH_EXPO:
            continue
        half = 0 if tm[j] < T_MOVE else 1
        se, sn, su = float(se_a[j]), float(sn_a[j]), float(su_a[j])
        beam = float(ib_a[j] * cl_a[j])
        wt = beam * su
        wsum[half] += wt
        # --- shadow of the unit sphere (bounding box of the shadow ellipse)
        ctt = math.hypot(se, sn)
        ax, ay = -se / ctt, -sn / ctt
        tu, tv = -se / su, -sn / su
        hx = math.hypot(ax / su, ay) + 0.05
        hy = math.hypot(ay / su, ax) + 0.05
        i0 = max(int((tu - hx - UE0) / DU), 0)
        i1 = min(int((tu + hx - UE0) / DU) + 2, nue)
        k0 = max(int((tv - hy - VE0) / DU), 0)
        k1 = min(int((tv + hy - VE0) / DU) + 2, nve)
        if wt > 0 and i1 > i0 and k1 > k0:
            ug, vg = UG[k0:k1, i0:i1], VG[k0:k1, i0:i1]
            dot = ug * np.float32(se) + vg * np.float32(sn) - np.float32(su)
            sh = (R2P1[k0:k1, i0:i1] - dot * dot < 1.0) & (dot < 0)
            shade[half][k0:k1, i0:i1] += np.float32(wt) * sh
        if beam <= 1e-6:
            continue
        # --- traced light through the lens
        u, v, w = _hits(pool[int(rng.integers(len(pool)))], rng.uniform(0, 2 * math.pi), se, sn, su)
        res = _deposit(light[half], u, v, w * np.float32(beam * k_ray / (DU * DU)), UE0, VE0, DU, 0)
        if res is not None:
            light[half][res[0]] += res[1]
        if th >= TH_BURN:
            res = _deposit(burn[half], u, v, w * np.float32(beam * k_ray / (DF * DF)), UF0, VF0, DF, 2)
            if res is not None:
                h = _blur121(res[1]) - np.float32(thr)
                burn[half][res[0]] += np.maximum(h, 0)
    wt_all = wsum[0] + wsum[1]
    pexp = []
    for half in range(2):
        p = (wsum[half] - shade[half] + light[half]) / wt_all
        pexp.append(p.astype(np.float32))
    milk = (wt_all - shade[0] - shade[1]) / wt_all
    # feather the outer 0.5 R of the exposure grid back to open paper
    edge = np.minimum(np.minimum(UG - UE0, UE1 - UG), np.minimum(VG - VE0, VE1 - VG))
    fe = _smooth(0.0, 0.5, edge).astype(np.float32)
    opens = [wsum[0] / wt_all, wsum[1] / wt_all]
    for half in range(2):
        pexp[half] = opens[half] + fe * (pexp[half] - opens[half])
    milk = 1.0 + fe * (_gblur(milk, 0.15 / DU) - 1.0)
    return dict(pre=pexp[0], post=pexp[1], milk=milk.astype(np.float32), opens=opens,
                qpre=burn[0], qpost=burn[1], thr=thr, table=table, qnorm=1.0)


# ============================================================================= paper
def _lut():
    d = np.linspace(0, 1, 1024)
    pts = np.array([p for p, _ in LUT_PTS])
    cols = np.array([c for _, c in LUT_PTS], np.float64) / 255.0
    lin = np.where(cols <= 0.04045, cols / 12.92, ((cols + 0.055) / 1.055) ** 2.4)
    out = np.stack([np.interp(d, pts, lin[:, c]) for c in range(3)], 1)
    # soften the knots so no Mach bands appear in the fans
    k = np.exp(-np.arange(-40, 41) ** 2 / (2 * 14.0 ** 2))
    k /= k.sum()
    pad = np.pad(out, ((40, 40), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, c], k, mode="valid") for c in range(3)], 1)
    srgb = np.where(out <= 0.0031308, out * 12.92, 1.055 * out ** (1 / 2.4) - 0.055)
    return (srgb * 255.0).astype(np.float32)


def _fibres(rng, w, h, n, lo, hi):
    """Short curled fibres drawn on a neutral L layer; returns (-1..1) field."""
    im = Image.new("L", (w, h), 128)
    dr = ImageDraw.Draw(im)
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        ang = rng.uniform(0, 2 * math.pi)
        seg = int(rng.integers(4, 9))
        step = rng.uniform(lo, hi) / seg
        pts = [(x, y)]
        for _ in range(seg):
            ang += rng.normal(0, 0.35)
            x += step * math.cos(ang)
            y += step * math.sin(ang)
            pts.append((x, y))
        val = int(128 + (rng.uniform(40, 90) if rng.random() < 0.65 else -rng.uniform(25, 60)))
        dr.line(pts, fill=val, width=1 if rng.random() < 0.8 else 2)
    im = im.filter(ImageFilter.GaussianBlur(0.7))
    return (np.asarray(im, np.float32) - 128.0) / 128.0


def _coating(rng, W, H, s):
    """Brushed coating coverage (0..1).  Left and right ends of the horizontal brush
    strokes break into dry-brush bristle streaks; top and bottom edges wobble gently."""
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    cov = np.ones((H, W), np.float32)
    for side in (0, 1):
        base = ((56 if side == 0 else 968) * s
                + 7 * s * _vnoise(rng, H, 1, 55 * s, 1)[:, 0] + 2.5 * s * _vnoise(rng, H, 1, 9 * s, 1)[:, 0])
        d = (xx - base[:, None]) if side == 0 else (base[:, None] - xx)
        # bristle streak length per row (exponential, clumped by a slow 'dryness')
        n = int(H / (4.0 * s)) + 2
        ln = rng.exponential(1.0, n).astype(np.float32) ** 1.5
        ln = np.asarray(Image.fromarray(ln[:, None], "F").resize((1, H), Image.BICUBIC,
                                                                box=(0, 0, 1, H / (4.0 * s))), np.float32)[:, 0]
        dry = 0.5 + 0.5 * np.tanh(2.0 * _vnoise(rng, H, 1, 30 * s, 1)[:, 0] + 0.3)
        L = (np.maximum(ln, 0) * (0.12 + 1.4 * dry) * 10.0 * s)[:, None]
        frac = np.clip(-d / np.maximum(L, 1.0), 0.0, 1.0)
        brk = _vnoise(rng, H, W, 1.6 * s, 14 * s)
        on = _smooth(-0.25, 0.25, brk + 1.1 - 2.0 * frac)            # streaks break up toward the tips
        reach = _smooth(-1.0 * s, 1.0 * s, d + L)                     # inside the streak's length
        streak = reach * on * (0.55 + 0.45 * (1.0 - frac))
        body = _smooth(-0.8 * s, 0.8 * s, d)
        cov *= np.maximum(body, streak)
    for side in (0, 1):
        wob = _vnoise(rng, 1, W, 1, 80 * s)[0] * 0.7 + _vnoise(rng, 1, W, 1, 14 * s)[0] * 0.3
        edge = (52 if side == 0 else 972) * s + 5 * s * wob
        d = (yy - edge[None, :]) if side == 0 else (edge[None, :] - yy)
        cov *= _smooth(-1.0 * s, 1.0 * s, d)
    return cov


# ============================================================================= render
BAND = 256                        # rows (at 2x) composited at a time, to keep memory low
LQ = [0.2, 0.75, 1.3, 1.85, 2.35, 2.8, 3.15]                   # log10 dose knots
RAMP = np.array([(214, 184, 132), (200, 154, 90), (176, 120, 64), (128, 78, 42), (78, 46, 28),
                 (38, 26, 19), (24, 17, 14)], np.float32)     # tan > amber > umber > char
ALPHA = [0.0, 0.4, 0.82, 0.97, 1.0, 1.0, 1.0]


def _rect(cx, cy, R, u0, u1, v0, v1, S, W, H):
    xa, xb = max(int((cx + u0 * R) * S), 0), min(int((cx + u1 * R) * S) + 1, W)
    ya, yb = max(int((cy - v1 * R) * S), 0), min(int((cy - v0 * R) * S) + 1, H)
    return (ya, yb, xa, xb) if (xa < xb and ya < yb) else None


def _uv(ya, yb, xa, xb, cx, cy, R, S):
    X = (np.arange(xa, xb, dtype=np.float32) + 0.5) / S
    Y = (np.arange(ya, yb, dtype=np.float32) + 0.5) / S
    u = np.broadcast_to(((X - cx) / R)[None, :], (yb - ya, xb - xa))
    v = np.broadcast_to((-(Y - cy) / R)[:, None], (yb - ya, xb - xa))
    return u, v


def _overlap(r, y0, y1):
    if r is None:
        return None
    ya, yb = max(r[0], y0), min(r[1], y1)
    return (ya, yb, r[2], r[3]) if ya < yb else None


def render(width, height, seed):
    rng = np.random.default_rng(seed)
    S = 2
    W, H = width * S, height * S
    sc = width / 1024.0

    maps = _trace(rng)

    # --------------------------------------------------------------- where each marble prints
    pall = maps["pre"] + maps["post"]
    qall = maps["qpre"] + maps["qpost"]
    f_pre = (T_MOVE - T_START) / float(T_END - T_START)
    expo, skies, burns = [], [], []

    def prefilter(qm, R):                       # anti-alias the dose map for small marbles
        cells = 1.0 / (S * R * DF)
        return _gblur(qm, 0.42 * cells - 0.25) if cells > 1.2 else qm

    for name, (x, y, R) in MARBLES.items():
        x, y, R = x * sc, y * sc, R * sc
        places = [(x, y, pall, 1.0, qall, 1.0)]
        if name == "B":                         # moved at 13:35: morning maps here, afternoon there
            x2, y2 = B_MOVED[0] * sc, B_MOVED[1] * sc
            places = [(x, y, maps["pre"], maps["opens"][0], maps["qpre"], f_pre),
                      (x2, y2, maps["post"], maps["opens"][1], maps["qpost"], 1.0 - f_pre)]
        rs = [_rect(px, py, R, UE0, UE1, VE0, VE1, S, W, H) for px, py, *_ in places]
        rs = [r for r in rs if r is not None]
        union = (min(r[0] for r in rs), max(r[1] for r in rs), min(r[2] for r in rs), max(r[3] for r in rs))
        expo.append((union, [(pm, op, px, py) for px, py, pm, op, _, _ in places], R))
        for px, py, _, _, qm, wgt in places:
            skies.append((_rect(px, py, R, -4, 4, -4, 4, S, W, H), px, py, R, wgt))
            burns.append((_rect(px, py, R, UF0, UF1, VF0, VF1, S, W, H), prefilter(qm, R), px, py, R))
    x, y, R = MILK[0] * sc, MILK[1] * sc, MILK[2] * sc
    expo.append((_rect(x, y, R, UE0, UE1, VE0, VE1, S, W, H), [(maps["milk"], 1.0, x, y)], R))
    skies.append((_rect(x, y, R, -4, 4, -4, 4, S, W, H), x, y, R, 1.0))

    # --------------------------------------------------------------- paper and coating fields
    fib = _fibres(rng, W, H, int(1300 * sc * sc), 14 * S, 60 * S)
    cov = _coating(rng, W, H, S)
    tooth = _vnoise(rng, H, W, 2.2 * S, 2.2 * S) * 0.6 + _vnoise(rng, H, W, 5.0 * S, 4.0 * S) * 0.4
    lumf = np.zeros_like(tooth)
    lumf[1:, 1:] = 0.05 * (tooth[1:, 1:] - tooth[:-1, :-1])        # tooth lit from the upper left
    streak = 0.75 * _vnoise(rng, H, W, 11 * S, 340 * S) + 0.25 * _vnoise(rng, H, W, 2.5 * S, 150 * S)
    # sensitizer sits unevenly: brush streaks, blotchy coating, the paper's tooth and fibres
    mottle = 0.7 * _vnoise(rng, H, W, 28 * S, 34 * S) + 0.3 * _vnoise(rng, H, W, 9 * S, 9 * S)
    dmod = ((0.9875 + 0.0125 * np.tanh(streak)) * (1.0 + 0.013 * mottle)
            * (1.0 + 0.04 * np.clip(-fib, -1, 1) + 0.028 * tooth) * cov)
    del streak, tooth, mottle
    grain = _gblur(rng.standard_normal((H, W), dtype=np.float32), 0.8)
    lumf += 0.012 * grain / (grain.std() + 1e-6)
    del grain
    lumf += 0.006 * _vnoise(rng, H, W, 90 * S, 90 * S) + 0.018 * fib * (1.0 - cov)
    fine = _vnoise(rng, H, W, 1.2 * S, 1.2 * S)
    fibn = np.clip(0.8 * np.clip(fib, -1, 1) + 0.5 * fine + 0.4 * _vnoise(rng, H, W, 5 * S, 5 * S), -2, 2)
    # the burn spreads along paper fibres (a fixed physical size): one pixel-space warp
    # field roughens every marble's char edge the same way
    wx = (0.6 * _vnoise(rng, H, W, 2.0 * S, 2.0 * S) + 0.8 * _vnoise(rng, H, W, 6 * S, 6 * S)) * (0.75 * S)
    wy = (0.6 * _vnoise(rng, H, W, 2.0 * S, 2.0 * S) + 0.8 * _vnoise(rng, H, W, 6 * S, 6 * S)) * (0.75 * S)
    lut = _lut()

    # --------------------------------------------------------------- pass 1: print and dose
    rgb = np.zeros((H, W, 3), np.float32)
    lq = np.zeros((H, W), np.float32)
    lraw = np.zeros((H, W), np.float32)
    for y0 in range(0, H, BAND):
        y1 = min(y0 + BAND, H)
        ratio = np.ones((y1 - y0, W), np.float32)
        sky = np.ones((y1 - y0, W), np.float32)
        for r, parts, R in expo:
            o = _overlap(r, y0, y1)
            if o is None:
                continue
            ya, yb, xa, xb = o
            tot = 0.0
            for pm, op, px, py in parts:
                u, v = _uv(ya, yb, xa, xb, px, py, R, S)
                tot = tot + _sample(pm, UE0, VE0, DU, u, v, op)
            ratio[ya - y0:yb - y0, xa:xb] *= np.maximum(tot, 0.0)
        for r, px, py, R, wgt in skies:                 # skylight occluded around each contact
            o = _overlap(r, y0, y1)
            if o is None:
                continue
            ya, yb, xa, xb = o
            u, v = _uv(ya, yb, xa, xb, px, py, R, S)
            sky[ya - y0:yb - y0, xa:xb] *= 1.0 - 0.8 * 0.46 * wgt * np.exp(-(u * u + v * v) / 2.12)
        E = 0.85 * ratio + 0.15 * sky
        dens = np.clip((1.0 - np.exp(-1.204 * E)) * dmod[y0:y1], 0.0, 1.0)
        band = lut[(dens * 1023).astype(np.int32)]
        bron = (0.35 * _smooth(4.0, 30.0, E) * cov[y0:y1])[..., None]     # over-exposure bronzing
        rgb[y0:y1] = band * (1 - bron) + np.array([64, 56, 44], np.float32) * bron
        q = np.zeros((y1 - y0, W), np.float32)
        for r, qm, px, py, R in burns:
            o = _overlap(r, y0, y1)
            if o is None:
                continue
            ya, yb, xa, xb = o
            u, v = _uv(ya, yb, xa, xb, px, py, R, S)
            k = np.float32(1.0 / (S * R))
            q[ya - y0:yb - y0, xa:xb] += _sample(qm, UF0, VF0, DF, u + wx[ya:yb, xa:xb] * k,
                                                 v - wy[ya:yb, xa:xb] * k, 0.0)
        # char response: the dose above threshold spans four decades (arm tips ~1, crown
        # ~3600, shoulder focus ~6000), so the scorch follows log10(Q), modulated by the
        # fibres: tan from ~2, amber ~20, umber ~150, char ~600, burn-through ~4000
        lraw[y0:y1] = np.log10(np.maximum(q / maps["qnorm"], 1e-6))
        lq[y0:y1] = lraw[y0:y1] + 0.07 * fibn[y0:y1]
    del dmod, cov, fibn, wx, wy, ratio, sky, E, dens, band, bron, q

    # --------------------------------------------------------------- full-res burn masks
    alp = np.interp(lq, LQ, ALPHA).astype(np.float32)
    halo = np.clip(_gblur(alp, 1.3 * S) - alp, 0, 1) * 0.22       # heat browns the paper beyond
    tchar = _smooth(2.4, 3.1, lq).astype(np.float32)
    rel = (0.8 * _vnoise(rng, H, W, 4.0 * S, 5.0 * S) + 0.35 * _vnoise(rng, H, W, 1.5 * S, 1.5 * S)) * tchar
    lit = np.zeros_like(rel)
    lit[2:, 2:] = rel[2:, 2:] - rel[:-2, :-2]                      # blistered char, lit from upper left
    del rel
    # burn-through follows the raw dose (the focus line), only lightly roughened
    hole = ((lraw + 0.04 * _vnoise(rng, H, W, 3 * S, 3 * S)) > HOLE_LOG).astype(np.uint8) * 255
    del lraw
    him = Image.fromarray(hole, "L")
    del hole
    holef = np.asarray(him.filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255.0
    shadow = np.zeros_like(holef)
    shadow[3:, 3:] = holef[:-3, :-3]
    shadow = np.clip(holef - shadow, 0, 1)                         # upper-left wall shades the backing
    lip = np.zeros_like(holef)
    lip[:-2, :-2] = holef[2:, 2:]
    lip = np.clip(holef - lip, 0, 1)                               # lower-right cut edge catches light

    # --------------------------------------------------------------- pass 2: burn and surface
    out = np.zeros((H, W, 3), np.uint8)
    tint = np.array([1.0, 0.92, 0.85], np.float32)
    for y0 in range(0, H, BAND):
        y1 = min(y0 + BAND, H)
        b = rgb[y0:y1]
        l = lq[y0:y1]
        col = np.stack([np.interp(l, LQ, RAMP[:, c]) for c in range(3)], -1).astype(np.float32)
        tc = tchar[y0:y1]
        col += ((2.5 * fine[y0:y1] + 9.0 * np.clip(lit[y0:y1], -1, 2)) * tc)[..., None] * tint
        h = halo[y0:y1, :, None]
        b = b * (1 - h) + np.array([190, 156, 104], np.float32) * h
        a = alp[y0:y1, :, None]
        b = b * (1 - a) + col * a
        hf = holef[y0:y1, :, None]
        backing = (SLATE * (1 + 0.06 * fine[y0:y1, :, None]) * (1 - 0.5 * shadow[y0:y1, :, None])
                   + lip[y0:y1, :, None] * np.array([30, 26, 22], np.float32))
        b = b * (1 - hf) + backing * hf
        b = b * (1.0 + lumf[y0:y1] * (1.0 - holef[y0:y1]))[..., None]
        out[y0:y1] = np.clip(b + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB").resize((width, height), Image.LANCZOS)
