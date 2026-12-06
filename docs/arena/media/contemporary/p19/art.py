"""One Collision, True Scale.

A negative astronomical plate of one real orbital collision (Cosmos 2251's
orbit: circular, 790 km, 74 deg) drawn at true scale (380 px per Earth radius
at 1024 px).  1500 fragments get an isotropic delta-v kick, are turned into
Kepler ellipses, and are then carried forward in time by the secular J2
precession of node and perigee.  Ten epochs, 0 to 45 months: the day of the
accident inks all ~1460 surviving paths in burnt umber; each later epoch inks
a seeded sample of 160 paths, drifting to blue graphite.  Kicks are capped at
280 m/s so every apogee stays on the plate (the fastest 2% are drawn in a
faint warm ink of their own).  Ink is per drawn length, saturating per epoch,
with a soft pigment shoulder overall.
"""
import math

import numpy as np
from PIL import Image

R_E = 6378.137          # km
MU = 398600.4418        # km^3/s^2
J2 = 1.08263e-3
ALT = 790.0             # km, Cosmos 2251 / Iridium 33
INC = math.radians(74.0)
VIEW_EL = math.radians(35.0)

PAPER = np.array([241, 239, 233], np.float32) / 255.0
DISC = np.array([247, 246, 242], np.float32) / 255.0
SEPIA = np.array([98, 56, 32], np.float32) / 255.0
GRAPHITE = np.array([40, 54, 72], np.float32) / 255.0
LIMB = np.array([70, 72, 76], np.float32) / 255.0

N_FRAG = 1500
N_EPOCH = 10
N_SAMP = 3600
DV_TAIL_LO = 160.0   # m/s
DV_MAX = 280.0       # m/s
LATE_COUNT = 160
C_SAT = 60.0
C_SAT0 = 22.0
EPOCH0_GAIN = 1.4
TAIL_GAIN = 0.6
C_TAIL = 10.0
LATE_GAIN = 6.5
OD_MAX = 1.5
TAIL_INK = np.array([150, 92, 60], np.float32) / 255.0

# view basis: viewer 35 deg above the equator, looking at the centre
V_DIR = np.array([math.cos(VIEW_EL), 0.0, math.sin(VIEW_EL)])
E_X = np.array([0.0, 1.0, 0.0])
E_Y = np.array([-math.sin(VIEW_EL), 0.0, math.cos(VIEW_EL)])


def _orbit_point(om, u, inc):
    om, u = np.broadcast_arrays(om, u)
    co, so, cu, su, ci, si = np.cos(om), np.sin(om), np.cos(u), np.sin(u), math.cos(inc), math.sin(inc)
    r = np.stack([co * cu - so * su * ci, so * cu + co * su * ci, su * si], -1)
    t = np.stack([-co * su - so * cu * ci, -so * su + co * cu * ci, cu * si], -1)
    return r, t


def _find_parent():
    """Coarse grid search for node and collision argument of latitude:
    plane tilted 25 deg from edge-on, collision 75 deg from the view
    direction on the front hemisphere, at about 4 o'clock."""
    om = np.radians(np.arange(0.0, 360.0, 0.5))[:, None]
    u = np.radians(np.arange(0.0, 360.0, 0.5))[None, :]
    h = np.stack([math.sin(INC) * np.sin(om), -math.sin(INC) * np.cos(om),
                  math.cos(INC) + 0 * om], -1)[:, 0, :]
    hv = h @ V_DIR
    r, _ = _orbit_point(om, u, INC)
    rv = r @ V_DIR
    ang = np.degrees(np.arctan2(r @ E_Y, r @ E_X))
    cost = (50 * (np.abs(hv)[:, None] - math.cos(math.radians(65))) ** 2
            + 50 * (rv - math.cos(math.radians(75))) ** 2
            + ((ang + 32.0) / 180.0) ** 2)
    k = np.unravel_index(np.argmin(cost), cost.shape)
    return float(om[k[0], 0]), float(u[0, k[1]])


def _fragments(rng):
    om0, u0 = _find_parent()
    a0 = R_E + ALT
    rhat, that = _orbit_point(np.array(om0), np.array(u0), INC)
    r0 = rhat * a0
    v0 = that * math.sqrt(MU / a0)

    d = rng.normal(size=(N_FRAG, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    mag = 80.0 * np.exp(0.7 * rng.normal(size=N_FRAG))
    tail = rng.random(N_FRAG) < 0.02
    mag[tail] = np.exp(rng.uniform(math.log(DV_TAIL_LO), math.log(DV_MAX), int(tail.sum())))
    # at true scale a kick above ~280 m/s would throw the apogee off the plate
    mag = np.minimum(mag, DV_MAX)
    v = v0[None, :] + d * (mag[:, None] / 1000.0)
    r = np.broadcast_to(r0, v.shape)

    h = np.cross(r, v)
    hn = np.linalg.norm(h, axis=1)
    v2 = (v * v).sum(1)
    rv = (r * v).sum(1)
    ev = ((v2 - MU / a0)[:, None] * r - rv[:, None] * v) / MU
    e = np.linalg.norm(ev, axis=1)
    a = 1.0 / (2.0 / a0 - v2 / MU)
    inc = np.arccos(h[:, 2] / hn)
    om = np.arctan2(h[:, 0], -h[:, 1])
    nvec = np.stack([np.cos(om), np.sin(om), np.zeros_like(om)], -1)
    cosw = (nvec * ev).sum(1) / e
    w = np.arccos(np.clip(cosw, -1, 1))
    w = np.where(ev[:, 2] < 0, 2 * math.pi - w, w)

    keep = a * (1 - e) > R_E + 200.0
    a, e, inc, om, w, tail = a[keep], e[keep], inc[keep], om[keep], w[keep], tail[keep]
    n = np.sqrt(MU / a ** 3)
    p = a * (1 - e * e)
    k = n * J2 * (R_E / p) ** 2
    om_dot = -1.5 * k * np.cos(inc)
    w_dot = 0.75 * k * (5 * np.cos(inc) ** 2 - 1)
    return dict(a=a, e=e, inc=inc, om=om, w=w, om_dot=om_dot, w_dot=w_dot, tail=tail)


def _epoch_span(fr):
    """45 months, or 6 years if the node spread is still too small."""
    for months in (45.0, 72.0):
        t = months / 12.0 * 365.25 * 86400.0
        d = (fr["om_dot"] - fr["om_dot"].mean()) * t
        rbar = abs(np.exp(1j * d).mean())
        std = math.degrees(math.sqrt(-2 * math.log(max(rbar, 1e-12))))
        if std >= 100.0:
            break
    return t


def _gauss_blur(img, sigma):
    rad = max(1, int(math.ceil(3.5 * sigma)))
    x = np.arange(-rad, rad + 1, dtype=np.float32)
    ker = np.exp(-0.5 * (x / sigma) ** 2)
    ker /= ker.sum()
    out = np.zeros_like(img)
    p = np.pad(img, ((0, 0), (rad, rad)))
    for j, kv in enumerate(ker):
        out += kv * p[:, j:j + img.shape[1]]
    p = np.pad(out, ((rad, rad), (0, 0)))
    out2 = np.zeros_like(img)
    for j, kv in enumerate(ker):
        out2 += kv * p[j:j + img.shape[0], :]
    return out2


def _splat_orbits(idx, fr, t, size, scale, cosE, sinE, dE):
    """Bilinear-splat whole visible paths of the given fragments; weight =
    drawn length in supersampled px."""
    W = size
    acc = np.zeros(W * W, np.float64)
    c = (W - 1) / 2.0
    R_px = R_E * scale
    for s in range(0, len(idx), 200):
        j = idx[s:s + 200]
        a = fr["a"][j][:, None]
        e = fr["e"][j][:, None]
        inc = fr["inc"][j]
        om = fr["om"][j] + fr["om_dot"][j] * t
        w = fr["w"][j] + fr["w_dot"][j] * t
        b = a * np.sqrt(1 - e * e)
        co, so, cw, sw, ci, si = np.cos(om), np.sin(om), np.cos(w), np.sin(w), np.cos(inc), np.sin(inc)
        P = np.stack([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si], -1)
        Q = np.stack([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si], -1)
        # merged perifocal->view 3x2 matrix
        px_P, px_Q = (P @ E_X)[:, None], (Q @ E_X)[:, None]
        py_P, py_Q = (P @ E_Y)[:, None], (Q @ E_Y)[:, None]
        pz_P, pz_Q = (P @ V_DIR)[:, None], (Q @ V_DIR)[:, None]
        xp = a * (cosE[None, :] - e)
        yp = b * sinE[None, :]
        X = (px_P * xp + px_Q * yp) * scale
        Y = (py_P * xp + py_Q * yp) * scale
        Z = pz_P * xp + pz_Q * yp
        vis = (Z > 0) | (X * X + Y * Y > R_px * R_px)
        # a pen line: ink per unit of drawn (projected) length, so the tight
        # turns of edge-on ellipses do not blot
        dX = px_Q * b * cosE[None, :] - px_P * a * sinE[None, :]
        dY = py_Q * b * cosE[None, :] - py_P * a * sinE[None, :]
        ds = np.sqrt(dX * dX + dY * dY) * (dE * scale)
        fx = c + X
        fy = c - Y
        m = vis & (fx >= 0) & (fx < W - 1) & (fy >= 0) & (fy < W - 1)
        fx, fy, wt = fx[m], fy[m], ds[m]
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        tx = fx - x0
        ty = fy - y0
        base = y0 * W + x0
        n = W * W
        acc += np.bincount(base, wt * (1 - tx) * (1 - ty), n)
        acc += np.bincount(base + 1, wt * tx * (1 - ty), n)
        acc += np.bincount(base + W, wt * (1 - tx) * ty, n)
        acc += np.bincount(base + W + 1, wt * tx * ty, n)
    return acc.reshape(W, W).astype(np.float32)


def render(width, height, seed):
    rng = np.random.default_rng(seed)
    SS = 2
    size = max(width, height) * SS
    scale = 380.0 / 1024.0 * width * SS / R_E      # ss px per km
    R_px = R_E * scale

    fr = _fragments(rng)
    nf = len(fr["a"])
    t_end = _epoch_span(fr)

    E = np.linspace(0, 2 * math.pi, N_SAMP, endpoint=False)
    cosE, sinE = np.cos(E), np.sin(E)
    dE = 2 * math.pi / N_SAMP

    OD = np.zeros((size, size, 3), np.float32)
    tail = fr["tail"]
    a_tail = -np.log(TAIL_INK / PAPER)
    for k in range(N_EPOCH):
        f = k / (N_EPOCH - 1)
        t = t_end * f
        if k == 0:
            idx = np.arange(nf)
        else:
            idx = np.sort(rng.choice(nf, LATE_COUNT, replace=False))
        core, fast = idx[~tail[idx]], idx[tail[idx]]
        sigma = 1.2 + (0.6 - 1.2) * f
        ink = SEPIA * (1 - f) + GRAPHITE * f
        a_k = -np.log(ink / PAPER)
        s_k = (1.0 - 0.5 * f) * (EPOCH0_GAIN if k == 0 else LATE_GAIN)
        c_k = C_SAT0 if k == 0 else C_SAT
        D = _splat_orbits(core, fr, t, size, scale, cosE, sinE, dE)
        D = _gauss_blur(D, sigma) * (math.sqrt(2 * math.pi) * sigma)
        OD += (s_k * (1 - np.exp(-D / c_k)))[..., None] * a_k[None, None, :]
        if len(fast):
            # the fastest fragments keep a faint warm tint of the event
            D = _splat_orbits(fast, fr, t, size, scale, cosE, sinE, dE)
            D = _gauss_blur(D, 0.8) * (math.sqrt(2 * math.pi) * 0.8)
            OD += (TAIL_GAIN * (1 - np.exp(-D / C_TAIL)))[..., None] * a_tail[None, None, :]
    # paper cannot go blacker than the pigment allows: soft shoulder
    OD = OD_MAX * (1 - np.exp(-OD / OD_MAX))

    # paper, grain, disc
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = (size - 1) / 2.0
    X = (xx - c) / R_px
    Y = (c - yy) / R_px
    rr = np.sqrt(X * X + Y * Y)
    grain = _gauss_blur(rng.normal(0, 2.0 / 255.0, (size, size)).astype(np.float32), 0.7)
    img = np.broadcast_to(PAPER, (size, size, 3)).copy()
    inside = np.clip((1.0 - rr) * R_px + 0.5, 0, 1)        # antialiased coverage
    nz = np.sqrt(np.clip(1 - rr * rr, 0, 1))
    sun = np.array([-0.62, 0.55, 0.56])
    sun /= np.linalg.norm(sun)
    lam = X * sun[0] + Y * sun[1] + nz * sun[2]
    night = np.clip((0.15 - lam) / 0.55, 0, 1)
    night = night * night * (3 - 2 * night)
    disc = DISC[None, None, :] * (1 - 0.08 * night)[..., None]
    img = img * (1 - inside[..., None]) + disc * inside[..., None]
    img += grain[..., None]
    img *= np.exp(-OD)
    # graphite limb line from the signed distance
    dist = (rr - 1.0) * R_px
    lw = np.exp(-0.5 * (dist / 0.9) ** 2) * 0.55
    img = img * (1 - lw[..., None]) + LIMB[None, None, :] * lw[..., None]

    img = np.clip(img, 0, 1)
    chans = [Image.fromarray(img[..., ch].astype(np.float32), "F").resize((width, height), Image.LANCZOS)
             for ch in range(3)]
    out = np.stack([np.asarray(ch) for ch in chans], -1)
    return np.clip(out, 0, 1)
