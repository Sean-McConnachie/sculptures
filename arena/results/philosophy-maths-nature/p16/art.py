"""Castles in the Air.

A Fata Morgana over a cold dawn sea, computed by tracing light through one stated
temperature profile.  Nothing in the band is drawn as a mirage: an island, a ship and a
lighthouse are placed in the scene and the rays decide what the eye at 6 m sees.

Atmosphere.  T(z) = T_s + dT * sigmoid((z - H(x, y)) / w) over 2 C water, w = 2 m,
H about 40 m; refractivity n - 1 = 7.76e-5 P / T (Smith-Weintraub, dry) with hydrostatic
pressure and the analytic gradient dn/dz = (n - 1) (-g / (R_d T) - T'(z) / T).  A pilot
1-D trace bisects dT (it settles at 9.05 K) until the lower fold caustic at the island's
range sits at 24 m, checks that the fold exists, and sizes the field so the multi-image
zone fills rows 38-65%.  The peak gradient is -1.17e-6 /m, 7.5 times the ducting
threshold 1/R_E.  H wobbles with range x and cross-range y: a slow tilted swell, bicubic
value noise, Kelvin-Helmholtz billows and small turbulent eddies (the shimmer).

Rays.  Heights are measured above the curved sea, so z'' = 1/R_E + n'/n (checked: with
n = 1 a horizontal ray never nears the sea, a ray at the dip angle grazes it at
sqrt(2 h R_E)).  Every supersampled pixel row of 192 azimuth bins is traced with leapfrog
in 50 m steps to 48 km and frozen at its first sea contact.  Each ray records its height
at the island (22 km) and at the ship (34 km), its sea-hit range and grazing angle, the
elevation at which it clears the inversion, its haze optical depth, and per range segment
a signed clearance (lowest height, or the low point of its continuation through the sea)
so that sea/no-sea edges interpolate smoothly between bins.  Rays still ducted at 48 km
are sent to the sea or kept aloft by the first integral of the ray equation.

Compositing is ordered by range: sea, island, sea, ship, sea, sky.  Strata are
band-limited by the local Jacobian |dz/drow| (a table over height and blur).  The sea is
48 wave trains (a low swell and a cat's-paw wind sea) filtered by each pixel's footprint,
the removed slope variance put back by 8-node Gauss-Hermite quadrature; near the eye the
waves hide one another (height-field visibility along each column); light reflected off
the sea is itself tested against the duct (trapped below psi_c = 0.143 deg).  Haze is
Beer-Lambert with an aureole of small-angle forward scattering.  The field is 0.84 deg
square, 1:1 in angle: no anamorphic stretch.
"""
import math

import numpy as np

# ---------------------------------------------------------------- physical constants
R_E = 6.371e6            # earth radius (m)
G0 = 9.80665
R_DRY = 287.05
K_SW = 7.76e-5           # K / hPa
P0 = 1013.25             # hPa
T_SEA = 275.0            # 2 C water, and the air in contact with it
EYE = 6.0                # observer height (m)
H_INV = 40.0             # mean height of the inversion (m)
W_INV = 2.0              # sigmoid scale of the inversion (m)
DT_START = 9.0           # inversion strength (K), refined by the pilot trace
Z_FOLD = 24.0            # pilot target: lower fold height at the island
DX = 50.0                # leapfrog step (m)
X_MAX = 48000.0
X_FAR = 15000.0          # nominal extra range to the sea for rays still ducted at X_MAX
D_ISL = 22000            # island range (m)
D_SHIP = 34000           # ship range (m)
L_EXT = 90000.0          # haze extinction length at the surface (m)
H_HAZE = 300.0           # haze scale height (m)
Z_ESC = 6.0              # a rising ray more than 6 w above the inversion has escaped
Q_ESC = 60.0             # clearance assigned to escaped rays
SIG_SWELL = 1.4          # rms slope of the low swell (deg)
SIG_WIND = 2.0           # rms slope of the wind ripples outside slicks (deg)
S_CURVE = 0.25           # print curve that deepens the mid-tones
AUREOLE = 0.06           # fraction of light forward-scattered into the haze aureole
TURB = 0.07              # rms height of turbulent eddies on the inversion (m)
NB = 192                 # azimuth bins
SS = 2                   # supersampling
CHUNK = 128              # supersampled rows per compositing chunk

BAND_TOP, BAND_BOT = 0.38, 0.65   # rows (fractions) that the multi-image zone fills
ISL_L, ISL_R = 0.36, 0.88         # island extent (fractions of width)
SHIP_L, SHIP_R = 0.08, 0.26       # ship extent


def _lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


# ---------------------------------------------------------------- palette (linear light)
SKY_E = np.radians([0.0, 0.1, 0.25, 0.5, 1.0, 4.0, 10.0])
SKY_C = np.array([_lin(h) for h in ("#F6CDA2", "#EDCFBA", "#CEC4D0", "#B6AEC4", "#7A7F99", "#545B75", "#3A4055")])
HAZE = _lin("#E6C9B2")
SEA_BODY = _lin("#3E4358")
STRATA_A = _lin("#463E5C")
STRATA_B = _lin("#5A5068")
CHALK = _lin("#9A90A2")
BED_SHALE = _lin("#2C2636")
BED_RUST = _lin("#5C4856")
HULL = _lin("#262433")
SUPER = _lin("#DCD5CA")
TOWER = _lin("#ECE6DA")
LANTERN = _lin("#3A3442")
LAMP = _lin("#FFD27A")
BOOT = _lin("#5A2E30")
WINDOW = _lin("#2E2A36")
FUNNEL_BAND = _lin("#8E3A32")


# ---------------------------------------------------------------- atmosphere
def atmosphere(dT):
    """Ray curvature a(u) = 1/R_E + n'/n tabulated over u = z - H (m)."""
    du = 0.004
    u = np.arange(-70.0, 90.0 + du / 2, du)
    sg = 1.0 / (1.0 + np.exp(-u / W_INV))
    T = T_SEA + dT * sg
    dTdz = dT * sg * (1.0 - sg) / W_INV
    nm1 = K_SW * P0 / T
    dndz = nm1 * (-G0 / (R_DRY * T) - dTdz / T)
    acc = 1.0 / R_E + dndz / (1.0 + nm1)
    return float(u[0]), du, acc.astype(np.float32), u, acc


def duct_critical(tabfull):
    """Critical slope at the sea surface: light leaving the sea below it stays in the duct.

    From the first integral of z'' = a(z):  e^2 = psi^2 + 2 * int_0^z a dz.
    """
    u0, du, _, u, acc = tabfull
    z = u + H_INV
    m = z >= 0
    I = np.cumsum(acc[m]) * du
    return math.sqrt(max(-2.0 * I.min(), 0.0)), float(acc[m][0])


def check_curvature():
    """Sign check with n = 1 (z'' = +1/R_E): a horizontal ray from the eye never comes
    near the sea, a ray launched at the dip angle -sqrt(2h/R_E) grazes it at sqrt(2hR_E)."""
    a = 1.0 / R_E
    dip = -math.sqrt(2 * EYE / R_E)
    z = np.array([EYE, EYE]); s = np.array([0.0, dip]) + 0.5 * a * DX
    zmin = z.copy(); xmin = np.zeros(2)
    for i in range(1, 400):
        z = z + s * DX; s = s + a * DX
        m = z < zmin; zmin[m] = z[m]; xmin[m] = i * DX
    assert zmin[0] >= EYE - 1e-9, "horizontal ray must never approach the sea"
    assert abs(zmin[1]) < 0.01 and abs(xmin[1] - math.sqrt(2 * EYE * R_E)) < 60, "dip ray must graze at sqrt(2hR)"


# ---------------------------------------------------------------- the trace
def trace(alpha, Hcol, tab, marks, kappa0, itab=None):
    """Leapfrog (kick-drift) trace of every (bin, alpha) ray.

    alpha (nr,) launch elevations; Hcol (nsteps+1, nb) the inversion height met by each
    bin at each step; marks: object ranges, which split the path into segments.
    Returns flat (nb*nr,) arrays, bin-major.
    """
    u0, du, acc = tab
    inv_du = np.float32(1.0 / du)
    u0 = np.float32(u0)
    nmax = len(acc) - 1
    nsteps = Hcol.shape[0] - 1
    nb = Hcol.shape[1]
    nr = len(alpha)
    N = nb * nr
    nseg = len(marks) + 1

    out = {
        "status": np.zeros(N, np.int8),            # 0 trapped at X_MAX, 1 sea, 2 escaped
        "seg": np.full(N, -1, np.int8),            # path segment of the sea hit
        "d_hit": np.zeros(N, np.float32),
        "g_hit": np.zeros(N, np.float32),
        "tau": np.zeros(N, np.float32),            # optical depth to the end of the ray
        "e_esc": np.zeros(N, np.float32),
    }
    for q in range(nseg):
        out[f"q{q}"] = np.full(N, Q_ESC, np.float32)
    for m in marks:
        out[f"z{m}"] = np.full(N, np.nan, np.float32)
        out[f"t{m}"] = np.zeros(N, np.float32)
    mark_step = {int(round(m / DX)): m for m in marks}
    seg_end = [float(m) for m in marks] + [X_MAX + X_FAR]

    ids = np.arange(N, dtype=np.int32)
    b = (ids // nr).astype(np.int32)
    z = np.full(N, EYE, np.float32)
    zmin = z.copy()
    k = np.clip(((z - Hcol[0][b] - u0) * inv_du).astype(np.int32), 0, nmax)
    s = (np.tile(alpha, nb) + 0.5 * DX * acc[k]).astype(np.float32)
    tau = np.zeros(N, np.float32)
    done = np.zeros(N, bool)
    dxf = np.float32(DX)
    bdx = np.float32(DX / L_EXT)
    ih = np.float32(-1.0 / H_HAZE)
    zesc = np.float32(Z_ESC * W_INV)
    seg = 0
    for i in range(1, nsteps + 1):
        z += s * dxf
        np.minimum(zmin, z, out=zmin)
        Hi = Hcol[i][b]
        k = ((z - Hi - u0) * inv_du).astype(np.int32)
        np.clip(k, 0, nmax, out=k)
        a = acc[k]
        tau += bdx * np.exp(z * ih)
        hit = z <= 0.0
        if hit.any():
            hit &= ~done
            if hit.any():
                j = ids[hit]
                zh = z[hit]; sh = s[hit]
                zp = zh - sh * dxf
                frac = zp / np.maximum(zp - zh, 1e-9)
                out["d_hit"][j] = (i - 1 + frac) * DX
                out["g_hit"][j] = -sh
                out["tau"][j] = tau[hit] - bdx * (1 - frac)
                out["status"][j] = 1
                out["seg"][j] = seg
                # signed clearance: the lowest point of the ray continued through the
                # sea (a parabola of curvature kappa0) before the segment ends
                dh_ = (i - 1 + frac) * DX
                rem = np.minimum(np.maximum(seg_end[seg] - dh_, 0.0), -sh / kappa0)
                out[f"q{seg}"][j] = sh * rem + 0.5 * kappa0 * rem * rem
                done |= hit
        esc = (z > Hi + zesc) & (s > 0)
        esc &= ~done
        if esc.any():
            j = ids[esc]
            out["e_esc"][j] = s[esc] + 0.5 * a[esc] * dxf
            out["tau"][j] = tau[esc]
            out["status"][j] = 2
            out[f"q{seg}"][j] = zmin[esc]
            done |= esc
        if i in mark_step:
            m = mark_step[i]
            live = ~done
            out[f"z{m}"][ids[live]] = z[live]
            out[f"t{m}"][ids[live]] = tau[live]
            out[f"q{seg}"][ids[live]] = zmin[live]
            zmin[:] = z
            seg += 1
        s += a * dxf
        if i == nsteps:
            keep = ~done
            j = ids[keep]
            out["tau"][j] = tau[keep]
            out["e_esc"][j] = 0.0
            out[f"q{seg}"][j] = zmin[keep]
            if itab is not None and len(j):
                # Rays still in the duct: the first integral of z'' = a(z) says whether
                # each will come down to the sea (E > 0) and at what grazing angle.
                zk, sk, bk = z[keep], s[keep], b[keep]
                Hk = Hcol[nsteps][bk]
                ia = np.clip(((zk - Hk - u0) * inv_du).astype(np.int32), 0, nmax)
                i0 = np.clip(((-Hk - u0) * inv_du).astype(np.int32), 0, nmax)
                E = 0.5 * sk * sk - (itab[ia] - itab[i0])
                down = E > 0
                jd = j[down]
                out["status"][jd] = 1
                out["seg"][jd] = seg
                out["d_hit"][jd] = X_MAX + X_FAR
                out["g_hit"][jd] = np.sqrt(2.0 * E[down])
                out["tau"][jd] = tau[keep][down] + X_FAR / L_EXT
                out[f"q{seg}"][j] = np.where(down, -E / kappa0, np.minimum(zmin[keep], -E / kappa0))
            break
        if i % 16 == 0:
            keep = ~done
            if keep.sum() < 0.85 * len(keep):
                ids, b, z, s, tau, zmin = ids[keep], b[keep], z[keep], s[keep], tau[keep], zmin[keep]
                done = done[keep]
            if len(ids) == 0:
                break
    return out


def pilot(dT, alpha, marks):
    tabfull = atmosphere(dT)
    ns = int(round(max(marks) / DX)) + 1
    Hc = np.full((ns + 1, 1), H_INV, np.float32)
    return trace(alpha.astype(np.float32), Hc, tabfull[:3], marks, 1.0 / R_E)


def folds(zr):
    """Indices of the local extrema (fold caustics) of z(alpha) among valid samples."""
    ok = np.isfinite(zr)
    sgn = np.sign(np.diff(np.where(ok, zr, 0.0)))
    return np.where(ok[1:-1] & ok[2:] & ok[:-2] & (sgn[1:] * sgn[:-1] < 0))[0] + 1


def autoframe():
    """Pilot 1-D trace at the mean inversion height.

    Bisect dT until the lower fold at the island range sits at Z_FOLD (the cliff's
    strata then lie inside the triple-image zone), require that the fold exists, and
    size the field so the island's multi-image zone fills rows 38-65%.
    """
    alpha = np.radians(np.linspace(-0.15, 0.45, 3001))
    lo, hi = 6.0, 12.0
    dT = DT_START
    for _ in range(12):
        r = pilot(dT, alpha, (D_ISL,))
        zr = r[f"z{D_ISL}"]
        f = folds(zr)
        if len(f) < 2:          # no fold yet: strengthen the inversion
            lo = dT; dT = 0.5 * (dT + hi)
            continue
        zmin = zr[f[-1]]
        if abs(zmin - Z_FOLD) < 0.2:
            break
        if zmin > Z_FOLD:
            lo = dT
        else:
            hi = dT
        dT = 0.5 * (lo + hi)
    zr = r[f"z{D_ISL}"]
    f = folds(zr)
    assert len(f) >= 2, "no fold: the inversion does not make a Fata Morgana"
    ok = np.isfinite(zr)
    a_lo = alpha[np.argmax(ok)]                        # lowest ray that reaches the island
    above = np.where(ok & (zr > 45.0) & (np.arange(len(zr)) > f[-1]))[0]
    a_hi = alpha[above[0]]                             # upper image passes 45 m
    V = (a_hi - a_lo) / (BAND_BOT - BAND_TOP)
    a_top = a_hi + BAND_TOP * V
    return dT, V, a_top, float(zr[f[0]]), float(zr[f[-1]])


# ---------------------------------------------------------------- noise and fields
def bicubic_noise(rng, X, Y, sx, sy, n=64):
    """Seeded bicubic (Catmull-Rom) value noise at (X/sx, Y/sy), roughly unit variance."""
    g = rng.standard_normal((n, n))
    u = X / sx + n / 2
    v = Y / sy + n / 2
    iu = np.floor(u).astype(int); fu = u - iu
    iv = np.floor(v).astype(int); fv = v - iv

    def w(t):
        return (((-t + 2) * t - 1) * t / 2, ((3 * t - 5) * t * t + 2) / 2,
                ((-3 * t + 4) * t + 1) * t / 2, (t - 1) * t * t / 2)
    wu = w(fu); wv = w(fv)
    out = np.zeros(np.broadcast(u, v).shape)
    for a in range(4):
        for c in range(4):
            out += wu[a] * wv[c] * g[(iu + a - 1) % n, (iv + c - 1) % n]
    return out * 1.6


def inversion_height(rng, x, y):
    """H(x, y): mean + tilted swell + Kelvin-Helmholtz billows (crests nearly along the
    line of sight, the wind blowing across it) + bicubic value noise."""
    H = H_INV + 0.6 * np.sin(2 * np.pi * (y / 260.0 + x / 7000.0) + rng.uniform(0, 2 * np.pi))
    for lam, amp in ((23.0, 0.1), (37.0, 0.09)):
        Lx = rng.choice([-1.0, 1.0]) * rng.uniform(4000, 9000)
        H = H + amp * np.cos(2 * np.pi * (y / lam + x / Lx) + rng.uniform(0, 2 * np.pi))
    H = H + 0.35 * bicubic_noise(rng, x, y, 4000.0, 160.0)
    # small turbulent eddies on the interface: the shimmer of a real mirage
    for _ in range(14):
        lam = math.exp(rng.uniform(math.log(3.0), math.log(14.0)))
        Lx = rng.choice([-1.0, 1.0]) * rng.uniform(300.0, 2500.0)
        H = H + TURB * (lam / 8.0) ** 0.5 / 14 ** 0.5 * 1.4 * np.cos(
            2 * np.pi * (y / lam + x / Lx) + rng.uniform(0, 2 * np.pi))
    return H


# ---------------------------------------------------------------- sky
def sky(e, warm):
    """Sky radiance by escape elevation e (rad); warmer toward the off-frame sun."""
    e = np.clip(e, 0.0, SKY_E[-1])
    out = np.empty(e.shape + (3,), np.float32)
    for c in range(3):
        out[..., c] = np.interp(e, SKY_E, SKY_C[:, c])
    g = warm * (0.35 + 0.65 * np.exp(-e / math.radians(0.3)))     # the glow hugs the horizon
    out[..., 0] *= 1 + 0.13 * g
    out[..., 1] *= 1 + 0.045 * g
    out[..., 2] *= 1 - 0.06 * g
    return out


# ---------------------------------------------------------------- scene geometry
def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Island:
    """A ridge of layered sea stacks about 170 m long, ending in a lighthouse on a lower
    eastern shoulder.  Its crest is built around the two fold heights: stack tops just
    above the upper fold, gaps that bottom out just under it (slits), between the folds
    (spires) or below the lower fold (columns seen only once)."""

    def __init__(self, rng, y0, y1, zmax, zmin):
        self.y0, self.y1 = y0, y1
        L = y1 - y0
        self.L = L
        self.ylh = y0 + 0.9 * L            # lighthouse axis
        kinds = ["slit", "spire", "slit", "low", "spire", "slit", "spire", "low", "slit", "spire",
                 "slit", "spire", "low", "slit"]
        rng.shuffle(kinds)
        self.gaps = []
        pos = y0 + rng.uniform(14, 17)
        n = 0
        while pos < self.ylh - 15:
            kind = kinds[n % len(kinds)]
            if kind == "slit":
                g = (pos, zmax - rng.uniform(1.2, 4.0), rng.uniform(0.9, 1.8))
            elif kind == "spire":
                g = (pos, zmin + rng.uniform(0.6, 6.0), rng.uniform(1.3, 2.6))
            else:
                g = (pos, rng.uniform(11.0, zmin - 3.0), rng.uniform(2.0, 3.6))
            self.gaps.append(g)
            pos += rng.uniform(8.0, 14.0)
            n += 1
        self.tops = zmax + rng.uniform(-0.3, 3.2, len(self.gaps) + 1)
        self.gpos = np.array([g[0] for g in self.gaps])
        self.ph = rng.uniform(0, 2 * np.pi, 4)
        lam_b = np.exp(rng.uniform(math.log(1.5), math.log(22.0), 24))
        self.but_k = 2 * np.pi / lam_b
        self.but_a = (lam_b / 10.0) ** 0.35 * rng.uniform(0.5, 1.0, 24)
        self.but_p = rng.uniform(0, 2 * np.pi, 24)
        # strata: bed boundaries (m) and a colour per bed, dark and light alternating
        zb = [4.0]
        while zb[-1] < 60:
            zb.append(zb[-1] + rng.uniform(1.3, 3.0))
        self.zb = np.array(zb)
        # mostly mauve-grey mudstone and siltstone of varying tone; a few marker beds
        cols = []
        for i in range(len(zb) + 1):
            t = rng.beta(2.0, 2.0)
            c = STRATA_A * 0.72 + (STRATA_B * 1.22 - STRATA_A * 0.72) * t
            r = rng.random()
            if r < 0.18:
                c = BED_SHALE * rng.uniform(0.9, 1.05)
            elif r < 0.22:
                c = BED_RUST * rng.uniform(0.95, 1.1)
            cols.append(c * rng.uniform(0.85, 1.12) * 0.88)
        self.z_chalk = 0.5 * (zmin + zmax) - 1.5
        # a marker: a dark shale bed right above the chalk, so up and down can be told apart
        a_, b_ = self.z_chalk + 0.7, self.z_chalk + 2.7
        zb_old = np.array(zb)
        zb_new = np.sort(np.array([z for z in zb if not (a_ < z < b_)] + [a_, b_]))
        mids = np.concatenate([[zb_new[0] - 1], 0.5 * (zb_new[1:] + zb_new[:-1]), [zb_new[-1] + 1]])
        cols = [BED_SHALE * 0.85 if a_ < m < b_ else cols[int(np.searchsorted(zb_old, m))] for m in mids]
        self.zb = zb_new
        self.bed_cols = np.array(cols, np.float32)
        self.flute_k = 2 * np.pi / rng.uniform(1.6, 4.5, 8)
        self.flute_p = rng.uniform(0, 2 * np.pi, 8)
        self.flute_a = rng.uniform(0.5, 1.0, 8)

    def profile(self, y):
        # stack tops: blend between per-stack heights at the gaps
        seg = np.searchsorted(self.gpos, y)
        top = self.tops[np.clip(seg, 0, len(self.tops) - 1)]
        p = top + 0.35 * np.sin(y * 0.9 + self.ph[0]) + 0.25 * np.sin(y * 2.3 + self.ph[1])
        for pos, bottom, width in self.gaps:
            g = np.exp(-(((y - pos) / width) ** 4))
            p = p - (p - bottom) * g
        # western end: slopes into the sea; eastern end: the lighthouse shoulder
        west = smoothstep((y - self.y0) / 16.0)
        shoulder = LH_BASE + 0.5 * np.sin(y * 0.45)
        east = smoothstep((self.ylh - 7.0 - y) / 6.0)
        p = shoulder + (p - shoulder) * east
        tip = smoothstep((self.y1 - y) / 7.0)
        p = p * (0.35 + 0.65 * tip)
        p = p * (0.35 + 0.65 * west) - 6.0 * (1 - west)
        return np.where((y > self.y0) & (y < self.y1), p, -10.0)


LH_BASE = 14.0           # the lighthouse shoulder (m)
LH_GALLERY = 23.3        # tower top / gallery
LAMP_Z = (24.0, 25.5)    # the lamp, between the two fold heights
LH_DOME = 26.8


def lighthouse(y, ylh):
    """Lighthouse silhouette top (m), -inf outside."""
    r = np.abs(y - ylh)
    top = np.where(r < 2.7, LH_DOME - 1.0 * (r / 2.7) ** 2, -np.inf)
    return np.where(r < 0.2, LH_DOME + 0.8, top)   # finial


class Ship:
    """A small passenger coaster about 85 m long, seen broadside, bow to the right: black
    hull, a long white superstructure amidships with two rows of windows and a bridge,
    a funnel, masts."""

    def __init__(self, y0, y1):
        self.y0, self.y1 = y0, y1
        self.L = y1 - y0

    def top(self, y):
        t = (y - self.y0) / self.L
        deck = 5.0 + 2.0 * smoothstep((t - 0.84) / 0.08)               # sheer up to the bow
        h = np.where((t > 0.0) & (t < 1.0), deck, -10.0)
        sup = np.where((t > 0.1) & (t < 0.58), 11.0, -10.0)
        sup = np.where((t > 0.2) & (t < 0.55), 13.8, sup)
        fun = np.where((t > 0.27) & (t < 0.32), 17.5, -10.0)
        mast = np.where(np.abs(t - 0.5) < 0.0025, 19.5, -10.0)
        mast = np.where(np.abs(t - 0.9) < 0.0025, 14.0, mast)
        mast = np.where(np.abs(t - 0.07) < 0.002, 10.0, mast)
        return np.maximum.reduce([h, sup, fun, mast]), deck, t

    def colour(self, t, z, deck):
        c = np.repeat(SUPER[None, :], len(t), axis=0)
        hull = z <= deck
        c[hull] = HULL
        c[hull & (z < 0.8)] = BOOT
        c[hull & (np.abs(z - deck + 0.22) < 0.16)] = HULL * 2.4                # sheer strake
        sup = (~hull) & (t > 0.1) & (t < 0.58) & (z < 13.8)
        for zw in (6.6, 9.4):
            c[sup & (np.abs(z - zw) < 0.42) & (np.mod(t * 150.0, 1.0) < 0.6)] = WINDOW
        c[sup & (t > 0.47) & (z > 12.2) & (z < 13.1)] = WINDOW                # bridge windows
        c[sup & (np.abs(z - 11.0) < 0.12)] = SUPER * 0.7                       # deck edge
        fun = (~hull) & (t > 0.27) & (t < 0.32) & (z > 13.8)
        c[fun] = SUPER * 0.9
        c[fun & (z > 15.0) & (z < 16.0)] = FUNNEL_BAND
        c[fun & (z > 16.8)] = HULL
        thin = (~hull) & ~sup & ~fun
        c[thin] = HULL * 1.5                                                    # masts
        return c


# ---------------------------------------------------------------- the sea
class Sea:
    """48 wave trains: a low swell from ahead (25-70 m) and a light wind sea (0.5-12 m)
    heading 70 deg off the line of sight +-60 deg (the wind blows across it), scaled to a
    calm Cox-Munk surface (about 3 deg rms slope), with slicks where short waves are damped."""

    def __init__(self, rng, psi_c):
        nsw, nw = 10, 38
        lam = np.concatenate([np.exp(np.linspace(np.log(22.0), np.log(90.0), nsw)),
                              np.exp(np.linspace(np.log(0.5), np.log(12.0), nw))])
        self.k = 2 * np.pi / lam
        phi = np.concatenate([np.radians(rng.uniform(-22, 22, nsw)), np.radians(70.0 + rng.uniform(-60, 60, nw))])
        self.kr = self.k * np.cos(phi)
        self.kc = self.k * np.sin(phi)
        S2 = np.concatenate([np.full(nsw, math.tan(math.radians(SIG_SWELL)) ** 2 * 2.0 / nsw),
                             (lam[nsw:] / 4.0) ** 0.3])
        S2[nsw:] *= math.tan(math.radians(SIG_WIND)) ** 2 * 2.0 / S2[nsw:].sum()   # sum (ak)^2/2 = sigma^2
        self.a = np.sqrt(S2) / self.k
        self.ph = rng.uniform(0, 2 * np.pi, len(lam))
        self.short = np.where(np.arange(len(lam)) >= nsw, 1.0, 0.0)   # the wind sea dies in glassy patches
        self.slick_g = rng.standard_normal((64, 64))
        gx, gw = np.polynomial.hermite.hermgauss(8)
        self.gx = gx * math.sqrt(2.0)
        self.gw = gw / math.sqrt(math.pi)
        # reflected-sky table over psi (sqrt spacing): colour = A + warm * B
        self.pmax = 0.4
        nl = 4096
        psi = (np.linspace(0, 1, nl) ** 2) * self.pmax
        e = np.sqrt(np.maximum(psi * psi - psi_c * psi_c, 0.0))
        z0 = np.zeros(nl)
        A = sky(e, z0); B = sky(e, z0 + 1.0) - A
        hA = 0.5 * sky(z0, z0) + 0.5 * HAZE; hB = 0.5 * (sky(z0, z0 + 1.0) - sky(z0, z0))
        trapped = (psi <= psi_c)[:, None]
        self.lutA = np.where(trapped, hA, A).astype(np.float32)
        self.lutB = np.where(trapped, hB, B).astype(np.float32)
        self.nl = nl

    def slick(self, d, c):
        """Fraction of glassy water in [0, 1]: ripples come and go in cat's paws."""
        g = self.slick_g
        u = c / 400.0 + d / 5000.0 + 32
        v = d / 140.0 - c / 900.0 + 32
        iu = np.floor(u).astype(int); fu = u - iu
        iv = np.floor(v).astype(int); fv = v - iv
        fu = fu * fu * (3 - 2 * fu); fv = fv * fv * (3 - 2 * fv)
        n = g.shape[0]
        g00 = g[iu % n, iv % n]; g10 = g[(iu + 1) % n, iv % n]
        g01 = g[iu % n, (iv + 1) % n]; g11 = g[(iu + 1) % n, (iv + 1) % n]
        val = (g00 * (1 - fu) + g10 * fu) * (1 - fv) + (g01 * (1 - fu) + g11 * fu) * fv
        return 1.0 - smoothstep((val - 0.25) / 0.45)

    def height(self, d, c, dd, dc):
        """Band-limited surface height (only the wave trains a pixel resolves)."""
        damp = (1.0 - 0.85 * self.slick(d, c)).astype(np.float32)
        eta = np.zeros(d.shape, np.float32)
        ddm, dcm = float(dd.min()), float(dc.min())
        for j in range(len(self.k)):
            if 0.5 * ((self.kr[j] * ddm) ** 2 + (self.kc[j] * dcm) ** 2) > 4.0:
                continue
            F = np.exp(-0.5 * ((self.kr[j] * dd) ** 2 + (self.kc[j] * dc) ** 2)).astype(np.float32)
            amp = np.float32(self.a[j])
            if self.short[j] > 0:
                amp = amp * (1.0 - np.float32(self.short[j]) * (1.0 - damp))
            ph = np.mod(self.kr[j] * d + self.kc[j] * c + self.ph[j], 2 * np.pi).astype(np.float32)
            eta += amp * F * np.cos(ph)
        return eta

    def colour(self, d, c, gam, dd, dc, warm):
        """Mean reflected colour of a pixel footprint (range dd, cross-range dc) centred on
        range d, cross-range c, seen at grazing angle gam.  Pixels are grouped by footprint
        so that wave trains no pixel of a group resolves are folded straight into the
        variance."""
        out = np.empty(d.shape + (3,), np.float32)
        order = np.argsort(dd, kind="stable")
        for sl in np.array_split(order, 8 if len(d) > 4000 else 1):
            if len(sl):
                out[sl] = self._colour(d[sl], c[sl], gam[sl], dd[sl], dc[sl], warm[sl])
        return out

    def _colour(self, d, c, gam, dd, dc, warm):
        d = d.astype(np.float64); c = c.astype(np.float64)
        damp = (1.0 - 0.85 * self.slick(d, c)).astype(np.float32)
        dd = dd.astype(np.float32); dc = dc.astype(np.float32)
        ddm, dcm = float(dd.min()), float(dc.min())
        s = np.zeros(d.shape, np.float32)
        var = np.zeros(d.shape, np.float32)
        for j in range(len(self.k)):
            amp = np.float32(self.a[j] * self.kr[j])
            if self.short[j] > 0:
                amp = amp * (1.0 - np.float32(self.short[j]) * (1.0 - damp))
            if 0.5 * ((self.kr[j] * ddm) ** 2 + (self.kc[j] * dcm) ** 2) > 7.0:
                var += 0.5 * amp * amp
                continue
            F = np.exp(-0.5 * ((self.kr[j] * dd) ** 2 + (self.kc[j] * dc) ** 2))
            ph = np.mod(self.kr[j] * d + self.kc[j] * c + self.ph[j], 2 * np.pi).astype(np.float32)
            s -= amp * F * np.sin(ph)
            var += 0.5 * amp * amp * (1.0 - F * F)
        sd = np.sqrt(var + 1e-14)
        gam = gam.astype(np.float32)
        r0 = np.float32(((1.33 - 1) / 2.33) ** 2)
        acc = np.zeros(d.shape + (3,), np.float32)
        wsum = np.zeros(d.shape, np.float32)
        body = SEA_BODY * 0.75
        scale = np.float32(1.0 / self.pmax)
        for xk, wk in zip(self.gx, self.gw):
            sk = s + sd * np.float32(xk)
            g_s = gam + sk
            vis = np.maximum(g_s, 0.0)                  # projected area facing the eye
            psi = gam + 2.0 * sk                        # reflected elevation at the sea
            cosi = np.clip(g_s, 0, 1)
            RF = r0 + (1 - r0) * (1 - cosi) ** 5
            idx = (np.sqrt(np.clip(psi * scale, 0, 1)) * (self.nl - 1)).astype(np.int32)
            refl = self.lutA[idx] + warm[:, None] * self.lutB[idx]
            col = RF[:, None] * refl + (1 - RF)[:, None] * SEA_BODY
            col = np.where((psi > 0)[:, None], col, body)
            w = np.float32(wk) * vis
            acc += w[:, None] * col
            wsum += w
        return np.where((wsum > 1e-9)[:, None], acc / np.maximum(wsum, 1e-12)[:, None], body)


# ---------------------------------------------------------------- render
def gblur(a, sig):
    """Gaussian blur of an (H, W, 3) image by FFT, with reflected borders."""
    pad = int(4 * sig) + 2
    ap = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    H_, W_ = ap.shape[:2]
    fy = np.fft.fftfreq(H_)[:, None]
    fx = np.fft.rfftfreq(W_)[None, :]
    K = np.exp(-2.0 * (np.pi * sig) ** 2 * (fx * fx + fy * fy))
    o = np.fft.irfft2(np.fft.rfft2(ap, axes=(0, 1)) * K[..., None], s=(H_, W_), axes=(0, 1))
    return o[pad:-pad, pad:-pad].astype(np.float32)


def render(width, height, seed):
    check_curvature()
    Wp, Hp = width * SS, height * SS

    dT, V, a_top, zmax, zmin = autoframe()
    tabfull = atmosphere(dT)
    psi_c, kappa0 = duct_critical(tabfull)

    # pixel grid, 1:1 in angle
    alpha = (a_top - (np.arange(Hp) + 0.5) / Hp * V).astype(np.float32)
    theta_px = (np.arange(Wp) + 0.5 - Wp / 2) / Wp * V
    dth = V / Wp
    th_b = np.linspace(theta_px[0] - 2 * dth, theta_px[-1] + 2 * dth, NB)

    nsteps = int(round(X_MAX / DX))
    xs = np.arange(nsteps + 1) * DX
    X2, TH = np.meshgrid(xs, th_b, indexing="ij")
    Hcol = inversion_height(np.random.default_rng([seed, 1]), X2, X2 * TH).astype(np.float32)
    del X2, TH

    itab = (np.cumsum(tabfull[4]) * tabfull[1]).astype(np.float64)
    r = trace(alpha, Hcol, tabfull[:3], (D_ISL, D_SHIP), kappa0, itab)
    del Hcol

    def grid(name):
        return r.pop(name).reshape(NB, Hp).T.copy()   # (Hp, NB)

    status = grid("status")
    hseg = grid("seg")
    d_hit = grid("d_hit"); g_hit = grid("g_hit")
    tau = grid("tau"); e_esc = grid("e_esc")
    q0 = grid("q0"); q1 = grid("q1"); q2 = grid("q2")
    z_i = grid(f"z{D_ISL}"); t_i = grid(f"t{D_ISL}")
    z_s = grid(f"z{D_SHIP}"); t_s = grid(f"t{D_SHIP}")
    is_esc = status == 2
    hit0 = hseg == 0
    hit1 = hseg == 1
    hit2 = hseg == 2
    # heights at the object ranges; a ray that struck the sea first is continued below it
    # (a parabola of the near-surface curvature) so waterlines interpolate smoothly
    def virtual(D):                   # continue a sea-struck ray as if the sea were not there
        rem = np.maximum(D - d_hit, 0.0)
        return -g_hit * rem + 0.5 * kappa0 * rem * rem
    z_i = np.where(np.isnan(z_i), np.where(is_esc, Q_ESC, virtual(D_ISL)), z_i).astype(np.float32)
    z_s = np.where(np.isnan(z_s), np.where(is_esc, Q_ESC, virtual(D_SHIP)), z_s).astype(np.float32)
    # the separatrix: above it every ray clears the inversion.  Its row is interpolated
    # between bins (the colour on either side is not continuous, so no field can be).
    rows_b = np.arange(Hp)[:, None]
    r_sep = np.argmax(~is_esc, axis=0).astype(np.float32)          # first non-escaped row per bin
    top = rows_b < r_sep[None, :]
    nt = ~top
    ok1 = ~hit0 & nt                  # reached the island range
    ok2 = ~(hit0 | hit1) & nt         # reached the ship range
    sky_ok = (status != 1)

    def drow(q, m):
        """|dq/drow|: central difference, one-sided at the edge of a valid run."""
        fwd = np.zeros_like(q); bwd = np.zeros_like(q)
        fv = np.zeros(q.shape, bool); bv = np.zeros(q.shape, bool)
        fwd[:-1] = q[1:] - q[:-1]; fv[:-1] = m[:-1] & m[1:]
        bwd[1:] = q[1:] - q[:-1]; bv[1:] = m[1:] & m[:-1]
        g = np.where(fv & bv, 0.5 * (fwd + bwd), np.where(fv, fwd, np.where(bv, bwd, 0.0)))
        return np.abs(g).astype(np.float32)

    dz_i = drow(z_i, ok1 & ~is_esc)
    hm = status == 1
    dd_h = drow(d_hit, hm)
    d2 = np.zeros_like(d_hit)
    d2[1:-1] = np.abs(d_hit[2:] - 2 * d_hit[1:-1] + d_hit[:-2])
    okh = hm.copy(); okh[1:-1] &= hm[2:] & hm[:-2]
    dd_h = np.maximum(dd_h, np.where(okh, 0.5 * d2, 0.0))
    dcol = np.zeros_like(d_hit)
    dcol[:, :-1] = np.abs(d_hit[:, 1:] - d_hit[:, :-1]) / ((th_b[1] - th_b[0]) / dth)
    okc = hm.copy(); okc[:, :-1] &= hm[:, 1:]
    dd_h = np.maximum(dd_h, np.where(okc & (dcol < 50.0), dcol, 0.0))
    dd_h = np.where(d_hit > X_MAX, 1e4, dd_h).astype(np.float32)

    # pixel columns -> bins
    fb = (theta_px - th_b[0]) / (th_b[1] - th_b[0])
    b0 = np.clip(np.floor(fb).astype(int), 0, NB - 2)
    fw = (fb - b0).astype(np.float32)[None, :]

    # scene
    island = Island(np.random.default_rng([seed, 2]), (ISL_L - 0.5) * V * D_ISL, (ISL_R - 0.5) * V * D_ISL, zmax, zmin)
    y_isl = theta_px * D_ISL
    p_isl = island.profile(y_isl)
    lh_top = lighthouse(y_isl, island.ylh)
    p_tot = np.maximum(p_isl, lh_top)
    ship = Ship((SHIP_L - 0.5) * V * D_SHIP, (SHIP_R - 0.5) * V * D_SHIP)
    y_shp = theta_px * D_SHIP
    p_shp, deck_s, t_shp = ship.top(y_shp)
    sea = Sea(np.random.default_rng([seed, 3]), psi_c)

    # per-column texture of the cliff
    flute = np.zeros_like(y_isl)
    for kk, pp, aa in zip(island.flute_k, island.flute_p, island.flute_a):
        flute += aa * np.cos(kk * y_isl + pp + 0.6 * np.sin(y_isl / 13.0))
    flute /= np.abs(island.flute_a).sum() * 0.5
    bslope = np.zeros_like(y_isl)
    for kk, aa, pp in zip(island.but_k, island.but_a, island.but_p):
        bslope += aa * np.cos(kk * y_isl + pp)
    bslope /= np.abs(bslope).max()
    bslope = np.tanh(2.2 * bslope)
    grit = np.zeros_like(y_isl)
    gr = np.random.default_rng([seed, 5])
    for _ in range(30):
        kk = 2 * np.pi / math.exp(gr.uniform(math.log(0.35), math.log(3.0)))
        grit += gr.uniform(0.3, 1.0) * np.cos(kk * y_isl + gr.uniform(0, 2 * np.pi))
    grit /= np.abs(grit).max()
    gully = np.zeros_like(y_isl)
    for pos, bottom, wid in island.gaps:
        gully += np.exp(-0.5 * ((y_isl - pos) / (1.6 * wid)) ** 2)
    dip = 0.022 * (y_isl - island.y0)
    zb = island.zb
    dcol_b = np.diff(island.bed_cols, axis=0)
    # band-limited strata as a table over (height, Jacobian blur): each bed edge is a
    # smoothed step of width sb, the chalk bed a gaussian widened by the blur
    SZ0, SDZ, SS0, SDL = -15.0, 0.02, 0.02, math.log(12.0 / 0.02) / 27
    sz_grid = np.arange(SZ0, 76.0, SDZ)
    ss_grid = SS0 * np.exp(SDL * np.arange(28))
    strata_lut = np.empty((len(sz_grid), len(ss_grid), 3), np.float32)
    for jj, sg_ in enumerate(ss_grid):
        sb = math.sqrt(0.1 ** 2 + (0.8 * sg_) ** 2)
        colz = np.repeat(island.bed_cols[:1], len(sz_grid), axis=0).astype(np.float64)
        for zk, dk in zip(zb, dcol_b):
            colz += dk[None, :] * (0.5 * (1 + np.tanh((sz_grid - zk) / (sb * 1.2))))[:, None]
        sc_ = math.sqrt(0.7 ** 2 + sg_ ** 2)
        ch = 0.7 / sc_ * np.exp(-0.5 * ((sz_grid - island.z_chalk) / sc_) ** 2)
        strata_lut[:, jj] = colz + (CHALK - colz) * ch[:, None]

    warm = 0.15 + 0.85 * smoothstep(1.0 - (theta_px / V + 0.5) / 0.5) ** 1.3

    img = np.zeros((Hp, Wp, 3), np.float32)
    lamp = np.zeros((Hp, Wp), np.float32)

    def lerp(q, r0, r1):
        q = q[r0:r1]
        return q[:, b0] * (1 - fw) + q[:, b0 + 1] * fw

    def lerp_m(q, m, r0, r1):
        q = q[r0:r1]; m = m[r0:r1]
        q0_, q1_ = q[:, b0], q[:, b0 + 1]
        m0, m1 = m[:, b0], m[:, b0 + 1]
        w1 = np.where(m0 & m1, fw, np.where(m1, 1.0, 0.0)).astype(np.float32)
        q0_ = np.where(m0, q0_, q1_); q1_ = np.where(m1, q1_, q0_)
        return q0_ * (1 - w1) + q1_ * w1

    def sea_px(col, cls, mask, r0, r1, warm2):
        ii = np.nonzero(cls)
        if len(ii[0]) == 0:
            return
        dh = lerp_m(d_hit, mask, r0, r1)[ii]
        gh = lerp_m(g_hit, mask, r0, r1)[ii]
        ddh = lerp_m(dd_h, mask, r0, r1)[ii]
        th_ = lerp_m(tau, mask, r0, r1)[ii]
        th = theta_px[ii[1]]
        fp = 1.25 + 5.0 * smoothstep((dh - 15000.0) / 12000.0)      # seeing over long paths
        sc = sea.colour(dh, dh * th, np.maximum(gh, 1e-5), fp * np.maximum(ddh, 1e-3), fp * dh * dth,
                        warm2[ii])
        Th = np.exp(-th_)[:, None]
        col[ii] = sc * Th + HAZE * (1 - Th)

    # ---- the near sea, with height-field visibility along each pixel column.  A surface
    # point at range d and height eta is seen on the row whose mean-surface hit is
    # d + eta / gamma; it is visible only if no nearer point maps above it.
    tail = np.cumprod(hit0[::-1], axis=0)[::-1].astype(bool)           # contiguous sea to the bottom
    R_SEA = int(np.max(np.argmax(tail, axis=0))) + 2
    nblk = Hp - R_SEA
    def blerp(q):
        return (q[R_SEA:Hp][:, b0] * (1 - fw) + q[R_SEA:Hp][:, b0 + 1] * fw).astype(np.float64)
    d_up = blerp(d_hit)[::-1]; g_up = blerp(g_hit)[::-1]; dd_up = blerp(dd_h)[::-1] * 1.25
    t_up = blerp(tau)[::-1]
    th2 = theta_px[None, :]
    K = 2
    i_f = np.arange((nblk - 1) * K + 1) / K
    i0 = np.minimum(np.floor(i_f).astype(int), nblk - 2)
    ff = (i_f - i0)[:, None]
    # only rows near enough for the swell to be resolved need the visibility pass
    beyond = dd_up.min(axis=1) > 15.0                                  # swell no longer resolved
    far_row = int(np.argmax(beyond)) if beyond.any() else nblk
    nvis = min(nblk, max(far_row + 4, 8))
    d_vis = d_up.copy()
    mag = np.ones_like(d_up)
    kf = (nvis - 1) * K + 1
    for c0 in range(0, Wp, 256):
        c1 = min(Wp, c0 + 256)
        sl = slice(c0, c1)
        d_f = d_up[i0[:kf], sl] * (1 - ff[:kf]) + d_up[i0[:kf] + 1, sl] * ff[:kf]
        g_f = g_up[i0[:kf], sl] * (1 - ff[:kf]) + g_up[i0[:kf] + 1, sl] * ff[:kf]
        dd_f = dd_up[i0[:kf], sl] * (1 - ff[:kf]) + dd_up[i0[:kf] + 1, sl] * ff[:kf]
        eta = sea.height(d_f, d_f * th2[:, sl], dd_f, d_f * dth * 1.25)
        dp = d_f + eta / g_f
        M = np.maximum.accumulate(dp, axis=0)
        kv = np.empty((nvis, c1 - c0), np.int64)
        for c_ in range(c1 - c0):
            kv[:, c_] = np.searchsorted(M[:, c_], d_up[:nvis, c0 + c_])
        kv = np.clip(kv, 1, kf - 1)
        cc_ = np.arange(c1 - c0)[None, :]
        dpa, dpb = dp[kv - 1, cc_], dp[kv, cc_]
        da, db = d_f[kv - 1, cc_], d_f[kv, cc_]
        tt_ = np.clip((d_up[:nvis, sl] - dpa) / np.maximum(dpb - dpa, 1e-9), 0, 1)
        d_vis[:nvis, sl] = da + tt_ * (db - da)
        mag[:nvis, sl] = np.clip((dpb - dpa) / np.maximum(db - da, 1e-9), 0.3, 50.0)   # front faces magnified
    del dp, M, d_f, g_f, dd_f, eta
    warm_b = np.broadcast_to(warm[None, :], (nblk, Wp)).reshape(-1)
    near = sea.colour(d_vis.reshape(-1), (d_vis * th2).reshape(-1), np.maximum(g_up, 1e-5).reshape(-1),
                      (dd_up / mag).reshape(-1), (d_vis * dth * 1.25).reshape(-1), warm_b)
    Tn = np.exp(-t_up.reshape(-1))[:, None]
    near = (near * Tn + HAZE * (1 - Tn)).reshape(nblk, Wp, 3)[::-1]
    del d_vis, mag, d_up, g_up, dd_up, t_up

    for r0 in range(0, Hp, CHUNK):
        r1 = min(Hp, r0 + CHUNK)
        n = r1 - r0
        warm2 = np.broadcast_to(warm[None, :], (n, Wp))

        # sky, or the long hazy duct for trapped rays
        ee = lerp_m(e_esc, sky_ok, r0, r1)
        tt = lerp_m(tau, sky_ok, r0, r1)
        col = sky(ee, warm2)
        T = np.exp(-tt)[..., None]
        col = col * T + HAZE * (1 - T)

        rs = (r_sep[b0] * (1 - fw[0]) + r_sep[b0 + 1] * fw[0])[None, :]
        TOP = (np.arange(r0, r1)[:, None] + 0.5) < rs
        Q0 = lerp_m(q0, nt, r0, r1)
        Q1 = lerp_m(q1, ok1, r0, r1)
        Q2 = lerp_m(q2, ok2, r0, r1)
        C0 = ~TOP & (Q0 < 0)
        C1 = ~TOP & ~C0 & (Q1 < 0)
        C2 = ~TOP & ~C0 & ~C1 & (Q2 < 0)
        sea_px(col, C2, hit2, r0, r1, warm2)

        # ship (range 34 km, below the direct horizon: only its mirage images show)
        zs = lerp_m(z_s, nt, r0, r1)
        cov_s = ~TOP & ~C0 & ~C1 & (zs < p_shp[None, :])
        if cov_s.any():
            ii = np.nonzero(cov_s)
            zz = zs[ii]; cc = ii[1]
            c_s = ship.colour(t_shp[cc], zz, deck_s[cc])
            ts = lerp_m(t_s, ok2 | ~nt, r0, r1)[ii]
            Ts = np.exp(-ts)[:, None]
            col[ii] = c_s * Ts + HAZE * (1 - Ts)
        sea_px(col, C1, hit1, r0, r1, warm2)

        # island and lighthouse (range 22 km)
        zi = lerp_m(z_i, nt, r0, r1)
        dzi = lerp_m(dz_i, ok1 & ~is_esc, r0, r1)
        cand = ~TOP & ~C0 & (zi < p_tot[None, :] + 1.0)
        if cand.any():
            ii = np.nonzero(cand)
            zz = zi[ii]; cc = ii[1]
            sig = np.maximum(dzi[ii], 0.02)
            cov = np.clip((p_tot[cc] - zz) / sig + 0.5, 0, 1)
            # strata, band-limited by the Jacobian: each bed edge an erf-like step of width sig
            ze = zz + dip[cc]
            fz = np.clip((ze - SZ0) / SDZ, 0, len(sz_grid) - 1.001)
            fs = np.clip(np.log(sig / SS0) / SDL, 0, len(ss_grid) - 1.001)
            iz = fz.astype(np.int32); wz = (fz - iz)[:, None]
            js = fs.astype(np.int32); ws = (fs - js)[:, None]
            base = ((strata_lut[iz, js] * (1 - wz) + strata_lut[iz + 1, js] * wz) * (1 - ws)
                    + (strata_lut[iz, js + 1] * (1 - wz) + strata_lut[iz + 1, js + 1] * wz) * ws)
            # dark cap of turf and soil at the cliff top
            cap = smoothstep((zz - (p_isl[cc] - 1.4)) / 1.0)
            base = base * (1 - 0.5 * cap)[:, None]
            # erosion flutes (vertical), stronger near the top; gullies darker
            fm = np.exp(-np.maximum(p_isl[cc] - zz, 0) / 10.0)
            shade = (1.0 + 0.18 * flute[cc] * (0.4 + 0.6 * fm) - 0.5 * bslope[cc] * (0.55 + 0.45 * fm)
                     - 0.45 * gully[cc] * (0.35 + 0.65 * fm) + 0.16 * grit[cc])
            base = base * np.clip(shade, 0.2, 2)[:, None]
            # lighthouse
            inlh = (lh_top[cc] > -1e9) & (zz > p_isl[cc] - 0.3)
            if inlh.any():
                rr = (y_isl[cc] - island.ylh) / 2.9
                lit = 0.72 + 0.28 * np.cos(np.clip(rr + 0.3, -1.3, 1.3) * 1.2)
                tw = TOWER[None, :] * lit[:, None]
                tw = np.where((zz >= LH_GALLERY)[:, None], LANTERN, tw)                 # gallery, lantern, dome
                tw = np.where(((zz > 19.2) & (zz < 19.9) & (np.abs(rr) < 0.18))[:, None], LANTERN, tw)
                base = np.where(inlh[:, None], tw, base)
                # the lamp, anti-aliased in z: overlap of the pixel's height span with the lamp
                hz = 0.5 * np.maximum(sig, 0.02)
                ov = (np.minimum(zz + hz, LAMP_Z[1]) - np.maximum(zz - hz, LAMP_Z[0])) / (2 * hz)
                lm = inlh & (ov > 0) & (np.abs(rr) < 0.62)
                if lm.any():
                    ti = lerp_m(t_i, ok1, r0, r1)[ii][lm]
                    lamp[r0 + ii[0][lm], cc[lm]] = 2.5 * np.exp(-ti) * np.clip(ov[lm], 0, 1)
            ti = lerp_m(t_i, ok1, r0, r1)[ii]
            Ti = np.exp(-ti)[:, None]
            base = base * Ti + HAZE * (1 - Ti)
            col[ii] = col[ii] * (1 - cov[:, None]) + base * cov[:, None]
        C0n = C0.copy()
        if r1 > R_SEA:
            a_ = max(r0, R_SEA)
            sub = C0[a_ - r0:]
            col[a_ - r0:][sub] = near[a_ - R_SEA:r1 - R_SEA][sub]
            C0n[a_ - r0:] = False
        sea_px(col, C0n, hit0, r0, r1, warm2)
        img[r0:r1] = col

    # the lamp: emission plus a small forward-scattering aureole in the haze
    if lamp.any():
        rows = np.nonzero(lamp.any(axis=1))[0]
        cols = np.nonzero(lamp.any(axis=0))[0]
        R0, R1 = max(rows[0] - 120, 0), min(rows[-1] + 120, Hp)
        C0_, C1_ = max(cols[0] - 120, 0), min(cols[-1] + 120, Wp)
        L = lamp[R0:R1, C0_:C1_]
        glow = np.zeros_like(L)
        for sg_, wt in ((2.0, 3.0), (6.0, 1.6), (18.0, 0.45)):
            xk = np.arange(-int(4 * sg_), int(4 * sg_) + 1)
            kern = np.exp(-0.5 * (xk / sg_) ** 2); kern /= kern.sum()
            tmp = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 0, L)
            tmp = np.apply_along_axis(lambda v: np.convolve(v, kern, mode="same"), 1, tmp)
            glow += wt * tmp
        # a point source this bright saturates: the eye (and the camera) see the faint,
        # compressed image as a bead too, so the halo responds sub-linearly to flux
        glow = 0.85 * np.power(glow, 0.42)
        img[R0:R1, C0_:C1_] += (L + glow)[..., None] * LAMP

    out = img.reshape(height, SS, width, SS, 3).mean(axis=(1, 3))
    del img
    # small-angle forward scattering by the haze (the aureole of bright sky over dark
    # land) and a little turbulent seeing over these long, low paths
    out = (1 - AUREOLE) * out + AUREOLE * gblur(out, 14.0)
    out = gblur(out, 0.45)
    out = np.clip(out, 0, 1) ** (1 / 2.2)
    out = out + 4 * S_CURVE * out * (1 - out) * (out - 0.7)         # print curve: deeper mid-tones
    gr4 = np.random.default_rng([seed, 4])
    grain = gr4.standard_normal(out.shape[:2]).astype(np.float32)[..., None] * 0.9
    out = out + (grain + gr4.standard_normal(out.shape).astype(np.float32) * 0.4) / 255.0
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
