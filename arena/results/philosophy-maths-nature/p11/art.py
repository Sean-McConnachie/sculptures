"""Only You Wear the Halo.

A Brocken spectre with a companion, computed from one physical model.

* An exact Lorenz-Mie table (water, 320 radii of a gamma distribution, a = 4.5 um,
  v = 0.02, 32 wavelengths, limb-darkened solar disc, 4600 K sun, CIE 1931 fit)
  gives the glory and the fogbow: P(alpha), alpha measured from the antisolar point.
* Shadows are volumes cast along the antisolar direction: each body is projected
  onto the plane perpendicular to the sunlight and blurred by the solar disc at
  13 distances, so umbrae end where they really end.  The ridge and the promontory
  cast their shadows into the fog the same way.
* The fog (extinction 0.45 /m) is ray-marched with sunlight attenuated through it
  (a cumulative optical-depth grid aligned with the sun).  Diffuse light is kept
  simple and stated: a skylight term that fades with depth below the fog top, and a
  multiply-scattered sunlight term, of which the forward-lobe share is cut by bodies
  and all but a fifth is cut deep inside the ridge's shadow.
* The rock and the companion are lit by the same 5-degree sun, sky and fog.
"""
import math

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------
# Scene constants (metres, degrees).  World: x right, y up, z forward.
# ----------------------------------------------------------------------------
SUN_ELEV = math.radians(5.0)
S5, C5 = math.sin(SUN_ELEV), math.cos(SUN_ELEV)
AX = np.array([0.0, -S5, C5])          # antisolar direction = direction sunlight travels
E1 = np.array([1.0, 0.0, 0.0])         # image right, perpendicular to AX
E2 = np.array([0.0, C5, S5])           # image up, perpendicular to AX
EYE_H = 1.6                            # eye height above the rock
SUN_R = math.tan(math.radians(0.2665))  # angular radius of the solar disc

A_EFF, V_EFF = 4.5, 0.02               # droplet effective radius (um), effective variance
SIGMA0 = 0.45                          # fog extinction (1/m): dense hill fog, visibility ~9 m
GAP = 1.45                             # clear air between rock lip and fog front (m)
T_SUN = 4600.0                         # colour temperature of the low sun (K)

COMP_POS = (-2.4, 4.15)                # companion's feet (x, z)
FWD = 0.6                              # forward-lobe share of the diffuse sunlight


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------------
# Noise and texture lookups
# ----------------------------------------------------------------------------
def spectral_noise(shape, beta, rng, kmin=1.0, kmax=None):
    """Periodic Gaussian noise with power ~ k^-beta (k in cycles per tile), unit std."""
    w = rng.standard_normal(shape)
    F = np.fft.fftn(w)
    k2 = np.zeros(shape)
    for ax, n in enumerate(shape):
        f = np.fft.fftfreq(n) * n
        sh = [1] * len(shape)
        sh[ax] = n
        k2 = k2 + (f.reshape(sh)) ** 2
    k = np.sqrt(k2)
    m = k >= kmin
    if kmax is not None:
        m &= k <= kmax
    filt = np.zeros(shape)
    filt[m] = k[m] ** (-beta / 2.0)
    out = np.real(np.fft.ifftn(F * filt))
    out -= out.mean()
    out /= out.std() + 1e-12
    return out.astype(np.float32)


def lerp2(tex, fx, fy, wrap=True):
    """Bilinear lookup tex[iy, ix] at texel coords (fx, fy)."""
    ny, nx = tex.shape
    if not wrap:
        fx = np.clip(fx, 0, nx - 1.001)
        fy = np.clip(fy, 0, ny - 1.001)
    x0 = np.floor(fx)
    y0 = np.floor(fy)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    if wrap:
        x0 %= nx
        y0 %= ny
        x1 = (x0 + 1) % nx
        y1 = (y0 + 1) % ny
    else:
        x1 = x0 + 1
        y1 = y0 + 1
    fl = tex.ravel()
    a = fl[y0 * nx + x0]
    b = fl[y0 * nx + x1]
    c = fl[y1 * nx + x0]
    d = fl[y1 * nx + x1]
    top = a + (b - a) * tx
    bot = c + (d - c) * tx
    return top + (bot - top) * ty


def lerp3(tex, fz, fy, fx, wrap=True):
    """Trilinear lookup tex[iz, iy, ix]."""
    nz, ny, nx = tex.shape
    if not wrap:
        fx = np.clip(fx, 0, nx - 1.001)
        fy = np.clip(fy, 0, ny - 1.001)
        fz = np.clip(fz, 0, nz - 1.001)
    x0 = np.floor(fx)
    y0 = np.floor(fy)
    z0 = np.floor(fz)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)
    tz = (fz - z0).astype(np.float32)
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)
    z0 = z0.astype(np.int64)
    if wrap:
        x0 %= nx
        y0 %= ny
        z0 %= nz
        x1 = (x0 + 1) % nx
        y1 = (y0 + 1) % ny
        z1 = (z0 + 1) % nz
    else:
        x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    fl = tex.ravel()
    sy, sz = nx, nx * ny
    r00 = fl[z0 * sz + y0 * sy + x0]
    r00 = r00 + (fl[z0 * sz + y0 * sy + x1] - r00) * tx
    r01 = fl[z0 * sz + y1 * sy + x0]
    r01 = r01 + (fl[z0 * sz + y1 * sy + x1] - r01) * tx
    r10 = fl[z1 * sz + y0 * sy + x0]
    r10 = r10 + (fl[z1 * sz + y0 * sy + x1] - r10) * tx
    r11 = fl[z1 * sz + y1 * sy + x0]
    r11 = r11 + (fl[z1 * sz + y1 * sy + x1] - r11) * tx
    r0 = r00 + (r01 - r00) * ty
    r1 = r10 + (r11 - r10) * ty
    return r0 + (r1 - r0) * tz


# ----------------------------------------------------------------------------
# Colour science: Wyman-Sloan-Shirley CIE 1931 fit, Planck, XYZ -> linear sRGB
# ----------------------------------------------------------------------------
def _lobe(l, mu, s1, s2):
    s = np.where(l < mu, s1, s2)
    return np.exp(-0.5 * ((l - mu) / s) ** 2)


def cmf(l):
    X = 1.056 * _lobe(l, 599.8, 37.9, 31.0) + 0.362 * _lobe(l, 442.0, 16.0, 26.7) \
        - 0.065 * _lobe(l, 501.1, 20.4, 26.2)
    Y = 0.821 * _lobe(l, 568.8, 46.9, 40.5) + 0.286 * _lobe(l, 530.9, 16.3, 31.1)
    Z = 1.217 * _lobe(l, 437.0, 11.8, 36.0) + 0.681 * _lobe(l, 459.0, 26.0, 13.8)
    return np.stack([X, Y, Z], 1)


XYZ2RGB = np.array([[3.2406, -1.5372, -0.4986],
                    [-0.9689, 1.8758, 0.0415],
                    [0.0557, -0.2040, 1.0570]])
LUM = np.array([0.2126, 0.7152, 0.0722])


def planck(l_nm, T):
    l = l_nm * 1e-9
    return 1.0 / (l ** 5 * (np.exp(1.4388e-2 / (l * T)) - 1.0))


# ----------------------------------------------------------------------------
# 1. Mie table: exact Lorenz-Mie for water spheres, gamma size distribution
# ----------------------------------------------------------------------------
def mie_coefficients(x, m):
    """a_n, b_n (real & imaginary parts) for real refractive index m; rows masked above n_stop."""
    C = x.size
    nstop = np.floor(x + 4.0 * np.cbrt(x) + 2.0).astype(np.int64)
    N = int(nstop.max())
    y = m * x
    nmx = int(max(N, float(y.max()))) + 16
    D = np.zeros((C, N + 1))
    d = np.zeros(C)
    for n in range(nmx, 0, -1):                 # logarithmic derivative, downward
        d = n / y - 1.0 / (d + n / y)
        if n - 1 <= N:
            D[:, n - 1] = d
    psm, ps0 = np.cos(x), np.sin(x)            # Riccati-Bessel, upward
    chm, ch0 = -np.sin(x), np.cos(x)
    ar = np.zeros((C, N))
    ai = np.zeros((C, N))
    br = np.zeros((C, N))
    bi = np.zeros((C, N))
    ix = 1.0 / x
    for n in range(1, N + 1):
        live = n <= nstop
        ps = (2 * n - 1) * ix * ps0 - psm
        ch = (2 * n - 1) * ix * ch0 - chm
        ps = np.where(live, ps, 0.0)
        ch = np.where(live, ch, 0.0)
        for dd, outr, outi in ((D[:, n] / m + n * ix, ar, ai), (m * D[:, n] + n * ix, br, bi)):
            num = dd * ps - ps0
            qi = -(dd * ch - ch0)
            den = np.where(live, num * num + qi * qi, 1.0)
            outr[:, n - 1] = np.where(live, num * num / den, 0.0)
            outi[:, n - 1] = np.where(live, -num * qi / den, 0.0)
        psm, ps0 = np.where(live, ps0, 0.0), ps
        chm, ch0 = np.where(live, ch0, 0.0), ch
    return ar, ai, br, bi, nstop


def angular_functions(theta_deg, N):
    mu = np.cos(np.radians(theta_deg))
    A = mu.size
    pi = np.zeros((N, A))
    tau = np.zeros((N, A))
    p0 = np.zeros(A)
    p1 = np.ones(A)
    pi[0] = 1.0
    tau[0] = mu
    for n in range(2, N + 1):
        pn = ((2 * n - 1) / (n - 1)) * mu * p1 - (n / (n - 1)) * p0
        pi[n - 1] = pn
        tau[n - 1] = n * mu * pn - (n + 1) * p1
        p0, p1 = p1, pn
    return pi, tau


def phase_table(rng, n_r=320, n_l=32):
    """Single-scattering colour P_rgb(alpha), alpha = angle from the antisolar point."""
    sd = math.sqrt(V_EFF)
    lo, hi = A_EFF * max(0.2, 1 - 4.5 * sd), A_EFF * (1 + 5.5 * sd)
    edges = np.linspace(lo, hi, n_r + 1)
    r = edges[:-1] + (edges[1:] - edges[:-1]) * rng.random(n_r)   # stratified radii
    k = (1 - 3 * V_EFF) / V_EFF
    logw = k * np.log(r / A_EFF) - (r - A_EFF) / (A_EFF * V_EFF)
    w = np.exp(logw - logw.max())
    w /= w.sum()
    lam = np.linspace(400.0, 700.0, n_l)
    R, L = np.meshgrid(r, lam)
    x = (2 * np.pi * R * 1000.0 / L).ravel()
    m = (1.32727 + 1876.0 / L ** 2).ravel()                         # water dispersion
    wgt = (w[None, :] * (L * 1e-3 / (2 * np.pi)) ** 2).ravel()       # n(r) dr / k^2
    lidx = np.repeat(np.arange(n_l), n_r)
    # non-uniform angle grid: fine near the glory
    alpha = np.concatenate([np.linspace(0.0, 22.0, 900), np.linspace(22.05, 57.0, 360)])
    theta = 180.0 - alpha
    ar, ai, br, bi, nstop = mie_coefficients(x, m)
    N = ar.shape[1]
    pi, tau = angular_functions(theta, N)
    nn = np.arange(1, N + 1)
    f = (2 * nn + 1) / (nn * (nn + 1))
    PT = np.concatenate([pi, tau], 0).astype(np.float32)
    TP = np.concatenate([tau, pi], 0).astype(np.float32)
    order = np.argsort(nstop)
    I = np.zeros((n_l, alpha.size), np.float32)
    for b0 in range(0, x.size, 1024):
        sel = order[b0:b0 + 1024]
        Nb = int(nstop[sel].max())
        rows = np.r_[0:Nb, N:N + Nb]
        Ar = np.concatenate([ar[sel, :Nb] * f[:Nb], br[sel, :Nb] * f[:Nb]], 1).astype(np.float32)
        Ai = np.concatenate([ai[sel, :Nb] * f[:Nb], bi[sel, :Nb] * f[:Nb]], 1).astype(np.float32)
        pt = PT[rows]
        tp = TP[rows]
        s = (Ar @ pt) ** 2 + (Ai @ pt) ** 2 + (Ar @ tp) ** 2 + (Ai @ tp) ** 2
        onehot = np.zeros((n_l, sel.size), np.float32)
        onehot[lidx[sel], np.arange(sel.size)] = wgt[sel]
        I += onehot @ s
    # resample to a uniform grid and convolve with the limb-darkened solar disc
    da = 0.02
    au = np.arange(0.0, 57.0 + da / 2, da)
    Iu = np.stack([np.interp(au, alpha, I[j]) for j in range(n_l)])
    full = np.concatenate([Iu[:, :0:-1], Iu], 1)                       # mirror through 0
    rad = math.degrees(math.atan(SUN_R))
    kx = np.arange(-int(rad / da) - 1, int(rad / da) + 2) * da
    # 1-D projection of a limb-darkened disc (u = 0.6)
    q = np.clip(1 - (kx / rad) ** 2, 0, None)
    ker = 0.4 * np.sqrt(q) + 0.6 * q * (math.pi / 4)
    ker /= ker.sum()
    sm = np.stack([np.convolve(full[j], ker, mode="same") for j in range(n_l)])
    Iu = sm[:, au.size - 1:]
    spec = planck(lam, T_SUN)
    cm = cmf(lam)
    xyz = (Iu * spec[:, None]).T @ cm
    rgb = xyz @ XYZ2RGB.T
    Y = xyz[:, 1]
    norm = Y[(au >= 15) & (au <= 25)].mean()
    rgb /= norm
    sun_xyz = spec @ cm
    sun_rgb = sun_xyz @ XYZ2RGB.T
    sun_rgb /= sun_xyz[1]
    return au, rgb.astype(np.float32), sun_rgb


# ----------------------------------------------------------------------------
# 2. Terrain: the ridge, its lip and the spur
# ----------------------------------------------------------------------------
class Terrain:
    X0, Z0, DH = -12.0, 0.6, 0.02          # macro relief texture: 2 cm cells

    def __init__(self, rng):
        xs = np.linspace(-30.0, 30.0, 6001)
        n = np.zeros_like(xs)
        for o in range(7):
            fr = 0.5 * 2 ** o
            ph = rng.random() * 2 * np.pi
            ph2 = rng.random() * 2 * np.pi
            n += 0.6 ** o * (np.sin(xs * fr + ph) + 0.5 * np.sin(xs * fr * 1.7 + ph2))
        n /= np.abs(n).max()
        self.xs = xs
        prom = 2.75 * np.exp(-((xs + 2.7) / 1.35) ** 2)          # the promontory
        self.zedge = 2.0 + prom + 0.16 * n
        nz, nx = 448, 960
        a = spectral_noise((nz, nx), 3.4, rng, kmin=2, kmax=120)
        w1 = spectral_noise((nz, nx), 3.0, rng, kmin=3, kmax=40)
        w2 = spectral_noise((nz, nx), 3.0, rng, kmin=3, kmax=40)
        c = spectral_noise((nz, nx), 2.4, rng, kmin=25, kmax=220)
        # jointed pavement: tilted blocks (warped Voronoi cells ~0.3 m) with bevels and joints
        cp = 15
        jj, ii = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(nz, dtype=np.float64))
        wi = ii + 6.0 * w1
        wj = jj + 6.0 * w2
        gi = np.floor(wi / cp).astype(np.int64)
        gj = np.floor(wj / cp).astype(np.int64)
        ngi, ngj = nz // cp + 5, nx // cp + 5
        pti = (np.arange(ngi)[:, None] - 2 + rng.random((ngi, ngj))) * cp
        ptj = (np.arange(ngj)[None, :] - 2 + rng.random((ngi, ngj))) * cp
        d1 = np.full(wi.shape, 1e9)
        d2 = np.full(wi.shape, 1e9)
        own = np.zeros(wi.shape, np.int64)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                ci = np.clip(gi + di + 2, 0, ngi - 1)
                cj = np.clip(gj + dj + 2, 0, ngj - 1)
                d = (wi - pti[ci, cj]) ** 2 + (wj - ptj[ci, cj]) ** 2
                closer = d < d1
                d2 = np.where(closer, d1, np.minimum(d2, d))
                own = np.where(closer, ci * ngj + cj, own)
                d1 = np.where(closer, d, d1)
        slx = rng.normal(0.0, 0.05, ngi * ngj)
        slz = rng.normal(-0.02, 0.06, ngi * ngj)
        h0 = rng.normal(0.0, 0.012, ngi * ngj)
        btone = rng.normal(0.0, 1.0, ngi * ngj)
        oi, oj = pti.ravel()[own], ptj.ravel()[own]
        blocks = h0[own] + (slz[own] * (wi - oi) + slx[own] * (wj - oj)) * self.DH
        edge = (np.sqrt(d2) - np.sqrt(d1)) * 0.5 * self.DH          # metres to the nearest joint
        blocks = blocks - 0.012 * np.exp(-edge / 0.025) - 0.012 * np.exp(-(edge / 0.008) ** 2)
        Xg = self.X0 + jj * self.DH
        Zg = self.Z0 + ii * self.DH
        lipf = 1.0 + 1.2 * smoothstep(-0.9, -0.05, Zg - np.interp(Xg, xs, self.zedge))
        rel = 0.03 * a + 0.35 * blocks * lipf + 0.008 * (1.0 - np.abs(c))
        # boulders sitting on the lip and on the promontory (x, z, radius, height)
        stones = [(0.75, 1.86, 0.13, 0.05), (1.6, 1.84, 0.16, 0.06), (-0.5, 1.98, 0.1, 0.04),
                  (-3.55, 3.95, 0.24, 0.12), (-1.95, 4.0, 0.16, 0.07), (-3.9, 3.0, 0.3, 0.13),
                  (2.45, 1.86, 0.12, 0.05)]
        for (bx, bz, br, bh) in stones:
            rr = ((Xg - bx) ** 2 + ((Zg - bz) * 1.3) ** 2) / (br * br)
            cap = bh * np.clip(1.0 - rr, 0.0, 1.0) ** 0.6 * (1.0 + 0.5 * c)
            rel = np.maximum(rel, cap + 0.03 * a)
        self.relief = rel.astype(np.float32)
        self.joint = np.exp(-(edge / 0.006) ** 2).astype(np.float32)
        self.btone = btone[own].astype(np.float32)

    def look(self, tex, x, z):
        return lerp2(tex, (x - self.X0) / self.DH, (z - self.Z0) / self.DH, wrap=False)

    def z_edge(self, x):
        return np.interp(x, self.xs, self.zedge)

    def build_sun_horizon(self):
        """V(u): the highest v = y cos5 + z sin5 of the rock along each sun-plane column u = x.
        Fog with v below it lies in the shadow of the ridge."""
        us = np.arange(-14.0, 10.0, 0.01)
        ze = self.z_edge(us)
        best = np.full(us.size, -9.0)
        for q in np.linspace(0.0, 1.0, 160):
            z = 0.3 + (ze + 0.25 - 0.3) * q
            v = self.height(us, z) * C5 + z * S5
            best = np.maximum(best, v)
        self.hu = us
        self.hv = best

    def sun_horizon(self, u):
        return np.interp(u, self.hu, self.hv)

    def height(self, x, z):
        """Rock height y(x, z): a low crest, the raised promontory, slabby relief; falls away past the lip."""
        ze = self.z_edge(x)
        e = z - ze
        g = -EYE_H + 0.12 * smoothstep(0.4, 1.9, z) \
            + 0.5 * np.exp(-((x + 2.85) / 1.3) ** 2) * smoothstep(0.8, 3.4, z)
        rel = lerp2(self.relief, (x - self.X0) / self.DH, (z - self.Z0) / self.DH, wrap=False)
        g = g + rel
        roll = np.maximum(e + 0.1, 0.0)
        return g - 3.0 * roll * roll - 0.8 * roll


# ----------------------------------------------------------------------------
# 3. Bodies as signed distance fields (shared by shadows and the companion render)
# ----------------------------------------------------------------------------
def _dot(ax, ay, az, bx, by, bz):
    return ax * bx + ay * by + az * bz


def sd_round_cone(px, py, pz, a, b, r1, r2):
    bax, bay, baz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    l2 = bax * bax + bay * bay + baz * baz
    rr = r1 - r2
    a2 = l2 - rr * rr
    il2 = 1.0 / l2
    pax, pay, paz = px - a[0], py - a[1], pz - a[2]
    y = _dot(pax, pay, paz, bax, bay, baz)
    z = y - l2
    qx, qy, qz = pax * l2 - bax * y, pay * l2 - bay * y, paz * l2 - baz * y
    x2 = qx * qx + qy * qy + qz * qz
    y2 = y * y * l2
    z2 = z * z * l2
    k = math.copysign(1.0, rr) * rr * rr * x2
    d_b = np.sqrt(x2 + z2) * il2 - r2
    d_a = np.sqrt(x2 + y2) * il2 - r1
    d_m = (np.sqrt(np.maximum(x2 * a2 * il2, 0.0)) + y * rr) * il2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d_b, np.where(np.sign(y) * a2 * y2 < k, d_a, d_m))


def sd_ellipsoid(px, py, pz, c, r):
    qx, qy, qz = (px - c[0]) / r[0], (py - c[1]) / r[1], (pz - c[2]) / r[2]
    k0 = np.sqrt(qx * qx + qy * qy + qz * qz)
    k1 = np.sqrt((qx / r[0]) ** 2 + (qy / r[1]) ** 2 + (qz / r[2]) ** 2)
    return k0 * (k0 - 1.0) / np.maximum(k1, 1e-6)


def sd_round_box(px, py, pz, c, half, rad, yaw=0.0, pitch=0.0):
    x, y, z = px - c[0], py - c[1], pz - c[2]
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, z = cy * x - sy * z, sy * x + cy * z
    cp, sp = math.cos(pitch), math.sin(pitch)
    y, z = cp * y - sp * z, sp * y + cp * z
    qx = np.abs(x) - half[0] + rad
    qy = np.abs(y) - half[1] + rad
    qz = np.abs(z) - half[2] + rad
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0.0) - rad


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b + (a - b) * h - k * h * (1.0 - h)


# material ids
M_JACKET, M_TROUSER, M_BOOT, M_SKIN, M_HAT, M_PACK, M_HAIR = range(7)


def _limb(P, pts, radii, mat, k=0.03):
    for i in range(len(pts) - 1):
        P.append(("cone", (pts[i], pts[i + 1], radii[i], radii[i + 1]), mat, k))


def body_parts(kind):
    """List of (kind, params, material, blend) in a local frame: feet on y=0, facing +z, right = +x."""
    P = []
    if kind == "me":
        H = 1.74
        P.append(("ell", ((0.0, H - 0.12, -0.03), (0.095, 0.12, 0.10)), M_HAT, 0.02))
        P.append(("cone", ((0.0, H - 0.27, -0.05), (0.0, H - 0.18, -0.04), 0.06, 0.052), M_SKIN, 0.03))
        P.append(("cone", ((-0.19, H - 0.34, -0.06), (0.19, H - 0.34, -0.06), 0.095, 0.095), M_JACKET, 0.05))
        for sx in (-1, 1):
            P.append(("cone", ((sx * 0.08, H - 0.40, -0.06), (sx * 0.085, H - 0.98, -0.05), 0.17, 0.165),
                      M_JACKET, 0.06))
        legs = (((-0.10, 0.86, -0.05), (-0.11, 0.47, -0.02), (-0.105, 0.09, -0.04)),
                ((0.10, 0.86, -0.05), (0.12, 0.47, -0.02), (0.125, 0.09, -0.04)))
        for hip, knee, ank in legs:
            _limb(P, (hip, knee, ank), (0.105, 0.075, 0.058), M_TROUSER, 0.04)
            P.append(("cone", (ank, (ank[0] * 1.05, 0.045, 0.12), 0.062, 0.05), M_BOOT, 0.03))
        _limb(P, ((-0.21, H - 0.36, -0.06), (-0.27, H - 0.64, -0.04), (-0.29, H - 0.90, 0.0)),
              (0.068, 0.056, 0.046), M_JACKET)
        P.append(("ell", ((-0.295, H - 0.96, 0.01), (0.042, 0.06, 0.036)), M_SKIN, 0.02))
        # right arm raised: hand at about (u, v) = (0.35, 0.45) from the eye
        _limb(P, ((0.21, H - 0.35, -0.06), (0.33, H - 0.07, -0.03), (0.37, H + 0.25, -0.01)),
              (0.068, 0.056, 0.047), M_JACKET)
        P.append(("ell", ((0.375, H + 0.33, 0.0), (0.048, 0.08, 0.03)), M_SKIN, 0.02))
        P.append(("cone", ((0.34, H + 0.29, 0.0), (0.31, H + 0.35, 0.0), 0.02, 0.017), M_SKIN, 0.01))
    else:
        H = 1.70
        # hood up against the damp: a rounded hood with a soft point at the back
        P.append(("ell", ((0.0, H - 0.12, 0.005), (0.102, 0.118, 0.115)), M_JACKET, 0.02))
        P.append(("ell", ((0.0, H - 0.07, -0.06), (0.075, 0.07, 0.07)), M_JACKET, 0.05))
        P.append(("cone", ((0.0, H - 0.04, -0.07), (0.0, H - 0.1, -0.115), 0.035, 0.03), M_JACKET, 0.04))
        P.append(("cone", ((0.0, H - 0.29, -0.01), (0.0, H - 0.2, 0.0), 0.07, 0.07), M_JACKET, 0.03))
        # jacket: shoulders, chest, flared hem, hood rolled at the collar
        P.append(("cone", ((-0.165, H - 0.33, 0.0), (0.165, H - 0.33, 0.0), 0.08, 0.08), M_JACKET, 0.05))
        for sx in (-1, 1):
            P.append(("cone", ((sx * 0.07, H - 0.37, 0.0), (sx * 0.065, H - 0.72, 0.01), 0.155, 0.148),
                      M_JACKET, 0.06))
            P.append(("cone", ((sx * 0.065, H - 0.72, 0.01), (sx * 0.08, H - 0.93, 0.02), 0.148, 0.155),
                      M_JACKET, 0.05))
        P.append(("cone", ((-0.075, H - 0.26, -0.075), (0.075, H - 0.26, -0.075), 0.055, 0.055), M_JACKET, 0.04))
        # backpack with a lid
        # pack: tapered body, flat lid, front pocket, two compression straps, hip belt
        P.append(("box", ((0.0, H - 0.62, -0.22), (0.155, 0.2, 0.1), 0.07, 0.0), M_PACK, 0.03))
        P.append(("box", ((0.0, H - 0.42, -0.205), (0.13, 0.07, 0.09), 0.05, 0.0), M_PACK, 0.04))
        P.append(("box", ((0.0, H - 0.355, -0.215), (0.125, 0.03, 0.1), 0.025, 0.0), M_PACK, 0.015))
        P.append(("box", ((0.0, H - 0.70, -0.315), (0.1, 0.1, 0.035), 0.03, 0.0), M_PACK, 0.015))
        for yy in (H - 0.52, H - 0.66):
            P.append(("box", ((0.0, yy, -0.225), (0.15, 0.011, 0.104), 0.01, 0.0), M_BOOT, 0.004))
        P.append(("cone", ((-0.2, H - 0.86, -0.02), (0.2, H - 0.86, -0.02), 0.03, 0.03), M_BOOT, 0.02))
        for sx in (-1, 1):
            P.append(("cone", ((sx * 0.085, H - 0.40, -0.17), (sx * 0.115, H - 0.29, -0.06), 0.024, 0.024),
                      M_PACK, 0.01))
            P.append(("cone", ((sx * 0.115, H - 0.29, -0.06), (sx * 0.12, H - 0.33, 0.07), 0.024, 0.024),
                      M_PACK, 0.01))
        # legs: weight on the left, right knee eased
        legs = (((-0.095, 0.84, 0.0), (-0.11, 0.47, 0.01), (-0.12, 0.09, -0.01)),
                ((0.095, 0.84, 0.0), (0.135, 0.48, 0.05), (0.155, 0.09, 0.02)))
        for hip, knee, ank in legs:
            _limb(P, (hip, knee, ank), (0.092, 0.066, 0.05), M_TROUSER, 0.04)
            P.append(("cone", (ank, (ank[0] * 1.05, 0.045, ank[2] + 0.15), 0.058, 0.047), M_BOOT, 0.03))
        # left arm down along the side
        _limb(P, ((-0.205, H - 0.35, 0.0), (-0.25, H - 0.63, 0.04), (-0.26, H - 0.88, 0.09)),
              (0.066, 0.055, 0.045), M_JACKET)
        P.append(("ell", ((-0.262, H - 0.945, 0.1), (0.04, 0.06, 0.036)), M_SKIN, 0.02))
        # right arm raised, waving at their own spectre
        _limb(P, ((0.205, H - 0.34, 0.0), (0.36, H - 0.1, 0.06), (0.43, H + 0.18, 0.1)),
              (0.066, 0.054, 0.045), M_JACKET)
        P.append(("ell", ((0.44, H + 0.255, 0.11), (0.044, 0.074, 0.032)), M_SKIN, 0.02))
        P.append(("cone", ((0.41, H + 0.22, 0.11), (0.39, H + 0.27, 0.11), 0.018, 0.015), M_SKIN, 0.01))
    return P


def _xf(p, foot, yaw):
    x, y, z = p
    cy, sy = math.cos(yaw), math.sin(yaw)
    x, z = cy * x + sy * z, -sy * x + cy * z
    return (x + foot[0], y + foot[1], z + foot[2])


def project_parts(parts, foot, yaw):
    """Orthographic projection of the body along AX: each part becomes a 2-D part in (u, v)."""
    out = []
    for kind, prm, mt, k in parts:
        if kind == "cone":
            a = np.array(_xf(prm[0], foot, yaw))
            b = np.array(_xf(prm[1], foot, yaw))
            out.append(("cone", ((a @ E1, a @ E2, 0.0), (b @ E1, b @ E2, 0.0), prm[2], prm[3]), mt, k))
        elif kind == "ell":
            c = np.array(_xf(prm[0], foot, yaw))
            r = prm[1]
            out.append(("ell", ((c @ E1, c @ E2, 0.0), (r[0], math.hypot(r[1] * C5, r[2] * S5), 1.0)), mt, k))
        else:
            c = np.array(_xf(prm[0], foot, yaw))
            h = prm[1]
            out.append(("box", ((c @ E1, c @ E2, 0.0), (h[0], h[1] * C5 + h[2] * S5, 1.0), prm[2], 0.0),
                        mt, k))
    return out


def body_sdf(parts, px, py, pz, want_mat=False):
    d = None
    best = None
    mat = None
    for kind, prm, mt, k in parts:
        if kind == "cone":
            di = sd_round_cone(px, py, pz, prm[0], prm[1], prm[2], prm[3])
        elif kind == "ell":
            di = sd_ellipsoid(px, py, pz, prm[0], prm[1])
        else:
            di = sd_round_box(px, py, pz, *prm)
        if d is None:
            d = di
            best = di
            if want_mat:
                mat = np.full(di.shape, mt, np.int8)
        else:
            d = smin(d, di, k)
            if want_mat:
                closer = di < best
                mat = np.where(closer, mt, mat)
                best = np.minimum(best, di)
    if want_mat:
        return d, mat
    return d


class Body:
    """A body placed in the world, with its shadow mask stack in the plane perpendicular to AX."""

    T_LEVELS = np.array([0.0, 1.0, 2.5, 4.5, 7.0, 10.0, 14.0, 19.0, 25.0, 33.0, 43.0, 56.0, 72.0])

    def __init__(self, kind, foot, yaw=0.0, cell=0.015):
        self.parts = body_parts(kind)
        self.foot = np.array(foot, float)
        self.yaw = yaw
        self.cell = cell
        c = self.foot + np.array([0.0, 0.95, 0.0])
        self.s0 = float(c @ AX)
        uc, vc = float(c @ E1), float(c @ E2)
        pad = 0.42
        self.u0, self.v0 = uc - 0.75 - pad, vc - 1.1 - pad
        nu = int((1.5 + 2 * pad) / cell)
        nv = int((2.4 + 2 * pad) / cell)
        self.nu, self.nv = nu, nv
        uu = self.u0 + (np.arange(nu) + 0.5) * cell
        vv = self.v0 + (np.arange(nv) + 0.5) * cell
        U, V = np.meshgrid(uu, vv)
        dmin = body_sdf(project_parts(self.parts, self.foot, yaw), U, V, np.zeros_like(U))
        mask = np.clip(0.5 - dmin / cell, 0.0, 1.0).astype(np.float32)
        self.mask = mask
        # penumbra stack: convolve with the limb-darkened solar disc of radius t*tan(0.2665 deg)
        F = np.fft.rfft2(mask)
        stack = []
        for t in self.T_LEVELS:
            R = t * SUN_R / cell
            if R < 0.35:
                stack.append(mask)
                continue
            n = int(math.ceil(R)) + 1
            yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
            rr = np.sqrt(xx * xx + yy * yy) / R
            mu = np.sqrt(np.clip(1 - rr * rr, 0, 1))
            ker = np.where(rr < 1, 0.4 + 0.6 * mu, 0.0)
            # soften the rim by sub-sampling
            ker = ker / ker.sum()
            K = np.zeros((nv, nu))
            K[:2 * n + 1, :2 * n + 1] = ker
            K = np.roll(K, (-n, -n), (0, 1))
            stack.append(np.fft.irfft2(F * np.fft.rfft2(K), s=(nv, nu)).astype(np.float32))
        self.stack = np.clip(np.stack(stack), 0.0, 1.0)

    def sdf(self, px, py, pz, want_mat=False):
        x, y, z = px - self.foot[0], py - self.foot[1], pz - self.foot[2]
        if self.yaw:
            cy, sy = math.cos(self.yaw), math.sin(self.yaw)
            x, z = cy * x - sy * z, sy * x + cy * z
        return body_sdf(self.parts, x, y, z, want_mat)

    def shadow(self, u, v, s):
        """Fraction of the sun hidden by this body at points given in (u, v, s) coordinates."""
        t = s - self.s0
        fu = (u - self.u0) / self.cell - 0.5
        fv = (v - self.v0) / self.cell - 0.5
        inside = (fu > 0) & (fu < self.nu - 2) & (fv > 0) & (fv < self.nv - 2) & (t > -0.5)
        out = np.zeros(u.shape, np.float32)
        if np.any(inside):
            lv = np.interp(t[inside], self.T_LEVELS, np.arange(self.T_LEVELS.size))
            out[inside] = lerp3(self.stack, lv, fv[inside], fu[inside], wrap=False)
        return out


# ----------------------------------------------------------------------------
# 4. Fog: density field and sun optical depth
# ----------------------------------------------------------------------------
class Fog:
    def __init__(self, terrain, rng):
        self.terrain = terrain
        # billow heightfield for the fog top: 512^2 over 200 m
        r11 = np.random.default_rng(11)
        base = np.zeros((512, 512), np.float32)
        for o in range(5):
            n = spectral_noise((512, 512), 2.0, r11, kmin=3 * 2 ** o, kmax=6 * 2 ** o)
            base += 0.5 ** o * np.abs(n)
        base -= base.min()
        base /= base.max()
        self.billow = base
        self.front = spectral_noise((256, 256), 2.6, rng, kmin=2, kmax=36)   # over 64 m
        self.n3 = spectral_noise((64, 64, 64), 3.0, rng, kmin=4, kmax=24)    # over 32 m
        self.ht0, self.ht1 = 1.8, 8.5

    def top(self, x, z):
        b = lerp2(self.billow, (x + 100.0) * 512 / 200.0, (z + 100.0) * 512 / 200.0)
        # the bank is lower towards the sides, so the upper corners clear
        side = 1.0 - 0.3 * smoothstep(14.0, 40.0, np.abs(x - 1.0))
        right = 1.0 - 0.62 * smoothstep(2.5, 11.0, x)          # the bank thins to the right
        return (self.ht0 + self.ht1 * b) * side * right

    def zfront(self, x, y):
        bay = 2.75 * np.exp(-((x + 2.75) / 1.8) ** 2)
        return 2.05 + GAP + bay + 0.3 * lerp2(self.front, x * 4.0, y * 4.0)

    def density(self, x, y, z, want_depth=False):
        zf = self.zfront(x, y)
        d = smoothstep(zf - 0.15, zf + 0.5, z)
        n = lerp3(self.n3, z * 2.0, y * 2.0, x * 2.0)
        ht = self.top(x, z) + 1.3 * lerp3(self.n3, z * 1.1 + 11.0, y * 1.1, x * 1.1 + 5.0) + 0.5 * n
        d = d * smoothstep(ht + 0.3, ht - 0.8, y)
        amp = 0.1 + 0.3 * smoothstep(-1.0, 7.0, y)
        d = d * np.clip(1.0 + amp * n, 0.3, 2.0)
        if want_depth:
            return d, ht - y
        return d


class SunDepth:
    """Optical depth of the fog towards the sun on a grid aligned with AX (cumulative sum)."""

    def __init__(self, fog):
        self.c = 0.55
        self.u0, self.v0, self.s0 = -44.0, -32.0, 0.0
        nu, nv, ns = 160, 108, 104
        self.n = (nu, nv, ns)
        uu = self.u0 + np.arange(nu) * self.c
        vv = self.v0 + np.arange(nv) * self.c
        tau = np.zeros((ns, nv, nu), np.float32)
        U, V = np.meshgrid(uu, vv)
        acc = np.zeros(U.shape, np.float32)
        for i in range(ns):
            s = self.s0 + i * self.c
            x = U * E1[0] + V * E2[0] + s * AX[0]
            y = U * E1[1] + V * E2[1] + s * AX[1]
            z = U * E1[2] + V * E2[2] + s * AX[2]
            d = fog.density(x, y, z).astype(np.float32)
            tau[i] = acc + 0.5 * d * self.c * SIGMA0
            acc = acc + d * self.c * SIGMA0
        self.tau = tau

    def __call__(self, u, v, s):
        return lerp3(self.tau, (s - self.s0) / self.c, (v - self.v0) / self.c,
                     (u - self.u0) / self.c, wrap=False)


def sky_radiance(dy):
    """Antisolar dusk sky: rose low down, deep blue higher (radiance, same units as fog)."""
    el = np.degrees(np.arcsin(np.clip(dy, -1, 1)))
    t = smoothstep(2.0, 34.0, el)[..., None]
    rose = np.array([0.44, 0.27, 0.30])
    blue = np.array([0.050, 0.080, 0.30])
    return rose * (1 - t) + blue * t


# ----------------------------------------------------------------------------
# Volume render
# ----------------------------------------------------------------------------
def render_volume(Wv, need, fog, sunvol, bodies, rng, K=38, LMAX=17.0):
    """Returns per-pixel single-scatter weight S, fog opacity M (=1-T) for needed pixels."""
    f = Wv / 2.0
    idx = np.flatnonzero(need.ravel())
    iy, ix = np.divmod(idx, Wv)
    X = (ix + 0.5 - Wv / 2) / f
    Y = (Wv / 2 - iy - 0.5) / f
    dx = AX[0] + X * E1[0] + Y * E2[0]
    dy = AX[1] + X * E1[1] + Y * E2[1]
    dz = AX[2] + X * E1[2] + Y * E2[2]
    nrm = np.sqrt(dx * dx + dy * dy + dz * dz)
    dx, dy, dz = dx / nrm, dy / nrm, dz / nrm
    # conservative fog entry: fixed point on the lowest possible front
    t = np.full(dx.shape, 1.0)
    for _ in range(6):
        x = t * dx
        y = t * dy
        zlo = 2.05 + GAP - 0.5 + 2.75 * np.exp(-((x + 2.75) / 1.8) ** 2)
        t = np.maximum(t, zlo / np.maximum(dz, 1e-3))
    for _ in range(6):                                   # creep up to the noisy front itself
        zf = fog.zfront(t * dx, t * dy) - 0.25
        t = np.maximum(t, zf / np.maximum(dz, 1e-3))
    t0 = t
    htmax = fog.ht0 + fog.ht1 + 1.5
    t_top = np.where(dy > 1e-3, htmax / np.maximum(dy, 1e-3), 1e9)
    t1 = np.minimum(t0 + LMAX, np.maximum(t_top, t0 + 0.5))
    xi = rng.random(idx.size).astype(np.float32)
    S = np.zeros(idx.size, np.float32)
    Mo = np.zeros(idx.size, np.float32)
    Md = np.zeros(idx.size, np.float32)
    Ms = np.zeros(idx.size, np.float32)
    CH = 4096
    kk = np.arange(K, dtype=np.float32)[:, None]
    for c0 in range(0, idx.size, CH):
        sl = slice(c0, c0 + CH)
        a0, a1 = t0[sl][None, :], t1[sl][None, :]
        L = a1 - a0
        uk = (kk + xi[sl][None, :]) / K
        e = 1.6
        tk = a0 + L * uk ** e
        dtk = L * (((kk + 1) / K) ** e - (kk / K) ** e)
        px = tk * dx[sl][None, :]
        py = tk * dy[sl][None, :]
        pz = tk * dz[sl][None, :]
        dens, below = fog.density(px, py, pz, want_depth=True)
        sig = SIGMA0 * dens.astype(np.float32)
        ska = 0.55 + 0.45 * np.exp(-np.maximum(below, 0.0) / 13.0)
        od = sig * dtk
        tau = np.cumsum(od, 0) - 0.5 * od
        trans = np.exp(-tau)
        w = sig * dtk * trans
        u = px * E1[0] + py * E1[1] + pz * E1[2]
        v = px * E2[0] + py * E2[1] + pz * E2[2]
        s = px * AX[0] + py * AX[1] + pz * AX[2]
        lit = np.exp(-sunvol(u, v, s))
        vh = fog.terrain.sun_horizon(u)
        lit = lit * np.clip(0.5 + (v - vh) / (0.012 + 0.0094 * np.maximum(s - 2.0, 0.0)), 0.0, 1.0)
        # multiply scattered sunlight cannot fill a shadow as large as the ridge's: it diffuses
        # in over a metre or so; skylight still reaches it
        dif = 0.2 + 0.8 * smoothstep(-1.4, 0.25, v - vh)
        bvis = np.ones_like(lit)
        for b in bodies:
            bvis = bvis * (1.0 - b.shadow(u, v, s))
        lit = lit * bvis
        # droplets send most scattered light into a ~2 degree forward lobe, so near the fog face
        # much of the multiply scattered sunlight still travels along the sun line and is cut
        # off by a body just like the direct beam; only the rest is truly diffuse
        dif = dif * (1.0 - FWD * (1.0 - bvis))
        S[sl] = (w * lit).sum(0)
        Mo[sl] = 1.0 - np.exp(-od.sum(0))
        Md[sl] = (w * dif).sum(0)
        Ms[sl] = (w * ska).sum(0)
    return idx, S, Mo, Md, Ms


# ----------------------------------------------------------------------------
# Rock
# ----------------------------------------------------------------------------
def blur(a, sig):
    """Gaussian blur through the FFT (periodic)."""
    ny, nx = a.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.rfftfreq(nx)[None, :]
    g = np.exp(-2 * (math.pi * sig) ** 2 * (kx * kx + ky * ky))
    return np.fft.irfft2(np.fft.rfft2(a) * g, s=a.shape)


class RockTex:
    """Fine rock detail on (x, z): knobs, grain, cracks, tone; self-shadowing by the grazing sun."""

    def __init__(self, terrain, rng):
        self.x0, self.z0 = -10.0, 0.9
        self.h = 0.0068
        nx, nz = 2048, 1024
        self.nx, self.nz = nx, nz
        knobs = spectral_noise((nz, nx), 2.9, rng, kmin=40, kmax=320)     # 4-35 cm
        grain = spectral_noise((nz, nx), 1.6, rng, kmin=250, kmax=900)    # 1.5-6 cm
        cf = spectral_noise((nz, nx), 2.7, rng, kmin=5, kmax=70)          # crack network
        tone = spectral_noise((nz, nx), 3.0, rng, kmin=4, kmax=140)
        spots = spectral_noise((nz, nx), 2.2, rng, kmin=60, kmax=260)     # lichen rosettes
        crack = np.exp(-(cf / 0.04) ** 2) * smoothstep(-0.6, 0.4, tone)
        hgt = 0.0025 * knobs + 0.0006 * grain - 0.006 * crack
        peb = np.zeros_like(hgt)
        for _ in range(700):
            r = rng.uniform(3.0, 9.0) * (1.0 + 2.0 * (rng.random() < 0.08))
            ci, cj = rng.integers(0, nz), rng.integers(0, nx)
            R = int(r) + 2
            i0, i1, j0, j1 = max(0, ci - R), min(nz, ci + R + 1), max(0, cj - R), min(nx, cj + R + 1)
            yy, xx = np.mgrid[i0:i1, j0:j1]
            q = 1.0 - ((yy - ci) ** 2 * rng.uniform(0.7, 1.4) + (xx - cj) ** 2) / (r * r)
            cap = 0.6 * r * self.h * np.sqrt(np.clip(q, 0.0, 1.0))
            peb[i0:i1, j0:j1] = np.maximum(peb[i0:i1, j0:j1], cap)
        hgt = np.maximum(hgt, hgt * 0.3 + peb)
        self.crack = crack.astype(np.float32)
        self.tone = tone
        self.lich = (smoothstep(1.9, 2.5, spots) * smoothstep(-0.2, 0.8, tone)).astype(np.float32)
        self.spk = np.clip(spectral_noise((nz, nx), 0.5, rng, kmin=300, kmax=1000), -2.5, 2.5) * 0.5
        zz = self.z0 + np.arange(nz) * self.h
        xx = self.x0 + np.arange(nx) * self.h
        Xg, Zg = np.meshgrid(xx, zz)
        macro = terrain.height(Xg, Zg)
        q = (hgt + macro + Zg * math.tan(SUN_ELEV)).astype(np.float32)
        run = np.maximum.accumulate(q, axis=0)            # horizon towards the sun (along -z)
        self.lit = np.clip(1.0 + (q - run) / 0.005, 0.0, 1.0).astype(np.float32)
        gz, gx = np.gradient(hgt, self.h)
        self.gx = gx.astype(np.float32)
        self.gz = gz.astype(np.float32)
        self.mips = {}
        for name, arr in (("gx", self.gx), ("gz", self.gz), ("lit", self.lit),
                          ("tone", self.tone), ("crack", self.crack), ("lich", self.lich),
                          ("spk", self.spk)):
            levels = [arr.astype(np.float32)]
            for sig in (2.0, 5.5):
                levels.append(blur(arr, sig).astype(np.float32))
            self.mips[name] = levels

    def look(self, tex, x, z):
        return lerp2(tex, (x - self.x0) / self.h, (z - self.z0) / self.h, wrap=False)

    def look_mip(self, name, x, z, lev):
        L = self.mips[name]
        a = self.look(L[0], x, z)
        b = self.look(L[1], x, z)
        c = self.look(L[2], x, z)
        w1 = np.clip(lev, 0, 1)
        w2 = np.clip(lev - 1, 0, 1)
        return (a * (1 - w1) + b * w1) * (1 - w2) + c * w2


def _ray_dirs(W, X, Y):
    dx = AX[0] + X * E1[0] + Y * E2[0]
    dy = AX[1] + X * E1[1] + Y * E2[1]
    dz = AX[2] + X * E1[2] + Y * E2[2]
    nr = np.sqrt(dx * dx + dy * dy + dz * dz)
    return dx / nr, dy / nr, dz / nr


def march_terrain(terrain, dx, dy, dz, tlo, thi, steps, bis=12):
    """First crossing of the ray below the macro terrain inside [tlo, thi]."""
    n = dx.size
    found = np.zeros(n, bool)
    lo = np.zeros(n)
    hi = np.zeros(n)
    r = np.linspace(0.0, 1.0, steps)
    prev = tlo.copy()
    F0 = tlo * dy - terrain.height(tlo * dx, tlo * dz)
    above = F0 >= 0
    for q in r[1:]:
        tt = tlo * (thi / tlo) ** q
        F = tt * dy - terrain.height(tt * dx, tt * dz)
        newly = (~found) & (F < 0) & above
        lo[newly] = prev[newly]
        hi[newly] = tt[newly]
        found |= newly
        prev = tt
    k = np.flatnonzero(found)
    a, b = lo[k], hi[k]
    ex, ey, ez = dx[k], dy[k], dz[k]
    for _ in range(bis):
        m = 0.5 * (a + b)
        F = m * ey - terrain.height(m * ex, m * ez)
        below = F < 0
        b = np.where(below, m, b)
        a = np.where(below, a, m)
    t = np.zeros(n)
    t[k] = 0.5 * (a + b)
    return found, t


def shade_rock(terrain, rtex, bodies, sun_rgb, dx, dy, dz, t, W):
    x, y, z = t * dx, t * dy, t * dz
    fp = t / (W / 2.0) / np.maximum(-dy, 0.12)        # pixel footprint along the ground (m)
    e = np.maximum(0.012, 0.7 * fp)
    hx = (terrain.height(x + e, z) - terrain.height(x - e, z)) / (2 * e)
    hz = (terrain.height(x, z + e) - terrain.height(x, z - e)) / (2 * e)
    lev = np.clip(np.log2(np.maximum(fp, 1e-4) / rtex.h) - 0.3, 0.0, 2.0)
    flat = np.clip(1.4 - 1.6 * np.sqrt(hx * hx + hz * hz), 0.0, 1.0)
    gx = rtex.look_mip("gx", x, z, lev) * flat
    gz = rtex.look_mip("gz", x, z, lev) * flat
    nx_, ny_, nz_ = -(hx + gx), np.ones_like(x), -(hz + gz)
    nn = np.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
    nx_, ny_, nz_ = nx_ / nn, ny_ / nn, nz_ / nn
    ndl = np.clip(-(nx_ * AX[0] + ny_ * AX[1] + nz_ * AX[2]), 0.0, 1.0)
    selfsh = 1.0 - flat * (1.0 - rtex.look_mip("lit", x, z, lev))
    u = x * E1[0] + y * E1[1] + z * E1[2]
    v = x * E2[0] + y * E2[1] + z * E2[2]
    s = x * AX[0] + y * AX[1] + z * AX[2]
    vis = np.ones_like(x, dtype=np.float32)
    for b in bodies:
        vis = vis * (1.0 - b.shadow(u, v, s))
    tone = rtex.look_mip("tone", x, z, lev)
    crack = rtex.look_mip("crack", x, z, lev)
    alb0 = (np.array([84, 66, 52]) / 255.0) ** 2.2
    spk = rtex.look_mip("spk", x, z, lev)
    joint = terrain.look(terrain.joint, x, z)
    bt = terrain.look(terrain.btone, x, z)
    albedo = alb0[None, :] * (1.0 + 0.16 * np.clip(tone, -2, 2) + 0.3 * spk + 0.12 * bt)[:, None]
    albedo = albedo * (1.0 - 0.6 * joint)[:, None]
    albedo = albedo * (1.0 - 0.55 * crack)[:, None]
    lich = rtex.look_mip("lich", x, z, lev) * 0.8
    albedo = albedo * (1 - lich[:, None]) + lich[:, None] * np.array([0.16, 0.16, 0.10])
    E_SUN = 3.4
    sky_amb = np.array([0.45, 0.55, 0.95]) * 0.45
    fog_amb = np.array([1.0, 0.82, 0.68]) * 0.32
    sun = E_SUN * (ndl * selfsh * vis)[:, None] * sun_rgb[None, :]
    amb = sky_amb[None, :] * (0.55 + 0.45 * ny_)[:, None] \
        + fog_amb[None, :] * np.clip(nz_ + 0.15, 0, 1)[:, None]
    return (albedo * (sun + amb * (1.0 - 0.6 * crack - 0.5 * joint)[:, None])).astype(np.float32)


def rock_top_rows(W, terrain):
    """Highest image row the rock can reach in each column (from the projected lip)."""
    f = W / 2.0
    xs = np.linspace(-16.0, 8.0, 24000)
    ze = terrain.z_edge(xs) - 0.12
    ys = terrain.height(xs, ze) + 0.06
    P = np.stack([xs, ys, ze], 1)
    d = P @ AX
    col = np.floor(W / 2 + f * (P @ E1) / d).astype(int)
    row = W / 2 - f * (P @ E2) / d
    ok = (col >= 0) & (col < W)
    top = np.full(W, float(W))
    np.minimum.at(top, col[ok], row[ok])
    # columns the sampling missed inherit their neighbours
    for _ in range(4):
        top = np.minimum(top, np.minimum(np.roll(top, 1), np.roll(top, -1)) + 1)
    return np.clip(top.astype(int) - 14, 0, W)


def render_rock(W, terrain, rtex, bodies, sun_rgb):
    """Rock radiance (premultiplied) and coverage: centre-ray march, then 2x2 / 4x4 supersampling."""
    f = W / 2.0
    top = rock_top_rows(W, terrain)
    row0 = int(top.min())
    H = W - row0
    ii, jj = np.mgrid[row0:W, 0:W]
    cand = (ii >= top[None, :]).ravel()
    dx, dy, dz = _ray_dirs(W, (jj + 0.5 - W / 2) / f, (W / 2 - ii - 0.5) / f)
    dx, dy, dz = dx.ravel()[cand], dy.ravel()[cand], dz.ravel()[cand]
    ady = np.maximum(-dy, 1e-3)
    tlo = np.clip(0.72 / ady, 0.8, 15.0)
    thi = np.clip(1.95 / ady, 1.0, 16.0)
    h0, t0 = march_terrain(terrain, dx, dy, dz, tlo, np.maximum(thi, tlo * 1.01), 30)
    hit_c = np.zeros(H * W, bool)
    t_c = np.zeros(H * W)
    hit_c[cand] = h0
    t_c[cand] = t0
    hit_c = hit_c.reshape(H, W)
    t_c = t_c.reshape(H, W)
    hp = np.pad(hit_c, 1, mode="edge")
    edge = np.zeros_like(hit_c)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            edge |= hp[1 + oy:1 + oy + H, 1 + ox:1 + ox + W] != hit_c
    rad = np.zeros((W, W, 3), np.float32)
    alpha = np.zeros((W, W), np.float32)
    pi, pj = np.nonzero(hit_c & ~edge)
    ex, ey, ez = _ray_dirs(W, (pj + 0.5 - W / 2) / f, (W / 2 - (pi + row0) - 0.5) / f)
    rad[pi + row0, pj] = shade_rock(terrain, rtex, bodies, sun_rgb, ex, ey, ez, t_c[pi, pj], W)
    alpha[pi + row0, pj] = 1.0
    pi, pj = np.nonzero(edge)
    if pi.size:
        ss = 3
        sub = (np.arange(ss) + 0.5) / ss
        acc = np.zeros((pi.size, 3), np.float32)
        cov = np.zeros(pi.size, np.float32)
        for sy in sub:
            for sx in sub:
                ex, ey, ez = _ray_dirs(W, (pj + sx - W / 2) / f, (W / 2 - (pi + row0) - sy) / f)
                a_ = np.maximum(-ey, 1e-3)
                lo_ = np.clip(0.72 / a_, 0.8, 15.0)
                h, t = march_terrain(terrain, ex, ey, ez, lo_,
                                     np.maximum(np.clip(1.95 / a_, 1.0, 16.0), lo_ * 1.01), 36)
                k = np.flatnonzero(h)
                if k.size:
                    acc[k] += shade_rock(terrain, rtex, bodies, sun_rgb, ex[k], ey[k], ez[k], t[k], W)
                cov += h
        rad[pi + row0, pj] = acc / (ss * ss)
        alpha[pi + row0, pj] = cov / (ss * ss)
    return rad, alpha


# ----------------------------------------------------------------------------
# Companion: sphere-traced SDF figure
# ----------------------------------------------------------------------------
def trace_figure(body, X, Y, sun_rgb, fog_rgb, cloth):
    """Sphere-trace the body SDF for rays through image-plane offsets (X, Y); return hit, radiance."""
    dx, dy, dz = _ray_dirs(0, X, Y)
    c = body.foot + np.array([0.0, 1.0, 0.0])
    # bounding capsule around the whole figure: skip empty space, drop rays that miss it
    a_ = body.foot + np.array([0.0, 0.05, 0.0])
    b_ = body.foot + np.array([0.0, 2.05, 0.0])
    oc = -a_
    ba = b_ - a_
    dist = np.linalg.norm(c)
    t = np.full(dx.size, dist - 0.9)
    hit = np.zeros(dx.size, bool)
    th = np.zeros(dx.size)
    alive = np.arange(dx.size)
    # cheap rejection: distance from the ray to the capsule axis segment, sampled
    ts = np.linspace(dist - 0.9, dist + 0.9, 13)
    near = np.zeros(dx.size, bool)
    for tt in ts:
        px, py, pz = tt * dx + oc[0], tt * dy + oc[1], tt * dz + oc[2]
        hh = np.clip((px * ba[0] + py * ba[1] + pz * ba[2]) / (ba @ ba), 0, 1)
        qx, qy, qz = px - hh * ba[0], py - hh * ba[1], pz - hh * ba[2]
        near |= qx * qx + qy * qy + qz * qz < 0.62 ** 2
    alive = alive[near[alive]]
    for _ in range(80):
        if alive.size == 0:
            break
        ta = t[alive]
        d = body.sdf(ta * dx[alive], ta * dy[alive], ta * dz[alive])
        h_ = d < 0.0007
        hit[alive[h_]] = True
        th[alive[h_]] = ta[h_]
        t[alive] = ta + np.maximum(d, 0.0) * 0.92
        far = t[alive] > dist + 0.9
        alive = alive[~(h_ | far)]
    rgb = np.zeros((dx.size, 3), np.float32)
    k = np.flatnonzero(hit)
    if k.size:
        tk = th[k]
        px, py, pz = tk * dx[k], tk * dy[k], tk * dz[k]
        e = 0.0015
        d0, mat = body.sdf(px, py, pz, want_mat=True)
        nx_ = body.sdf(px + e, py, pz) - body.sdf(px - e, py, pz)
        ny_ = body.sdf(px, py + e, pz) - body.sdf(px, py - e, pz)
        nz_ = body.sdf(px, py, pz + e) - body.sdf(px, py, pz - e)
        nn = np.sqrt(nx_ ** 2 + ny_ ** 2 + nz_ ** 2) + 1e-9
        nx_, ny_, nz_ = nx_ / nn, ny_ / nn, nz_ / nn
        ao = np.ones_like(px)
        for i, hh in enumerate((0.015, 0.04, 0.08, 0.15)):
            dd = body.sdf(px + nx_ * hh, py + ny_ * hh, pz + nz_ * hh)
            ao -= (hh - np.clip(dd, 0, None)) * (1.8 / (i + 1))
        ao = np.clip(ao, 0.2, 1.0)
        pal = np.array([
            (40, 54, 84),     # jacket: slate blue
            (46, 45, 47),     # trousers: charcoal
            (42, 31, 25),     # boots
            (38, 35, 33),     # gloves / neck gaiter
            (96, 42, 36),     # hat: brick wool
            (66, 38, 35),     # pack: oxblood
            (44, 32, 25),     # hair
        ], float) / 255.0
        alb = pal[mat] ** 2.2
        # woven / knitted texture so the cloth is not plastic
        q = lerp3(cloth, pz * 90.0, py * 90.0, px * 90.0)
        q2 = lerp3(cloth, pz * 14.0 + 7.0, py * 14.0, px * 14.0 + 3.0)
        alb = alb * (1.0 + 0.04 * q + 0.06 * q2)[:, None]
        # cloth folds as bump: an anisotropic noise (horizontal creases), tangential gradient only
        eb = 0.008
        sx_, sy_, sz_ = 11.0, 34.0, 11.0

        def fold(a_, b_, c_):
            return lerp3(cloth, c_ * sz_, b_ * sy_, a_ * sx_)
        gxn = fold(px + eb, py, pz) - fold(px - eb, py, pz)
        gyn = fold(px, py + eb, pz) - fold(px, py - eb, pz)
        gzn = fold(px, py, pz + eb) - fold(px, py, pz - eb)
        soft = (mat == M_JACKET) | (mat == M_TROUSER)
        kb = np.where(soft, 0.0032, 0.0012) / (2 * eb)
        gxn, gyn, gzn = gxn * kb, gyn * kb, gzn * kb
        gd = gxn * nx_ + gyn * ny_ + gzn * nz_
        nx_, ny_, nz_ = nx_ - (gxn - gd * nx_), ny_ - (gyn - gd * ny_), nz_ - (gzn - gd * nz_)
        nn = np.sqrt(nx_ ** 2 + ny_ ** 2 + nz_ ** 2) + 1e-9
        nx_, ny_, nz_ = nx_ / nn, ny_ / nn, nz_ / nn
        ndl = np.clip(-(nx_ * AX[0] + ny_ * AX[1] + nz_ * AX[2]), 0, 1)
        E_SUN = 3.4
        sun = E_SUN * ndl[:, None] * sun_rgb[None, :]
        sky = np.array([0.45, 0.55, 0.95]) * 0.20 * (0.5 + 0.5 * ny_)[:, None]
        fogl = fog_rgb[None, :] * (0.40 * np.clip(nz_ + 0.15, 0, 1.15) ** 1.5)[:, None]
        rock = np.array([0.05, 0.04, 0.03]) * np.clip(-ny_, 0, 1)[:, None]
        # faint sheen of a nylon shell: the sun is behind the camera, so it sits where the
        # surface faces us
        hx_, hy_, hz_ = -AX[0] - dx[k], -AX[1] - dy[k], -AX[2] - dz[k]
        hn = np.sqrt(hx_ ** 2 + hy_ ** 2 + hz_ ** 2)
        ndh = np.clip((nx_ * hx_ + ny_ * hy_ + nz_ * hz_) / hn, 0, 1)
        spec = np.where(mat == M_JACKET, 0.05, np.where(mat == M_PACK, 0.03, 0.0)) * ndh ** 28 * ndl
        rgb[k] = alb * (sun * (0.55 + 0.45 * ao)[:, None] + (sky + fogl + rock) * ao[:, None]) \
            + (E_SUN * spec)[:, None] * sun_rgb[None, :]
    return hit, rgb


def render_figure(W, body, sun_rgb, fog_rgb, rng):
    f = W / 2.0
    corners = []
    for dxo in (-0.5, 0.62):
        for dyo in (-0.06, 2.06):
            for dzo in (-0.35, 0.35):
                p = body.foot + np.array([dxo, dyo, dzo])
                d = p @ AX
                corners.append((W / 2 + f * (p @ E1) / d, W / 2 - f * (p @ E2) / d))
    corners = np.array(corners)
    j0, j1 = int(max(0, corners[:, 0].min() - 2)), int(min(W, corners[:, 0].max() + 2))
    i0, i1 = int(max(0, corners[:, 1].min() - 2)), int(min(W, corners[:, 1].max() + 2))
    h, w = i1 - i0, j1 - j0
    cloth = spectral_noise((32, 32, 32), 2.0, rng, kmin=2, kmax=14)
    rgb = np.zeros((h, w, 3), np.float32)
    a = np.zeros((h, w), np.float32)
    ss = 2
    sub = (np.arange(ss) + 0.5) / ss
    ii, jj = np.mgrid[i0:i1, j0:j1]
    for sy in sub:
        for sx in sub:
            hit, c = trace_figure(body, ((jj + sx - W / 2) / f).ravel(), ((W / 2 - ii - sy) / f).ravel(),
                                  sun_rgb, fog_rgb, cloth)
            rgb += c.reshape(h, w, 3)
            a += hit.reshape(h, w)
    rgb /= ss * ss
    a /= ss * ss
    edge = (a > 0) & (a < 1)
    ap = np.pad(a, 1)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            edge |= (ap[1 + oy:1 + oy + h, 1 + ox:1 + ox + w] > 0) != (a > 0)
    pi, pj = np.nonzero(edge)
    if pi.size:
        ss = 4
        sub = (np.arange(ss) + 0.5) / ss
        acc = np.zeros((pi.size, 3), np.float32)
        cov = np.zeros(pi.size, np.float32)
        for sy in sub:
            for sx in sub:
                hit, c = trace_figure(body, (pj + j0 + sx - W / 2) / f, (W / 2 - (pi + i0) - sy) / f,
                                      sun_rgb, fog_rgb, cloth)
                acc += c
                cov += hit
        rgb[pi, pj] = acc / 16
        a[pi, pj] = cov / 16
    return (i0, i1, j0, j1), rgb, a


# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------
def display(rgb, exposure, pivot=0.55, contrast=1.25):
    Y = rgb @ LUM
    x = np.maximum(Y * exposure, 1e-7)
    x = pivot * (x / pivot) ** contrast            # print contrast in log space, pivot on the fog
    fy = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14)
    out = rgb * (fy / np.maximum(Y, 1e-6))[..., None]
    Yo = out @ LUM
    out = Yo[..., None] + 1.1 * (out - Yo[..., None])
    mx = out.max(-1)
    kk = np.where(mx > 1, (1 - Yo) / np.maximum(mx - Yo, 1e-6), 1.0)
    out = Yo[..., None] + np.clip(kk, 0, 1)[..., None] * (out - Yo[..., None])
    mn = out.min(-1)
    kk = np.where(mn < 0, Yo / np.maximum(Yo - mn, 1e-6), 1.0)
    out = Yo[..., None] + np.clip(kk, 0, 1)[..., None] * (out - Yo[..., None])
    out = np.clip(out, 0, 1)
    return np.where(out <= 0.0031308, 12.92 * out, 1.055 * np.power(out, 1 / 2.4) - 0.055)


def soft3(a):
    """Separable [1 2 1]/4 blur: removes per-pixel jitter noise from the march."""
    p = np.pad(a, 1, mode="edge")
    b = 0.25 * p[:-2, 1:-1] + 0.5 * p[1:-1, 1:-1] + 0.25 * p[2:, 1:-1]
    p = np.pad(b, ((0, 0), (1, 1)), mode="edge")
    return (0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]).astype(np.float32)


def upsample(a, W):
    im = Image.fromarray(a.astype(np.float32), mode="F")
    return np.asarray(im.resize((W, W), Image.BICUBIC), dtype=np.float32)


def render(width, height, seed):
    W = width
    rng = np.random.default_rng(seed)
    au, prgb, sun_rgb = phase_table(np.random.default_rng(1000 + seed))
    terrain = Terrain(np.random.default_rng(7 + seed))
    terrain.build_sun_horizon()
    me = Body("me", (0.0, -EYE_H, 0.0))
    cx, cz = COMP_POS
    cy = float(terrain.height(np.array([cx]), np.array([cz]))[0])
    comp = Body("comp", (cx, cy, cz), yaw=math.radians(-8))
    bodies = [me, comp]
    fog = Fog(terrain, np.random.default_rng(21 + seed))
    sunvol = SunDepth(fog)
    rtex = RockTex(terrain, np.random.default_rng(5 + seed))
    rock_rad, rock_a = render_rock(W, terrain, rtex, bodies, sun_rgb)

    # volume at half resolution, only where the rock does not fully cover
    Wv = W // 2
    cov = rock_a.reshape(Wv, 2, Wv, 2).min(axis=(1, 3))
    need = cov < 0.999
    need = need | np.roll(need, 1, 0) | np.roll(need, -1, 0) | np.roll(need, 2, 0)
    idx, S, Mo, Md, Ms = render_volume(Wv, need, fog, sunvol, bodies, rng)
    Sg = np.zeros(Wv * Wv, np.float32)
    Mg = np.ones(Wv * Wv, np.float32)
    Dg = np.ones(Wv * Wv, np.float32)
    Sg[idx] = S
    Mg[idx] = Mo
    Dg[idx] = Md
    Kg = np.ones(Wv * Wv, np.float32)
    Kg[idx] = Ms
    Sg = Sg.reshape(Wv, Wv)
    Mg = Mg.reshape(Wv, Wv)
    Dg = soft3(Dg.reshape(Wv, Wv))
    Kg = soft3(Kg.reshape(Wv, Wv))
    Sg = soft3(Sg)
    S_full = np.clip(upsample(Sg, W), 0, None)
    M_full = np.clip(upsample(Mg, W), 0, 1)
    D_full = np.clip(upsample(Dg, W), 0, 1)
    K_full = np.clip(upsample(Kg, W), 0, 1)
    # full-resolution march where the shadows carry the idea: my spectre and glory, and the
    # companion's shadow; feathered into the half-resolution field
    f2 = W / 1024.0
    roi = np.zeros((W, W), np.float32)
    for (c0, c1, r0, r1) in ((250, 425, 375, 565), (415, 625, 395, 705)):
        c0, c1, r0, r1 = int(c0 * f2), int(c1 * f2), int(r0 * f2), int(r1 * f2)
        yy, xx = np.mgrid[0:W, 0:W]
        e = np.minimum(np.minimum(xx - c0, c1 - xx), np.minimum(yy - r0, r1 - yy)).astype(np.float32)
        roi = np.maximum(roi, smoothstep(2.0, 14.0, e))
    need2 = (roi > 0) & (rock_a < 0.999)
    idx2, S2, Mo2, Md2, Ms2 = render_volume(W, need2, fog, sunvol, bodies, np.random.default_rng(seed + 77))
    for full, vals in ((S_full, S2), (M_full, Mo2), (D_full, Md2), (K_full, Ms2)):
        g = full.copy().ravel()
        g[idx2] = vals
        g = soft3(g.reshape(W, W))
        full[...] = full * (1 - roi) + g * roi

    f = W / 2.0
    jj, ii = np.meshgrid(np.arange(W), np.arange(W))
    X = (jj + 0.5 - W / 2) / f
    Y = (W / 2 - ii - 0.5) / f
    dx = AX[0] + X * E1[0] + Y * E2[0]
    dy = AX[1] + X * E1[1] + Y * E2[1]
    dz = AX[2] + X * E1[2] + Y * E2[2]
    nr = np.sqrt(dx * dx + dy * dy + dz * dz)
    alpha_deg = np.degrees(np.arccos(np.clip(dz / nr * AX[2] + dy / nr * AX[1], -1, 1)))
    P = np.stack([np.interp(alpha_deg, au, prgb[:, c]) for c in range(3)], -1).astype(np.float32)
    K_SS = 1.5
    c_sun = 0.11 * sun_rgb
    c_sky = 0.25 * np.array([0.40, 0.52, 1.0])
    c_ms = c_sun + c_sky
    sky = sky_radiance(dy / nr).astype(np.float32)
    img = K_SS * P * S_full[..., None] + c_sun[None, None, :] * D_full[..., None] \
        + c_sky[None, None, :] * K_full[..., None] + (1.0 - M_full[..., None]) * sky
    img = img * (1 - rock_a[..., None]) + rock_rad
    fog_rgb = 0.62 * sun_rgb + c_ms
    (i0, i1, j0, j1), frgb, fa = render_figure(W, comp, sun_rgb, fog_rgb, np.random.default_rng(3))
    fa = soft3(fa)
    frgb = np.stack([soft3(frgb[..., c]) for c in range(3)], -1)
    img[i0:i1, j0:j1] = img[i0:i1, j0:j1] * (1 - fa[..., None]) + frgb
    out = display(img, exposure=0.52, pivot=0.45)
    # fine grain, a little stronger in the mid-tones, plus dither against banding
    grain = rng.standard_normal((W, W)).astype(np.float32)
    lum = out @ LUM
    out = out + (grain * (0.010 * np.sqrt(np.clip(lum * (1.2 - lum), 0, 1))))[..., None]
    dither = (rng.random(out.shape) - 0.5) / 255.0
    out = np.clip(out + dither, 0, 1)
    return (out * 255 + 0.5).astype(np.uint8)
