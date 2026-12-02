"""Double Exposure: The Future of a Mote.

Paraxial branched flow of light, an exact twin experiment, two exposures on one plate.

World A: a lamp at (512, 40) throws a fan of light down through a weakly random refractive
medium.  World B is the same lamp and the same medium plus one refractive mote near the lamp.
Distance down the page is time: for each ray x' = p, p' = -dV/dx (symplectic Euler, dz = 1 row).

What the plate shows, honestly computed:
  * The lamp's light has two parts: a smooth fan (the veil) and a comb of hair-fine pencils.
  * A ray that never touches the mote is bit-identical in both worlds (asserted), so everything
    outside the mote's causal future prints neutral white (c_A + c_B = 1).
  * Inside the future, twin rays separate exponentially.  The smooth veil hardly changes: chaotic
    flow slides each twin along the same folded ray manifold, so the branches belong to the
    medium, not to the light.  Only light that carries identity, the pencils, shows the parting.
"""
import math

import numpy as np
from PIL import Image, ImageDraw

N = 1024
SRC_X, SRC_Z = 512.0, 40
ELL = 9.0                       # medium correlation length (px)
TARGET_L = 160.0                # pilot 1: target Lyapunov length (rows)
HALF = 0.40                     # fan half-width in slope (about 22 degrees)
NF = 220_000                    # veil rays
K, M = 400, 64                  # comb: pencils, rays per pencil
WP = 2.5e-4                     # pencil angular width
MOTE_SLOPE = -0.22              # the mote sits on the ray launched 12.4 degrees left of the fan axis
MZ, MR = 140, 10.0              # mote row and radius (px)
SEP_TARGET = 0.45               # pilot 2: median twin separation (px) at r* = 1023 - 4 L
G_VEIL, G_THR = 0.50, 1.15      # exposure of the two parts of the lamp
C_A = np.array([0.80, 0.55, 0.22])  # world A (no mote): amber
C_B = 1.0 - C_A                     # world B (mote): azure
GROUND = np.array([5, 6, 10]) / 255.0
DEBUG = False


# ----------------------------------------------------------------------------- medium
def medium(rng):
    w = rng.standard_normal((N, N))
    k = np.fft.fftfreq(N) * 2 * np.pi
    kx, kz = k[None, :], k[:, None]
    vh = np.fft.fft2(w) * np.exp(-(kx * kx + kz * kz) * ELL * ELL / 8.0)
    vh /= np.fft.ifft2(vh).real.std()
    fx = np.fft.ifft2(-1j * kx * vh).real.astype(np.float32)        # -dV/dx
    fxx = np.fft.ifft2((kx * kx) * vh).real.astype(np.float32)      # d(-dV/dx)/dx = -Vxx
    return fx, fxx


def lyapunov(fx, fxx, eps, theta=0.0, n=4000):
    """Pilot 1: mean log-stretch per row of the tangent flow over rows 150..1000, p95 of |p|."""
    x = np.full(n, SRC_X); p = theta + np.linspace(-HALF, HALF, n)
    dx = np.zeros(n); dp = np.full(n, 0.02)
    acc = np.zeros(n)
    for z in range(SRC_Z, N):
        xc = np.clip(x, 0, N - 1.001); ix = xc.astype(np.int32); f = xc - ix
        F = fx[z, ix] * (1 - f) + fx[z, ix + 1] * f
        G = fxx[z, ix] * (1 - f) + fxx[z, ix + 1] * f
        p += eps * F; dp += eps * G * dx
        x += p; dx += dp
        if (z - SRC_Z) % 50 == 49:
            nr = np.sqrt(dx * dx + (50.0 * dp) ** 2)
            if z >= 150:
                acc += np.log(nr)
            dx /= nr; dp /= nr
    ok = (x > 0) & (x < N - 1)
    return acc[ok].mean() / (1000 - 150), float(np.percentile(np.abs(p[ok] - theta), 95))


def calibrate_eps(fx, fxx):
    """eps <- eps (lambda_target / lambda)^(3/2), the weak-disorder law lambda ~ eps^(2/3)."""
    eps = 0.012
    for _ in range(3):
        lam, p95 = lyapunov(fx, fxx, eps)
        eps *= ((1.0 / TARGET_L) / lam) ** 1.5
    lam, p95 = lyapunov(fx, fxx, eps)
    if p95 > 0.8:  # stay paraxial: bisect to the largest eps with p95 < 0.8, accept its L
        lo, hi = 0.0, eps
        for _ in range(6):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if lyapunov(fx, fxx, mid)[1] < 0.8 else (lo, mid)
        eps = lo
        lam, p95 = lyapunov(fx, fxx, eps)
    return eps, 1.0 / lam, p95


def trace(fx, p0, z_end, track=()):
    """Plain float64 rays from the lamp (used for aiming and placing the mote)."""
    x = np.full(len(p0), SRC_X); p = np.array(p0, float)
    out = {}
    for z in range(SRC_Z, z_end):
        xc = np.clip(x, 0, N - 1.001); ix = xc.astype(np.int32); f = xc - ix
        p += fx[z, ix] * (1 - f) + fx[z, ix + 1] * f
        x += p
        if z + 1 in track:
            out[z + 1] = x.copy()
    return x, out


def aim(fx):
    """Auto-framing: turn the lamp so the fan's 10-90% span at the bottom is centred."""
    theta = 0.0
    for _ in range(4):
        x, _ = trace(fx, theta + np.linspace(-HALF, HALF, 3001), N)
        alive = (x > 0) & (x < N - 1)
        q10, q90 = np.percentile(x[alive], [10, 90])
        theta -= (0.5 * (q10 + q90) - SRC_X) / (N - SRC_Z) * 0.8
    return theta


# ----------------------------------------------------------------------------- rays
def bump(x, z, mote):
    """Mote V_b = a (1 - r^2/R^2)^2 for r < R; its force is exactly zero outside the disc."""
    mx, a = mote
    d = x - x.dtype.type(mx)
    q = 1.0 - (d * d + x.dtype.type((z - MZ) ** 2)) / x.dtype.type(MR * MR)
    ins = q > 0
    return np.where(ins, x.dtype.type(4.0 * a / (MR * MR)) * d * q, x.dtype.type(0.0)), ins


def run_rays(st, fx, z0, z1, mote, img=None, act=False, hit=None, swept=False, track=None):
    """Advance rays (x, p, w) from row z0 to z1.  act: the mote's force is applied (world B).
    Deposits per row: two-bin linear weights on 1024 columns (veil), or on a 2x grid as the
    segment swept during the row (pencils, so thin threads stay continuous)."""
    x, p, w = st
    top = x.dtype.type(N - 1.001)
    W2 = 2 * N
    for z in range(z0, z1):
        xc = np.clip(x, 0, top)
        ix = xc.astype(np.int32)
        f = xc - ix
        row = fx[z]
        F = row[ix]
        F += (row[ix + 1] - F) * f
        if MZ - MR - 1 <= z <= MZ + MR + 1:
            Fb, ins = bump(x, z, mote)
            if hit is not None:
                hit |= ins
            if act:
                F += Fb
        if swept:
            xo = x.copy()
        p += F
        x += p
        if track is not None and z + 1 in track:
            track[z + 1] = x.copy()
        if img is None:
            continue
        xc = np.clip(x, 0, top)
        w[xc != x] = 0
        if not swept:
            ix = xc.astype(np.int32)
            fw = (xc - ix) * w
            b0 = np.bincount(ix, w, N + 1)
            b1 = np.bincount(ix, fw, N + 1)
            img[z] += (b0 - b1)[:N]
            img[z, 1:] += b1[:N - 1]
        else:
            lo = np.minimum(xo, xc) * 2 + 0.5
            hi = np.maximum(xo, xc) * 2 + 0.5
            span = np.maximum(hi - lo, 1e-6)
            val = w / span
            lo = np.clip(lo, 0, W2 - 1.001); hi = np.clip(hi, 0, W2 - 1.001)
            il = lo.astype(np.int32); ih = hi.astype(np.int32)
            fl = lo - il; fh = hi - ih
            d = (np.bincount(il, val * (1 - fl), W2 + 1) + np.bincount(il + 1, val * fl, W2 + 1)
                 - np.bincount(ih, val * (1 - fh), W2 + 1) - np.bincount(ih + 1, val * fh, W2 + 1))
            img[z] += np.cumsum(d[:W2])


def take(st, idx):
    return [a[idx].copy() for a in st]


def twin(st, fx, mote, img_shape, swept=False, a_cal=None):
    """Exact twin from the shared state at row z0: returns (D_common, D_SA, D_SB, S, sepinfo)."""
    z0, z1 = MZ - int(MR) - 2, MZ + int(MR) + 2
    hit = np.zeros(st[0].size, bool)
    pa = take(st, slice(None)); run_rays(pa, fx, z0, z1, mote, hit=hit)
    S = np.nonzero(hit)[0]; C = np.nonzero(~hit)[0]
    pb = take(st, slice(None)); run_rays(pb, fx, z0, z1, mote, act=True)
    # every ray that never entered the disc is bit-identical in the two worlds
    assert np.array_equal(pa[0][C], pb[0][C]) and np.array_equal(pa[1][C], pb[1][C])
    DC = np.zeros(img_shape, np.float32 if not swept else np.float64)
    DSA = np.zeros_like(DC); DSB = np.zeros_like(DC)
    run_rays(take(st, C), fx, z0, N, mote, DC, swept=swept)
    rows = (300, 400, 550, 700, 850, 1023)
    ta = {r: None for r in rows}; tb = {r: None for r in rows}
    run_rays(take(st, S), fx, z0, N, mote, DSA, swept=swept, track=ta)
    run_rays(take(st, S), fx, z0, N, mote, DSB, act=True, swept=swept, track=tb)
    sep = {r: np.abs(tb[r] - ta[r]) for r in rows}
    sep["xa"] = ta
    return DC, DSA, DSB, S, sep


# ----------------------------------------------------------------------------- imaging
def gblur(img, sx, sz=None):
    """Gaussian blur by FFT with zero padding (no wrap-around)."""
    sz = sx if sz is None else sz
    h, w = img.shape
    ph, pw = int(3 * sz) + 2, int(3 * sx) + 2
    H, W = h + 2 * ph, w + 2 * pw
    buf = np.zeros((H, W)); buf[ph:ph + h, pw:pw + w] = img
    ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.rfftfreq(W)[None, :]
    g = np.exp(-2 * np.pi ** 2 * ((sx * kx) ** 2 + (sz * ky) ** 2))
    out = np.fft.irfft2(np.fft.rfft2(buf) * g, s=(H, W))
    return out[ph:ph + h, pw:pw + w]


def sblur(img, sx, sz):
    """Small Gaussian blur as a separable spatial convolution (no ringing, stays >= 0)."""
    out = img
    for axis, s in ((1, sx), (0, sz)):
        r = int(math.ceil(3 * s))
        wts = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); wts /= wts.sum()
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for j, wj in zip(range(-r, r + 1), wts):
            if axis == 1:
                if j >= 0:
                    acc[:, j:] += wj * out[:, :n - j]
                else:
                    acc[:, :j] += wj * out[:, -j:]
            else:
                if j >= 0:
                    acc[j:] += wj * out[:n - j]
                else:
                    acc[:j] += wj * out[-j:]
        out = acc
    return out


def render(width=1024, height=1024, seed=1):
    rng = np.random.default_rng(seed)
    fx, fxx = medium(rng)

    # Pilot 1: Lyapunov length -> disorder strength.
    eps, L_lam, p95 = calibrate_eps(fx, fxx)
    fxe = (fx * np.float32(eps)).astype(np.float32)
    f64 = fxe.astype(np.float64)
    del fxx

    # Auto-framing: aim the lamp; put the mote on the ray launched at MOTE_SLOPE.
    theta = aim(f64)
    _, tr = trace(f64, [theta + MOTE_SLOPE], MZ + 1, track=(MZ,))
    mx = float(tr[MZ][0])

    z0 = MZ - int(MR) - 2
    # Veil: shared pass up to z0.
    veil = [np.full(NF, SRC_X, np.float32),
            (theta + np.linspace(-HALF, HALF, NF)).astype(np.float32),
            np.ones(NF, np.float32)]
    D0 = np.zeros((N, N), np.float32)
    run_rays(veil, fxe, SRC_Z, z0, (mx, 0.0), D0)

    # Pilot 2 (float64, before the twin pass): mote strength from the linear twin separation.
    hit = np.zeros(NF, bool)
    run_rays(take(veil, slice(None)), fxe, z0, MZ + int(MR) + 2, (mx, 0.0), hit=hit)
    S = np.nonzero(hit)[0]
    sub = S[:: max(1, S.size // 3000)]
    rstar = int(min(max(round(1023 - 4 * L_lam), 260), 900))

    def sep(a):
        sa = [v[sub].astype(np.float64) for v in veil]
        sb = [v[sub].astype(np.float64) for v in veil]
        ta, tb = {rstar: None}, {rstar: None}
        run_rays(sa, f64, z0, rstar, (mx, a), track=ta)
        run_rays(sb, f64, z0, rstar, (mx, a), act=True, track=tb)
        d = np.abs(tb[rstar] - ta[rstar])
        return float(np.median(d[d > 0]))

    a0 = 1e-6
    m1, m2 = sep(a0), sep(a0 / 2)
    a_mote = a0 * SEP_TARGET / m1
    linear = 0.45 <= m2 / m1 <= 0.55
    mote = (mx, a_mote)

    DC, DSA, DSB, Sv, sepv = twin(veil, fxe, mote, (N, N))
    DC += D0
    del veil, D0

    # Comb: K pencils of M rays each (cheap, float64, run on the 2x grid).
    u = (np.arange(M) - (M - 1) / 2) / M * WP
    pc = (theta + np.linspace(-HALF, HALF, K))[:, None] + u[None, :]
    # the comb's teeth are not perfectly even: each pencil gets its own power (same in both worlds)
    pw = np.exp(0.3 * rng.standard_normal(K)); pw /= pw.mean()
    comb = [np.full(K * M, SRC_X), pc.ravel(), np.repeat(pw / M, M)]
    T0 = np.zeros((N, 2 * N))
    run_rays(comb, f64, SRC_Z, z0, mote, T0, swept=True)
    TC, TSA, TSB, Sc, sepc = twin(comb, f64, mote, (N, 2 * N), swept=True)
    TC += T0
    del T0

    # ------------------------------------------------------------------ exposure
    zz = (np.maximum(np.arange(N) - SRC_Z, 12) * 0.84)[:, None]
    vA = sblur(DC + DSA, 0.7, 0.7) * zz / NF * G_VEIL
    vB = sblur(DC + DSB, 0.7, 0.7) * zz / NF * G_VEIL
    del DC, DSA, DSB
    tA = sblur(TC + TSA, 1.2, 0.5); tB = sblur(TC + TSB, 1.2, 0.5)
    del TC, TSA, TSB
    tA = (tA[:, 0::2] + tA[:, 1::2]) * zz / K * G_THR
    tB = (tB[:, 0::2] + tB[:, 1::2]) * zz / K * G_THR
    lin = (vA + tA)[..., None] * C_A + (vB + tB)[..., None] * C_B
    del vA, vB, tA, tB

    # the lamp itself
    yy, xx = np.mgrid[0:N, 0:N]
    r2 = (xx - SRC_X) ** 2 + (yy - SRC_Z) ** 2
    lamp = 40.0 * np.exp(-r2 / (2 * 2.2 ** 2)) + 1.6 * np.exp(-r2 / (2 * 12.0 ** 2)) + 0.18 * np.exp(-r2 / (2 * 55.0 ** 2))
    lin += lamp[..., None]
    del yy, xx, r2, lamp

    for c in range(3):
        ch = lin[..., c]
        lin[..., c] = ch + 0.12 * np.maximum(gblur(ch, 4.0), 0) + 0.05 * np.maximum(gblur(ch, 24.0), 0)

    # film: hue-preserving shoulder on the brightest channel, burning to white at the very top
    m = np.maximum(lin.max(-1, keepdims=True), 1e-9)
    k = -math.log(1 - 0.55)
    Lm = 1 - np.exp(-k * m ** 0.55)
    burn = np.clip((Lm - 0.80) / 0.20, 0, 1) ** 2
    out = (lin / m) * Lm * (1 - burn) + Lm * burn
    out = 1 - (1 - out) * (1 - GROUND)
    out += (rng.random(out.shape) - rng.random(out.shape)) / 255.0  # 1-LSB triangular dither

    # the mote: the only mark that is not light (4x supersampled, LANCZOS)
    img = Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)).convert("RGBA")
    S4, box = 4, 16
    layer = Image.new("RGBA", (2 * box * S4,) * 2, (0, 0, 0, 0))
    dr = ImageDraw.Draw(layer)
    cx = box * S4 + (mx - int(mx)) * S4
    cy = box * S4
    rad = 3.5 * S4
    dr.ellipse((cx - rad - 3, cy - rad - 3, cx + rad + 3, cy + rad + 3), fill=(30, 12, 10, 235))
    dr.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=(227, 66, 51, 255))
    layer = layer.resize((2 * box, 2 * box), Image.LANCZOS)
    img.alpha_composite(layer, (int(mx) - box, MZ - box))
    img = img.convert("RGB")

    if DEBUG:
        arr = np.asarray(img).astype(float) / 255
        chroma = arr.max(-1) - arr.min(-1); lum = arr @ np.array([0.2126, 0.7152, 0.0722])
        xs = sepv["xa"][850]
        lo_, hi_ = int(np.percentile(xs, 5)), int(np.percentile(xs, 95))
        band = (lum[800:, lo_:hi_] > 0.15)
        ftest = (chroma[800:, lo_:hi_][band] > 0.08).mean()
        glob = (chroma[650:][lum[650:] > 0.15] > 0.08).mean()
        th = np.asarray(img.resize((256, 256), Image.BOX)).astype(float) / 255
        tch = (th.max(-1) - th.min(-1))[212:, lo_ // 4:hi_ // 4].mean()
        med = lambda d, r: np.median(d[r])
        fr = lambda d, r: (d[r] > 1).mean()
        txt = (f"eps={eps:.4f} L={L_lam:.0f} p95={p95:.2f} th={theta:.3f} mx={mx:.0f} r*={rstar} a={a_mote:.3g} "
               f"lin={linear} S'={Sv.size / NF:.3f} pen={Sc.size // M} band={lo_}-{hi_} frame={ftest:.2f} glob={glob:.2f} thumb={tch:.3f}")
        txt2 = ("veil med " + "/".join(f"{med(sepv, r):.1f}" for r in (400, 550, 700, 850, 1023)) +
                "  comb>1px " + "/".join(f"{fr(sepc, r):.2f}" for r in (300, 400, 550, 700, 850, 1023)))
        ImageDraw.Draw(img).text((6, 996), txt, fill=(255, 255, 0))
        ImageDraw.Draw(img).text((6, 1010), txt2, fill=(255, 255, 0))
    return img
