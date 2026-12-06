"""Mosaic Theory.

A sleeping household rebuilt by filtered back-projection, one wedge at a time.
Wedge k (clockwise from 12 o'clock) is reconstructed from n_k = 1, 2, 3, 5, 8,
13, 21, 34, 55, 89, 144, 233 noisy parallel-beam projections of the same plan.
The outer ring holds each wedge's own raw projections (its sinogram).

Coordinates: canvas centre is the origin, x east, y north, canvas px.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

N = 1024                      # phantom / projection grid (1 px = 1 canvas px)
VIEWS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233]
R_DISC = 440.0
PLAN_SCALE = 0.94            # plan coords are drawn at 94% so the corners clear the disc edge
R_RING_IN = 452.0
R_RING_OUT = 498.0

INK = (6, 22, 43)
PRUSSIAN = (14, 47, 85)
FLOOR = (47, 86, 131)
WASH = (147, 169, 192)
WHITE = (243, 239, 228)
PAPER = (236, 230, 214)
SEPIA = (150, 108, 60)
STOPS = [0.0, 0.2, 0.42, 0.7, 1.0]


def tone(t):
    t = np.clip(t, 0.0, 1.0)
    out = np.empty(t.shape + (3,), np.float32)
    cols = np.array([INK, PRUSSIAN, FLOOR, WASH, WHITE], np.float32)
    for c in range(3):
        out[..., c] = np.interp(t, STOPS, cols[:, c])
    return out


# ----------------------------------------------------------------------------- phantom
class Raster:
    """Paint shapes onto a supersampled grid; later shapes overwrite earlier ones."""

    def __init__(self, n, ss, scale=1.0):
        self.ss = ss
        self.k = scale
        self.m = n * ss
        self.a = np.zeros((self.m, self.m), np.float32)
        self.half = n / 2.0

    def _box(self, x0, x1, y0, y1):
        ss = self.ss
        c0 = max(int(math.floor((x0 + self.half) * ss)) - 1, 0)
        c1 = min(int(math.ceil((x1 + self.half) * ss)) + 1, self.m)
        r0 = max(int(math.floor((self.half - y1) * ss)) - 1, 0)
        r1 = min(int(math.ceil((self.half - y0) * ss)) + 1, self.m)
        xs = (np.arange(c0, c1) + 0.5) / ss - self.half
        ys = self.half - (np.arange(r0, r1) + 0.5) / ss
        return r0, r1, c0, c1, xs[None, :], ys[:, None]

    def paint(self, mask_fn, bbox, value, add=False):
        r0, r1, c0, c1, X, Y = self._box(*[b * self.k for b in bbox])
        mk = mask_fn(X / self.k, Y / self.k)
        sub = self.a[r0:r1, c0:c1]
        if add:
            sub[mk] += value
        else:
            sub[mk] = value

    def rect(self, x0, x1, y0, y1, v, add=False):
        self.paint(lambda X, Y: (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1),
                   (x0, x1, y0, y1), v, add)

    def rrect(self, x0, x1, y0, y1, rad, v, add=False):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        hx, hy = (x1 - x0) / 2 - rad, (y1 - y0) / 2 - rad

        def f(X, Y):
            dx = np.maximum(np.abs(X - cx) - hx, 0)
            dy = np.maximum(np.abs(Y - cy) - hy, 0)
            return dx * dx + dy * dy <= rad * rad
        self.paint(f, (x0, x1, y0, y1), v, add)

    def ellipse(self, cx, cy, rx, ry, v, add=False):
        self.paint(lambda X, Y: ((X - cx) / rx) ** 2 + ((Y - cy) / ry) ** 2 <= 1.0,
                   (cx - rx, cx + rx, cy - ry, cy + ry), v, add)

    def down(self):
        s = self.ss
        return self.a.reshape(self.m // s, s, self.m // s, s).mean(axis=(1, 3))


def build_phantom():
    R = Raster(N, 2, PLAN_SCALE)
    W, T = 310.0, 12.0           # outer wall: |x|,|y| <= 310, 12 px thick
    I = W - T                    # inner face 298
    t2 = 3.0                     # half-thickness of interior partitions
    # floor slab and outer walls
    R.rect(-W, W, -W, W, 1.0)
    R.rect(-I, I, -I, I, 0.22)
    R.rect(I - 1, W + 1, -35, 35, 0.22)               # front door gap, east wall
    # interior partitions
    R.rect(45, I, 45 - t2, 45 + t2, 1.0)              # hallway north wall
    R.rect(45, I, -45 - t2, -45 + t2, 1.0)            # hallway south wall
    R.rect(45 - t2, 45 + t2, 45, I, 1.0)              # partition x=45, north
    R.rect(45 - t2, 45 + t2, -I, -45, 1.0)            # partition x=45, south
    R.rect(-I, -45, 45 - t2, 45 + t2, 1.0)            # bedroom wall
    R.rect(-I, -120, -45 - t2, -45 + t2, 1.0)         # kitchen wall
    R.rect(225, 265, 40, 50, 0.22)                    # door into study
    R.rect(120, 160, -50, -40, 0.22)                  # door into bathroom
    # --- study / sitting room (NE): sofa, rug, low table, armchair
    R.ellipse(175, 175, 82, 58, 0.08, add=True)       # rug
    R.rrect(100, 250, 258, I, 8, 0.5)                 # sofa
    R.rect(100, 250, 286, I, 0.7)                     # sofa back
    R.rrect(145, 205, 165, 195, 5, 0.55)              # low table
    R.rrect(238, 286, 96, 144, 10, 0.5)               # armchair
    R.rect(276, I, 96, 144, 0.7)                      # its back
    # --- bathroom (SE): bath, toilet, basin
    R.rrect(55, 105, -298, -200, 14, 0.8)             # bath rim
    R.rrect(61, 99, -292, -206, 10, 0.35)             # bath inside
    R.rect(138, 168, -I, -288, 0.7)                   # cistern
    R.ellipse(153, -268, 13, 18, 0.6)                 # toilet bowl
    R.rrect(215, 290, -I, -266, 4, 0.5)               # vanity
    R.ellipse(252, -282, 20, 10, 0.25)                # basin
    # --- kitchen / dining (SW)
    R.rect(-I, -258, -I, -60, 0.55)                   # counter, west wall
    R.rect(-I, -130, -I, -258, 0.55)                  # counter, south wall
    for cy in (-110, -160):                           # hob rings
        for cx in (-288, -268):
            R.ellipse(cx, cy, 8, 8, 0.85)
            R.ellipse(cx, cy, 5, 5, 0.55)
    R.rrect(-205, -165, -292, -264, 6, 0.3)           # sink
    R.ellipse(-165, -165, 52, 52, 0.6)                # table
    for dx, dy in ((80, 0), (-80, 0), (0, 80), (0, -80)):
        R.rrect(-165 + dx - 15, -165 + dx + 15, -165 + dy - 15, -165 + dy + 15, 4, 0.45)
    # --- bedroom (NW)
    R.rect(-I, -258, 60, 140, 0.6)                    # wardrobe
    R.rect(-I + 3, -261, 99, 101, 0.8)                # its door seam
    R.rrect(-140, -112, 262, 292, 4, 0.55)            # bedside table
    bx0, bx1 = -292.0, -148.0
    R.rrect(bx0, bx1, 90, I, 6, 0.42)                 # mattress
    R.rect(bx0, bx1, 284, I, 0.8)                     # headboard
    for hx in (-254.0, -186.0):
        R.rrect(hx - 30, hx + 30, 242, 280, 11, 0.6)  # pillow
    R.rrect(bx0 + 3, bx1 - 3, 94, 236, 5, 0.34)       # duvet
    for hx in (-254.0, -186.0):
        R.ellipse(hx, 160, 27, 66, 0.14, add=True)    # body under the duvet
        R.ellipse(hx, 214, 31, 22, 0.12, add=True)    # shoulders
    R.rect(bx0 + 3, bx1 - 3, 224, 236, 0.6)           # turned-down sheet
    for hx in (-254.0, -186.0):
        R.ellipse(hx, 262, 17, 20, 0.95)              # head rim
        R.ellipse(hx, 262, 15, 18, 0.84)              # head
    # cot (wholly inside the 233-view wedge)
    R.rrect(-95, -40, 195, I, 4, 0.35)
    for i in range(6):
        y = 201 + i * (292 - 201) / 5.0
        R.ellipse(-91, y, 3, 3, 0.95)
        R.ellipse(-44, y, 3, 3, 0.95)
    R.ellipse(-67, 245, 14, 30, 0.7)                  # infant body
    R.rrect(-86, -48, 203, 252, 5, 0.5)               # blanket
    R.ellipse(-67, 236, 13, 22, 0.14, add=True)       # infant under the blanket
    R.ellipse(-67, 280, 9, 10, 0.7)                   # infant head
    return R.down()


# ----------------------------------------------------------------------------- scanner
def project(img, theta):
    """Parallel-beam line integrals for rays along (cos th, sin th): rotate so rays lie
    along rows, then sum each row.  Row i <-> s = N/2 - 0.5 - i,  s = -x sin th + y cos th."""
    rot = img.rotate(-math.degrees(theta), resample=Image.BILINEAR)
    return np.asarray(rot, np.float32).sum(axis=1)


def ramp_filter(npad):
    n = np.arange(npad)
    n = np.where(n > npad // 2, n - npad, n)
    h = np.zeros(npad, np.float64)
    h[0] = 0.25
    odd = (n % 2) != 0
    h[odd] = -1.0 / (math.pi * n[odd]) ** 2
    H = np.real(np.fft.fft(h))
    f = np.abs(np.fft.fftfreq(npad))
    hann = 0.5 * (1 + np.cos(math.pi * f / 0.5))
    return (H * hann).astype(np.float64)


def scan(phantom, rng):
    img = Image.fromarray(phantom.astype(np.float32))
    cache = {}
    raw = []      # per wedge: (n_k, N) noisy line integrals
    for nk in VIEWS:
        P = np.empty((nk, N), np.float32)
        for j in range(nk):
            g = math.gcd(j, nk)
            key = (j // g, nk // g)
            if key not in cache:
                cache[key] = project(img, j * math.pi / nk)
            P[j] = cache[key]
        raw.append(P)
    pmax = max(float(P.max()) for P in raw)
    k = 4.0 / pmax
    I0 = 40000.0
    noisy = []
    for P in raw:
        counts = rng.poisson(I0 * np.exp(-P.astype(np.float64) * k))
        noisy.append((-np.log(np.maximum(counts, 1) / I0)).astype(np.float32))
    return noisy, k


def filt(P, H):
    npad = H.shape[0]
    F = np.fft.rfft(P, n=npad, axis=1) * H[: npad // 2 + 1][None, :]
    return np.fft.irfft(F, n=npad, axis=1)[:, :N].astype(np.float32)


def backproject(Q, xs, ys, nk):
    acc = np.zeros(xs.shape, np.float32)
    bins = np.arange(N, dtype=np.float32)
    for j in range(nk):
        th = j * math.pi / nk
        s = -xs * math.sin(th) + ys * math.cos(th)
        idx = (N / 2.0 - 0.5) - s
        acc += np.interp(idx, bins, Q[j]).astype(np.float32)
    return acc * (math.pi / nk)


# ----------------------------------------------------------------------------- render
def render(width, height, seed):
    rng = np.random.default_rng(seed)
    S = width
    assert S == N and height == N
    phantom = build_phantom()
    noisy, kscale = scan(phantom, rng)
    H = ramp_filter(2 * N)
    filtered = [filt(P, H) for P in noisy]

    # pixel grid
    c = np.arange(N, dtype=np.float32) - (N / 2.0 - 0.5)
    X = np.broadcast_to(c[None, :], (N, N))
    Y = np.broadcast_to(-c[:, None], (N, N))
    R = np.hypot(X, Y)
    PHI = np.degrees(np.arctan2(X, Y)) % 360.0
    K = np.minimum((PHI // 30).astype(np.int32), 11)

    # build check: full 233-view reconstruction of a coarse grid vs the phantom
    sub = (slice(4, N, 8), slice(4, N, 8))
    xs_c, ys_c = X[sub].ravel(), Y[sub].ravel()
    chk = backproject(filtered[11], xs_c, ys_c, VIEWS[11])
    ph_c = phantom[sub].ravel() * kscale
    inside = R[sub].ravel() < R_DISC
    corr = float(np.corrcoef(chk[inside], ph_c[inside])[0, 1])
    if corr < 0.9:
        raise RuntimeError("reconstruction check failed: corr=%.3f" % corr)

    recon = np.zeros((N, N), np.float32)
    inmask = R < R_DISC + 4
    for k, nk in enumerate(VIEWS):
        sel = inmask & (K == k)
        recon[sel] = backproject(filtered[k], X[sel], Y[sel], nk)
    w11 = inmask & (K == 11) & (R > 20)
    scale = float(np.percentile(recon[w11], 99.5))
    r = recon / scale
    t = (r + 0.25) / 1.25
    disc_rgb = tone(t)

    # ---------------------------------------------------------------- paper
    paper = np.empty((N, N, 3), np.float32)
    paper[:] = PAPER
    # vignette in the outer 40 px (soft grey)
    edge = np.minimum(np.minimum(np.arange(N), np.arange(N)[::-1]), 10**6).astype(np.float32)
    dmin = np.minimum(edge[None, :], edge[:, None])
    vig = np.clip(1.0 - dmin / 40.0, 0, 1) ** 2
    paper *= (1.0 - 0.07 * vig)[..., None]
    paper = paper - (np.array([3, 2, 0], np.float32) * vig[..., None])

    img = paper.copy()

    # ---------------------------------------------------------------- disc (4x mask)
    ss = 4
    off = (np.arange(ss) + 0.5) / ss - 0.5
    cov = np.zeros((N, N), np.float32)
    for oy in off:
        for ox in off:
            cov += (np.hypot(X + ox, Y - oy) <= R_DISC)
    cov /= ss * ss
    img = img * (1 - cov[..., None]) + disc_rgb * cov[..., None]

    # ---------------------------------------------------------------- ring
    P_all = np.concatenate(noisy, axis=0)
    starts = np.cumsum([0] + VIEWS[:-1])
    nks = np.array(VIEWS)
    # brushed outer edge: jittered radius
    ph = rng.uniform(0, 2 * math.pi, 6)
    phi_r = np.radians(PHI)
    jitter = (1.0 * np.sin(3 * phi_r + ph[0]) + 0.7 * np.sin(7 * phi_r + ph[1])
              + 0.5 * np.sin(13 * phi_r + ph[2]))
    fine = rng.normal(0, 1, 4096).astype(np.float32)
    fine = np.convolve(np.concatenate([fine, fine[:64]]), np.ones(9) / 9, "same")[:4096]
    fine = fine / (np.abs(fine).max() + 1e-6)
    brush = fine[(PHI / 360 * 4096).astype(np.int32) % 4096]
    r_out = R_RING_OUT + jitter + 0.9 * brush
    band = (R > R_RING_IN - 2) & (R < R_RING_OUT + 8)
    ys_b, xs_b = np.nonzero(band)
    xb, yb = X[band], Y[band]
    rout_b = r_out[band]
    col = np.zeros((xb.size, 3), np.float32)
    cv = np.zeros(xb.size, np.float32)
    s3 = (np.arange(3) + 0.5) / 3 - 0.5
    pr = tone(np.array([0.1], np.float32))[0]
    for oy in s3:
        for ox in s3:
            xx, yy = xb + ox, yb - oy
            rr = np.hypot(xx, yy)
            phi = np.degrees(np.arctan2(xx, yy)) % 360.0
            kk = np.minimum((phi // 30).astype(np.int32), 11)
            nk = nks[kk]
            slot_w = 30.0 / nk
            loc = phi - 30.0 * kk
            j = np.minimum((loc / slot_w).astype(np.int32), nk - 1)
            dc = np.abs(loc - (j + 0.5) * slot_w)
            sw = np.minimum(slot_w, 0.8)
            on = dc <= sw / 2
            sv = (rr - (R_RING_IN + R_RING_OUT) / 2) / ((R_RING_OUT - R_RING_IN) / 2) * 460.0
            sidx = np.clip((N / 2.0 - 0.5) - sv, 0, N - 1)
            i0 = np.floor(sidx).astype(np.int32)
            i1 = np.minimum(i0 + 1, N - 1)
            fr = (sidx - i0).astype(np.float32)
            row = starts[kk] + j
            pv = P_all[row, i0] * (1 - fr) + P_all[row, i1] * fr
            tv = 0.2 + 0.8 * np.clip(pv / 2.6, 0, 1)
            sc = tone(tv)
            sc = np.where(on[:, None], sc, pr[None, :])
            inr = (rr >= R_RING_IN) & (rr <= rout_b)
            col += sc * inr[:, None]
            cv += inr
    col /= np.maximum(cv, 1)[:, None]
    cvf = cv / 9.0
    # warm sepia fringe just beyond the coated edge (thin, uneven chemistry)
    dr = R[band] - rout_b
    fringe = np.clip(1 - np.abs(dr - 2.0) / 3.5, 0, 1) * np.clip(0.55 + 0.35 * brush[band], 0, 1)
    fringe *= (1 - cvf)
    base = img[ys_b, xs_b]
    seg = base * (1 - cvf[:, None]) + col * cvf[:, None]
    sep = np.array(SEPIA, np.float32)
    seg = seg * (1 - fringe[:, None] * 0.55) + sep * (fringe[:, None] * 0.55)
    img[ys_b, xs_b] = seg

    # ---------------------------------------------------------------- hairlines + boss (2x)
    big = Image.new("RGBA", (2 * N, 2 * N), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    cx = cy = N  # centre in 2x coords
    hl = (241, 237, 226, 200)
    for k in range(12):
        a = math.radians(30 * k)
        r0, r1 = 2 * 14, 2 * (R_DISC - 0.5)
        d.line([(cx + r0 * math.sin(a), cy - r0 * math.cos(a)),
                (cx + r1 * math.sin(a), cy - r1 * math.cos(a))], fill=hl, width=2)
        r0, r1 = 2 * (R_RING_IN - 1), 2 * (R_RING_OUT + 4)
        d.line([(cx + r0 * math.sin(a), cy - r0 * math.cos(a)),
                (cx + r1 * math.sin(a), cy - r1 * math.cos(a))], fill=hl, width=2)
    rb = 2 * 12
    d.ellipse([cx - rb, cy - rb, cx + rb, cy + rb], fill=PAPER + (255,),
              outline=PRUSSIAN + (255,), width=2)
    ov = big.resize((N, N), Image.LANCZOS)
    ova = np.asarray(ov, np.float32)
    a = np.clip(ova[..., 3:4] / 255.0, 0, 1)
    img = img * (1 - a) + ova[..., :3] * a

    # ---------------------------------------------------------------- paper grain
    g = rng.normal(0, 1, (N, N)).astype(np.float32)
    gi = Image.fromarray(((g * 40) + 128).clip(0, 255).astype(np.uint8))
    gi = gi.filter(ImageFilter.BoxBlur(1.5))
    g = (np.asarray(gi, np.float32) - 128) / 40.0
    fib = rng.normal(0, 1, (N // 4, N)).astype(np.float32)
    fi = Image.fromarray(((fib * 40) + 128).clip(0, 255).astype(np.uint8)).resize((N, N), Image.BICUBIC)
    fi = fi.filter(ImageFilter.BoxBlur(1))
    fib = (np.asarray(fi, np.float32) - 128) / 40.0
    lum = 1.0 + 0.025 * np.clip(0.6 * g + 0.4 * fib, -1.5, 1.5)
    img = img * lum[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)
