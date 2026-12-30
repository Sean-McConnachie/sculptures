"""One Wing Remembers.

A machine that has been shown five moths, and knows them perfectly, draws a sixth out of random noise.
It is a real reverse diffusion with the exact score of its five pictures (class Machine); nothing is trained.

  left wing    every wing scale is judged by looking at the whole wing: the noise falls back onto one of the five
  right wing   the same noise, levels and equation, but each scale sees only a 61 x 61 window of its neighbours

One site of the lattice = one sample of the diffusion = one physical wing scale, drawn at full resolution.
The five small moths are painted from the very arrays the machine was given.  The noise is the first whose
right wing passes a stated legibility rule (rule()); the rule chooses which mosaic is shown and edits nothing.
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# ---------------------------------------------------------------- anatomy
# Half-moth coordinates: u = 0 at the body, 1 at the wing tip; v runs down.
# On the large moth 1 = 452 canvas units.
BIG = 452.0
FORE = [(.05, .50), (.12, .405), (.24, .30), (.40, .195), (.58, .112), (.76, .058), (.89, .042), (.975, .068), (1.0, .125),
        (.965, .215), (.918, .325), (.888, .45), (.872, .58), (.80, .69), (.62, .735), (.40, .73), (.18, .70), (.05, .66)]
HIND = [(.05, .60), (.40, .62), (.69, .705), (.82, .815), (.868, .95), (.850, 1.09), (.792, 1.215), (.710, 1.32), (.610, 1.405),
        (.500, 1.455), (.385, 1.445), (.275, 1.365), (.172, 1.225), (.095, 1.05), (.055, .88)]
ROOT = ((.05, .56), (.06, .66))
SPAN = ((-50.0, 25.0), (5.0, 85.0))               # angles (degrees) that t = 0..1 covers
VEINS = (np.array([.105, .215, .325, .44, .555, .67, .785, .90]), np.array([.10, .225, .35, .48, .61, .74, .87]))
NX, NY = 230, 345                                 # the lattice of wing scales: one site = one scale = one sample
PITCH = 2.0 / BIG


def ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def hexc(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float)


def mix(a, b, w):
    return a + (b - a) * np.asarray(w)[..., None]


def catmull(points, n=60):
    p = np.array(points, float)
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = []
    for i in range(len(p)):
        a, b, c, d = p[i - 1], p[i], p[(i + 1) % len(p)], p[(i + 2) % len(p)]
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(out)


ANG = np.linspace(-180.0, 180.0, 3600, endpoint=False)


def radius_table(poly, root):
    """Outermost outline radius for each angle about the root."""
    d = poly - np.array(root)
    c, s = np.cos(np.radians(ANG)), np.sin(np.radians(ANG))
    r_out = np.zeros(len(ANG))
    for p, q in zip(d, np.roll(d, -1, 0)):
        e = q - p
        den = c * e[1] - s * e[0]
        den = np.where(np.abs(den) < 1e-12, 1e-12, den)
        r = (p[0] * e[1] - p[1] * e[0]) / den
        k = (p[0] * s - p[1] * c) / den
        r_out = np.where((k >= -1e-9) & (k <= 1 + 1e-9) & (r > r_out), r, r_out)
    return r_out


class Wing:
    """One wing: outline, polar coordinates about the root, and the band coordinate q.

    s = 1 on the true outline.  q = 1 on the outer margin, which is continued past the tip and
    past the rear corner, so bands cross the wing and run off its edges as they do on real moths.
    """

    def __init__(self, i):
        self.root, (self.a0, self.a1), self.veins = ROOT[i], SPAN[i], VEINS[i]
        R = radius_table(catmull((FORE, HIND)[i]), self.root)
        t = (ANG - self.a0) / (self.a1 - self.a0)
        v = np.concatenate([[-.02], self.veins, [1.02]])
        k = np.clip(np.searchsorted(v, t) - 1, 0, len(v) - 2)
        f = np.clip((t - v[k]) / (v[k + 1] - v[k]), 0, 1)
        lo, hi, amp = ((.34, .86, .013), (.10, .92, .020))[i]
        R = R * (1 - amp * ss(lo - .04, lo + .06, t) * (1 - ss(hi - .06, hi + .04, t)) * np.sin(np.pi * f))
        self.R = R
        lo, hi = ((-24.0, 10.0), (20.0, 54.0))[i]
        band = np.interp(np.clip(ANG, lo, hi), ANG, R)
        if i == 0:
            band = band * (1 + .0045 * np.clip(lo - ANG, 0, 40)) * (1 - .004 * np.clip(ANG - hi, 0, 30))
        else:
            band = band * (1 - .0035 * np.clip(ANG - hi, 0, 40))
        ker = np.hanning(61)
        self.B = np.convolve(np.pad(band, 30, mode="edge"), ker / ker.sum(), mode="valid")

    def coords(self, u, v):
        du, dv = u - self.root[0], v - self.root[1]
        r, a = np.hypot(du, dv), np.degrees(np.arctan2(dv, du))
        s = r / np.maximum(np.interp(a, ANG, self.R), 1e-9)
        q = r / np.maximum(np.interp(a, ANG, self.B), 1e-9)
        return s, q, np.clip((a - self.a0) / (self.a1 - self.a0), 0, 1), r, a

    def point(self, q, t):
        a = np.radians(self.a0 + np.asarray(t) * (self.a1 - self.a0))
        r = q * np.interp(np.degrees(a), ANG, self.B)
        return self.root[0] + r * np.cos(a), self.root[1] + r * np.sin(a)

    def cell(self, t):
        """Which gap between two veins, and where in it (0..1)."""
        v = self.veins
        v = np.concatenate([[2 * v[0] - v[1]], v, [2 * v[-1] - v[-2]]])
        k = np.clip(np.searchsorted(v, t) - 1, 0, len(v) - 2)
        return k, np.clip((t - v[k]) / (v[k + 1] - v[k]), 0, 1)

    def outline(self, n=1400):
        a = np.linspace(-180, 180, n, endpoint=False)
        r = np.interp(a, ANG, self.R)
        keep = r > 1e-6
        a, r = np.radians(a[keep]), r[keep]
        return self.root[0] + r * np.cos(a), self.root[1] + r * np.sin(a)


WINGS = (Wing(0), Wing(1))
JJ, II = np.mgrid[0:NY, 0:NX]
U = (II + .5 + .5 * (JJ % 2)) * PITCH
V = (JJ + .5) * PITCH


def anatomy(u, v):
    f, h = WINGS[0].coords(u, v), WINGS[1].coords(u, v)
    fore = f[0] <= 1
    return fore, (h[0] <= 1) & ~fore, f, h


FORE_ON, HIND_ON, CF, CH = anatomy(U, V)
ON = FORE_ON | HIND_ON                            # sites that carry a scale


def lattice_noise(rng, step):
    g = rng.standard_normal((NY // step + 3, NX // step + 3))
    y, x = JJ / step, II / step
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = ss(0, 1, y - y0), ss(0, 1, x - x0)
    return ((g[y0, x0] * (1 - fx) + g[y0, x0 + 1] * fx) * (1 - fy)
            + (g[y0 + 1, x0] * (1 - fx) + g[y0 + 1, x0 + 1] * fx) * fy)


# ---------------------------------------------------------------- the five parents: all the machine is ever shown
NAMES = ("ivory", "cobalt", "jade", "vermilion", "saffron")


def make_parents():
    rng, irr = np.random.default_rng(2027), np.random.default_rng(2028)
    grain = rng.standard_normal((NY, NX))
    wob = .0055 * lattice_noise(rng, 13)
    mott = .55 * lattice_noise(rng, 8) + .35 * lattice_noise(rng, 22) + .35 * grain
    q = np.where(FORE_ON, CF[1], CH[1]) + wob
    fz = q + .0050 * grain                        # edges of marks dissolve scale by scale
    kf, cf = WINGS[0].cell(CF[2])
    kh, ch = WINGS[1].cell(CH[2])
    c, k = np.where(FORE_ON, cf, ch), np.where(FORE_ON, kf, kh + 20)
    jig = rng.uniform(-1, 1, 64)
    cj = jig[k]
    tri = 1 - np.abs(2 * c - 1)                   # 0 on a vein, 1 in the middle of a cell
    bow = np.sin(np.pi * c)
    vein = np.minimum(c, 1 - c)
    fan = ss(.15, .9, q)
    marks = {}

    def ground(stops, veins=None, vw=.10):
        g = np.empty((NY, NX, 3))
        pos = [p for p, _ in stops]
        col = np.array([hexc(h) for _, h in stops])
        for ch_ in range(3):
            g[..., ch_] = np.interp(q + .012 * mott, pos, col[:, ch_])
        if veins:
            g = mix(g, hexc(veins), (1 - ss(vw * .3, vw, vein + .02 * grain)) * ss(.30, .5, q))
        return g * (1 + .045 * mott[..., None])

    out = []
    # IVORY: black zigzags, each crisp on its outer side and smoked on its inner side
    g = ground([(0, "#6E5638"), (.16, "#B79C74"), (.34, "#E6D9BD"), (.62, "#F1E8D4"), (.86, "#E3D3B2"), (.95, "#C2A67C"), (1.02, "#8A6B48")])
    m = np.zeros((NY, NX))
    smoke = m.copy()
    for on, rows in ((FORE_ON, ((.30, .034), (.545, .046), (.775, .050))), (HIND_ON, ((.36, .040), (.70, .054)))):
        for q0, w in rows:
            line = q0 + (.062 * tri - .03 + .012 * cj) * (.35 + .65 * fan)
            d = fz - line
            wid = w * (.75 + .25 * tri + .12 * cj)
            m = np.maximum(m, on * ss(-wid - .006, -wid + .004, d) * (1 - ss(.0, .008, d)))
            smoke = np.maximum(smoke, on * ss(-wid - .085, -wid, d) * (1 - ss(0, .01, d)))
    lun = ss(.905, .915, fz + .025 * tri) * (1 - ss(.945, .955, fz + .025 * tri))
    m = np.maximum(m, .85 * lun)
    g = mix(g, hexc("#A58A63"), .42 * (1 - ss(.02, .075, vein + .015 * grain)) * ss(.30, .5, q))
    g = mix(g, hexc("#7C6242"), .34 * (irr.random((NY, NX)) < .012 + .045 * np.clip(mott - .4, 0, 1)) * ss(.2, .3, q))
    out.append(mix(mix(g, hexc("#9A7C55"), .55 * smoke), hexc("#17110E"), m))
    marks["ivory"] = m > .5
    # COBALT: a row of white spots in the cells between the veins, and a smaller row inside it
    g = ground([(0, "#0D1430"), (.22, "#1B3478"), (.45, "#2C5DBE"), (.70, "#2F63C4"), (.88, "#1F3F91"), (1.02, "#0F1B47")], "#122358", .13)
    m = np.zeros((NY, NX))
    halo = m.copy()
    for wi, on in ((0, FORE_ON), (1, HIND_ON)):
        w = WINGS[wi]
        mid = .5 * (w.veins[1:] + w.veins[:-1])
        for q0, ts, r in ((.80, mid, .036), (.545, mid[1:-1], .027)):
            for n, tt in enumerate(ts):
                cu, cv = w.point(q0 + .010 * jig[n + 30], tt)
                a = math.radians(w.a0 + tt * (w.a1 - w.a0))
                du, dv = U - cu, V - cv
                along, across = du * math.cos(a) + dv * math.sin(a), -du * math.sin(a) + dv * math.cos(a)
                rr = r * (1 + .10 * jig[n + 40])
                d = np.hypot(along / 1.18, across) / rr + .07 * grain + 6 * wob
                m = np.maximum(m, on * (1 - ss(.93, 1.05, d)))
                halo = np.maximum(halo, on * (1 - ss(1.0, 1.75, d)))
    fleck = (fz > .30) & (rng.random((NY, NX)) < .035)
    g = mix(g, hexc("#7FA6E6"), .5 * fleck)
    out.append(mix(mix(g, hexc("#0B1536"), .80 * halo), hexc("#EEF2F7"), m))
    marks["cobalt"] = m > .5
    # JADE: one broad cream band, dark-edged, crisp outside and melting inwards
    g = ground([(0, "#10261F"), (.20, "#1F5344"), (.42, "#3E9075"), (.72, "#57A98A"), (.90, "#3B8B70"), (1.02, "#1C4A3B")], "#235D4B", .10)
    d = fz - np.where(FORE_ON, .60, .62) - (.040 * bow - .02 + .008 * cj) * (.4 + .6 * fan)
    m = ss(-.078, -.050, d) * (1 - ss(.046, .056, d))
    dark = ss(-.115, -.085, d) * (1 - ss(.076, .088, d))
    pale = ss(.10, .13, d) * (1 - ss(.13, .22, d))
    g = mix(g, hexc("#9ED0AE"), .45 * pale)
    out.append(mix(mix(g, hexc("#0F3227"), .92 * dark), hexc("#F3EAC9"), m))
    marks["jade"] = m > .5
    # VERMILION: one great ringed eye on each wing
    g = ground([(0, "#33100D"), (.18, "#7C2516"), (.42, "#C8461E"), (.70, "#D65326"), (.88, "#A93418"), (1.02, "#5A1A12")], "#8E2C18", .09)
    line = fz - .875 - .022 * bow
    g = mix(g, hexc("#4A140F"), .8 * ss(-.022, -.010, line) * (1 - ss(.0, .01, line)))
    g = mix(g, hexc("#EFA070"), .55 * ss(.0, .012, line) * (1 - ss(.012, .035, line)))
    eyes = []
    for wi, on, q0, t0, r in ((0, FORE_ON, .585, .50, .128), (1, HIND_ON, .60, .49, .168)):
        cu, cv = WINGS[wi].point(q0, t0)
        d0 = np.hypot(U - cu, V - cv) / r
        d = d0 + .010 * grain + 1.2 * wob
        g = mix(g, hexc("#5C1A12"), on * .75 * (1 - ss(.98, 1.38, d)))
        e = np.broadcast_to(hexc("#15100F"), (NY, NX, 3))
        e = mix(e, mix(np.broadcast_to(hexc("#E9B84E"), e.shape), hexc("#F7E7B4"), ss(.70, .86, d)), 1 - ss(.865, .89, d))
        e = mix(e, hexc("#1A1420"), 1 - ss(.70, .72, d))
        e = mix(e, mix(np.broadcast_to(hexc("#1D4C96"), e.shape), hexc("#8CC4E2"), ss(.38, .66, d)), 1 - ss(.665, .69, d))
        e = mix(e, hexc("#09080D"), 1 - ss(.385, .41, d))
        gl = np.hypot((U - cu) / r + .13, (V - cv) / r + .17)
        e = mix(e, hexc("#F6F8FA"), 1 - ss(.075, .105, gl))
        g = mix(g, e, on * (1 - ss(.985, 1.015, d)))
        eyes.append(on & (d0 <= 1))
    out.append(g)
    marks["vermilion"] = eyes[0] | eyes[1]
    # SAFFRON: brown ripples, each shaded like a dune on its inner side
    g = ground([(0, "#4A260E"), (.18, "#9C5C1B"), (.38, "#DB982F"), (.68, "#F0B94C"), (.86, "#DE9A34"), (.96, "#AF6722"), (1.02, "#6B3714")])
    m = np.zeros((NY, NX))
    dune = m.copy()
    wave = (-.017 * np.cos(2 * np.pi * c) - .006 * np.cos(4 * np.pi * c + 1) + .010 * cj) * (.3 + .7 * fan)
    for on, rows in ((FORE_ON, np.arange(.23, .93, .11)), (HIND_ON, np.arange(.31, .95, .125))):
        for n, q0 in enumerate(rows):
            d = fz - q0 - wave
            wid = .0125 + .0045 * (n % 2) + .003 * np.sin(7 * np.pi * c + n)
            m = np.maximum(m, on * (1 - ss(wid - .003, wid + .006, np.abs(d))))
            dune = np.maximum(dune, on * ss(-.075, -.01, d) * (1 - ss(0, .01, d)))
    out.append(mix(mix(g, hexc("#A35A1C"), .55 * dune), hexc("#54240E"), m))
    marks["saffron"] = m > .5
    A = np.clip(np.round(np.stack(out)), 0, 255)
    A[:, ~ON] = 0
    return A, eyes, [marks[n] & ON for n in NAMES]


# ---------------------------------------------------------------- reverse diffusion with the exact score
def boxsum(m, h):
    """Sum of each map over the (2h+1) x (2h+1) window centred on every site (float64)."""
    c = np.zeros((m.shape[0], NY + 1, NX + 1))
    np.cumsum(np.cumsum(m, 1), 2, out=c[:, 1:, 1:])
    y0, y1 = np.clip(np.arange(NY) - h, 0, NY), np.clip(np.arange(NY) + h + 1, 0, NY)
    x0, x1 = np.clip(np.arange(NX) - h, 0, NX), np.clip(np.arange(NX) + h + 1, 0, NX)
    a, b = c[:, y1], c[:, y0]
    return a[:, :, x1] - a[:, :, x0] - b[:, :, x1] + b[:, :, x0]


class Machine:
    """A diffusion model that knows five pictures perfectly and nothing else."""

    def __init__(self, A):
        self.mean = A.mean(0)[ON]
        X = A[:, ON] - self.mean
        self.sd = X.std()
        self.mu = (X / self.sd).astype(np.float32)                    # 5 x sites x 3
        self.energy = (self.mu.astype(float) ** 2).sum(-1)
        far = max(math.sqrt(((self.mu[a].astype(float) - self.mu[b]) ** 2).sum()) for a in range(5) for b in range(a))
        self.sigma_max = 3 * far

    def dream(self, dust, window, levels=100):
        """Follow the score from pure noise to a picture.  window = None: every scale sees the whole wing."""
        mu = self.mu
        sig = np.append(np.geomspace(self.sigma_max, .02, levels), 0.0)
        x = dust * np.float32(self.sigma_max)
        box = np.zeros((5, NY, NX))

        def over(m):
            if window is None:
                return m.sum(1)[:, None]
            box[:, ON] = m
            return boxsum(box, window // 2)[:, ON]

        M2 = over(self.energy)
        for a, b in zip(sig[:-1], sig[1:]):
            score = np.stack([(x * m).sum(-1, dtype=np.float64) for m in mu])
            L = (over(score) - .5 * M2) / a ** 2
            w = np.exp(L - L.max(0))
            w = np.broadcast_to((w / w.sum(0)).astype(np.float32), (5, mu.shape[1]))
            guess = sum(wk[:, None] * m for wk, m in zip(w, mu))      # what the picture would be, judged from here
            x = guess + np.float32(b / a) * (x - guess)
        return x, w

    def colours(self, x):
        return np.clip(np.round(x.astype(np.float64) * self.sd + self.mean), 0, 255)


def dust_for(seed, k):
    """The k-th sheet of noise.  (I compared two series of dust, [1, k] and [2, k]; seed 1 shows the second.)"""
    return np.random.default_rng([seed + 1, k]).standard_normal((NY, NX, 3)).astype(np.float32)[ON]


def territories(lab):
    """Connected regions of one parent, by joining horizontal runs with union-find."""
    parent, runs, prev = [], [], []

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for y in range(NY):
        row = lab[y]
        cut = np.flatnonzero(np.diff(row)) + 1
        now = []
        for a, b in zip(np.append(0, cut), np.append(cut, NX)):
            if row[a] >= 0:
                n = len(parent)
                parent.append(n)
                now.append((int(a), int(b), int(row[a]), n))
        for a, b, v, n in now:
            for a2, b2, v2, n2 in prev:
                if v2 == v and a2 < b and a < b2:
                    parent[find(n)] = find(n2)
        runs += [(y, a, b, v, n) for a, b, v, n in now]
        prev = now
    comp = np.full((NY, NX), -1)
    ids, info = {}, []
    for y, a, b, v, n in runs:
        r = find(n)
        if r not in ids:
            ids[r] = len(info)
            info.append([v, 0])
        info[ids[r]][1] += b - a
        comp[y, a:b] = ids[r]
    return comp, info


def rule(left_parent, w, eyes, marks):
    """The legibility rule.  It chooses which mosaic is shown; it never changes one."""
    lab = np.full((NY, NX), -1)
    lab[ON] = w.argmax(0)
    share = np.array([(lab == k).sum() for k in range(5)]) / ON.sum()
    comp, info = territories(lab)
    big = np.array([n for _, n in info if n >= 30], float)
    order = np.sort(big)[::-1]
    median = order[np.searchsorted(np.cumsum(order), order.sum() / 2)]
    width = 2 * math.sqrt(median * 4 / math.pi)
    e = eyes[1]                                    # the great eye of the hindwing
    kept = (np.bincount(comp[e & (lab == 3)], minlength=len(info)) / e.sum()).max()
    lost = max((e & (lab == k)).sum() / e.sum() for k in (0, 1, 2, 4))
    cut = .40 <= kept <= .75 and lost >= .5 * (1 - kept)
    told = 0
    for k in range(5):
        best = max([i for i, (v, _) in enumerate(info) if v == k], key=lambda i: info[i][1], default=None)
        told += best is not None and ((comp == best) & marks[k]).sum() >= .15 * marks[k].sum()
    tests = dict(a=share.min() >= .08 and share.max() <= .45, b=width >= 80, c=cut, d=told >= 3,
                 e=share[left_parent] <= .25, f=left_parent != 3)
    return tests, share, width, lab


# ---------------------------------------------------------------- the painter
LIGHT = np.array([-.46, -.58, .68])
LIGHT = LIGHT / np.linalg.norm(LIGHT)
VELVET = np.array([17., 19., 24.])


class Stage:
    """A supersampled opaque canvas.  Everything is painted back to front; the last mark wins."""

    def __init__(self, width, view=(0.0, 0.0, 1024.0)):
        self.w = width
        self.ox, self.oy, self.units = view       # the part of the canvas shown: all of it, except in close-up tests
        self.over = 3
        self.n = width * self.over
        self.k = self.n / self.units              # samples per canvas unit
        self.buf = np.zeros((self.n, self.n, 3), np.uint8)
        self.flat = self.buf.reshape(-1, 3)

    def scales(self, x, y, ang, L, W, rgb, teeth, whole=False):
        """Wing scales: tapering paddles with a toothed tip, fine ridges and a dark, tucked-in base.

        x, y (units) sit under the visible part of each scale; painted in the order given."""
        k, n = self.k, self.n
        x, y = np.asarray(x) - self.ox, np.asarray(y) - self.oy
        see = (x > -8) & (y > -8) & (x < self.units + 8) & (y < self.units + 8)
        if not see.any():
            return
        x, y, L, W = (np.asarray(a, np.float32)[see] * np.float32(k) for a in (x, y, L, W))
        ang, rgb, teeth = np.asarray(ang, np.float32)[see], np.asarray(rgb, np.float32)[see], np.asarray(teeth, np.float32)[see]
        size = np.maximum(L, W)
        r = int(math.ceil(float(size.max()) * .5 + 1.5))
        g = np.arange(-r, r + 1, dtype=np.float32)
        gx, gy = (a.ravel() for a in np.meshgrid(g, g))
        step = max(1, int(5_000_000 // len(gx)))
        ridges = np.float32(math.pi * 4)
        for i in range(0, len(x), step):
            j = slice(i, i + step)
            c, s = np.cos(ang[j])[:, None], np.sin(ang[j])[:, None]
            l, w = L[j][:, None], W[j][:, None]
            mx, my = x[j][:, None] - (0 if whole else .28) * l * c, y[j][:, None] - (0 if whole else .28) * l * s
            px, py = np.floor(mx), np.floor(my)
            dx, dy = gx + (px + .5 - mx), gy + (py + .5 - my)
            a = (dx * c + dy * s) / l + .5
            hw = .5 * w * (.40 + .60 * np.clip(a * 1.6, 0, 1) ** .8)
            p = (dy * c - dx * s) / hw
            tip = .985 - .10 * p * p - .040 * (1 + np.cos(math.pi * (p + 1) * teeth[j][:, None]))
            col = px + gx
            row = py + gy
            ok = (a > 0) & (a < tip) & (np.abs(p) < 1) & (col >= 0) & (row >= 0) & (col < n) & (row < n)
            who, at = np.nonzero(ok)
            a, p, tip = a[who, at], p[who, at], tip[who, at]
            if whole:
                sh = .62 + .38 * ss(.0, .8, a)
            else:
                sh = .78 + .22 * ss(.42, .84, a)
            sh = sh * (1 - .26 * p * p) * (1 + .10 * np.cos(ridges * p))
            rim = ss(.12, .02, tip - a) * (1 - p * p)
            sh = sh + .10 * rim
            idx = (row[who, at].astype(np.int64) * n + col[who, at].astype(np.int64))
            lum = rgb[j][who] * sh[:, None] + (15 * rim + 5 * sh)[:, None]
            hot = lum > 192                                            # a soft shoulder, so pale scales keep their ridges
            lum[hot] = 192 + 61 * (1 - np.exp((192 - lum[hot]) / 61))
            self.flat[idx] = lum.astype(np.uint8)

    def hairs(self, x, y, ang, bend, L, w, root, tip, taper=.8):
        """Tapering, slightly curved hairs, painted in the order given."""
        k, n = self.k, self.n
        x, y, L, w, ang, bend = (np.asarray(a, np.float32) for a in np.broadcast_arrays(x, y, L, w, ang, bend))
        root, tip = (np.broadcast_to(np.asarray(a, np.float32), (len(x), 3)) for a in (root, tip))
        x, y = x - np.float32(self.ox), y - np.float32(self.oy)
        see = (x > -30) & (y > -30) & (x < self.units + 30) & (y < self.units + 30)
        if not see.any():
            return
        x, y, L, w, ang, bend, root, tip = (a[see] for a in (x, y, L, w, ang, bend, root, tip))
        na = int(math.ceil(float(L.max()) * k * 1.25)) + 2
        nb = int(math.ceil(float(w.max()) * k * 1.3)) + 1
        t = np.linspace(0, 1, na, dtype=np.float32)[None, :, None]
        p = np.linspace(-.5, .5, nb, dtype=np.float32)[None, None, :]
        step = max(1, int(1_500_000 // (na * nb)))
        for i in range(0, len(x), step):
            j = slice(i, i + step)
            a, b, l = ang[j][:, None, None], bend[j][:, None, None], L[j][:, None, None]
            c, s = np.cos(a), np.sin(a)
            f, h = l * (t - b * b * t ** 3 / 6), l * b * t * t / 2
            wid = w[j][:, None, None] * (1 - t) ** taper + .5 / k
            q = p * wid
            cx = ((x[j][:, None, None] + f * c - (h + q) * s) * k).astype(np.int64)
            cy = ((y[j][:, None, None] + f * s + (h + q) * c) * k).astype(np.int64)
            ok = (cx >= 0) & (cy >= 0) & (cx < n) & (cy < n)
            col = root[j][:, None, None] + (tip[j] - root[j])[:, None, None] * t[..., None]
            col = col * (1 - 1.1 * p * p)[..., None]
            col = np.broadcast_to(col, ok.shape + (3,))
            self.flat[(cy * n + cx)[ok]] = np.clip(col[ok], 0, 255).astype(np.uint8)

    def fill(self, polys, rgb):
        im = Image.new("L", (self.n, self.n), 0)
        d = ImageDraw.Draw(im)
        for x, y in polys:
            d.polygon([((float(a) - self.ox) * self.k, (float(b) - self.oy) * self.k) for a, b in zip(x, y)], fill=255)
        box = im.getbbox()
        if box is None:
            return
        m = np.asarray(im.crop(box)) > 0
        self.buf[box[1]:box[3], box[0]:box[2]][m] = rgb

    def shade(self, small):
        """Multiply what is painted so far by a smooth map given at low resolution."""
        im = Image.fromarray(small.astype(np.float32), "F")
        m, rows, u = self.units / 1024 * im.size[0] / self.n, 256, im.size[0] / 1024
        for y in range(0, self.n, rows):
            h = min(rows, self.n - y)
            part = np.asarray(im.resize((self.n, h), Image.BILINEAR, box=(self.ox * u, self.oy * u + y * m, (self.ox + self.units) * u, self.oy * u + (y + h) * m)))
            self.buf[y:y + h] = (self.buf[y:y + h] * part[..., None]).astype(np.uint8)

    def develop(self):
        o, out = self.over, np.empty((self.w, self.w, 3), np.uint8)
        for y in range(0, self.w, 128):
            h = min(128, self.w - y)
            b = self.buf[y * o:(y + h) * o].astype(np.float32) / 255
            b = (b * b).reshape(h, o, self.w, o, 3).mean((1, 3))      # average light, not numbers
            out[y:y + h] = np.sqrt(b) * 255 + .5
        return out


# ---------------------------------------------------------------- shared wing relief: veins, folds, camber
def relief():
    """Height of the wing surface on the site lattice, and the vein mask.  The same for every wing here."""
    f = 4
    im = Image.new("L", (NX * f, NY * f), 0)
    fine = Image.new("L", (NX * f, NY * f), 0)
    for wi in (1, 0):
        w = WINGS[wi]
        v = w.veins
        if wi == 0:
            ta, tb, qc = .30, .665, .43
            starts = [(.24, ta), (.34, ta), (qc, ta), (qc - .03, .43), (qc - .03, .545), (qc, tb), (.29, tb), (.03, .90)]
        else:
            ta, tb, qc = .33, .63, .40
            starts = [(.20, ta), (.31, ta), (qc, .36), (qc - .02, .48), (qc, .60), (.27, tb), (.03, .87)]
        lines = [[(.03, ta), (qc, ta)], [(.03, tb), (qc, tb)], [(qc, ta), (qc - .035, .5 * (ta + tb)), (qc, tb)]]
        for (q0, t0), t1 in zip(starts, v):
            z = np.linspace(0, 1, 30)
            lines.append([(q0 + (1.06 - q0) * a, t0 + (t1 - t0) * (1 - (1 - a) ** 3)) for a in z])
        layer, lf = Image.new("L", im.size, 0), Image.new("L", im.size, 0)
        d, df = ImageDraw.Draw(layer), ImageDraw.Draw(lf)
        for ln in lines:
            q, t = np.array(ln).T
            if len(q) < 10:
                z = np.linspace(0, len(q) - 1, 40)
                q, t = np.interp(z, np.arange(len(q)), q), np.interp(z, np.arange(len(t)), t)
            u, vv = w.point(q, t)
            pts = [(float(a / PITCH * f), float(b / PITCH * f)) for a, b in zip(u, vv)]
            d.line(pts, fill=255, width=5, joint="curve")
            df.line(pts, fill=255, width=4, joint="curve")
        on = Image.fromarray(np.uint8((~HIND_ON & (CF[0] < CH[0]) | FORE_ON if wi == 0 else ~FORE_ON) * 255)).resize(im.size, Image.NEAREST)
        im.paste(layer, (0, 0), on)
        fine.paste(lf, (0, 0), on)

    def down(i, blur):
        return np.asarray(i.filter(ImageFilter.GaussianBlur(blur)).resize((NX, NY), Image.BOX)).astype(float) / 255

    ridge = down(im, 5) * 2.6
    vein = np.clip(down(fine, 2) * 1.6, 0, 1)
    grit = np.random.default_rng(8).uniform(-1, 1, (NY, NX))
    core = ss(.22, .52, down(fine, 1.5) + .08 * grit)                    # the vein itself: a scale or two wide, edged scale by scale
    fore = FORE_ON | (~HIND_ON & (CF[0] < CH[0]))                        # outside the outline: the nearer wing goes on
    t, q = np.where(fore, CF[2], CH[2]), np.where(fore, CF[1], CH[1])
    _, cf = WINGS[0].cell(CF[2])
    _, ch = WINGS[1].cell(CH[2])
    c = np.where(fore, cf, ch)
    fold = -np.sin(np.pi * c) ** 2 * ss(.3, .9, q) * 1.9                 # membrane sags between veins
    camber = -40 * (np.clip(q, 0, 1.1) - .40) ** 2 - 5 * (t - .45) ** 2 * ss(.1, .6, q)
    costa = np.exp(-((1 - np.minimum(CF[0], 1)) * CF[3] * BIG / 5) ** 2) * (1 - ss(.22, .34, CF[2])) * 1.8
    return ridge + fold + camber + costa, vein, core, behind_forewing()


def behind_forewing():
    """Distance (canvas units, on the great moth) from each site behind the forewing to the forewing's edge.

    Sites just off the wing get one too: the outermost scales of the small moths look there."""
    x, y = WINGS[0].outline(700)
    px, py = U[~FORE_ON], V[~FORE_ON]
    best = np.full(len(px), 9.0)
    for x0, y0, x1, y1 in zip(x, y, np.roll(x, -1), np.roll(y, -1)):
        ex, ey = x1 - x0, y1 - y0
        k = np.clip(((px - x0) * ex + (py - y0) * ey) / max(ex * ex + ey * ey, 1e-12), 0, 1)
        best = np.minimum(best, np.hypot(px - x0 - k * ex, py - y0 - k * ey))
    d = np.zeros((NY, NX))
    d[~FORE_ON] = best * BIG
    return d


def lit(height, side):
    """Lambert light plus satin sheen for the right (+1) or left (-1) half."""
    gy, gx = np.gradient(height, 2.0)
    nx, ny = -side * gx, -gy
    nz = 1 / np.sqrt(1 + nx * nx + ny * ny)
    nl = (nx * LIGHT[0] + ny * LIGHT[1] + LIGHT[2]) * nz
    hx, hy, hz = LIGHT + (0, 0, 1)
    hn = math.sqrt(hx * hx + hy * hy + hz * hz)
    nh = np.clip((nx * hx + ny * hy + hz) * nz / hn, 0, 1)
    return np.clip(.24 + .76 * nl / LIGHT[2], .2, 1.5), nh ** 30


def grown(img):
    """Extend the site colours a little past the outline, for lookups that land just outside."""
    g, on = img.copy(), ON.copy()
    for _ in range(6):
        for ax, sh in ((0, 1), (0, -1), (1, 1), (1, -1)):
            r, o = np.roll(g, sh, ax), np.roll(on, sh, ax)
            new = o & ~on
            g[new] = r[new]
            on = on | new
    return g


SMALL = .54                                        # spacing of the scales on the five, in canvas units (2 on the great moth)


def covered(img):
    """What one scale of a small moth covers: a site and its nearest neighbours, averaged as light."""
    g = img.astype(np.float64) ** 2
    for ax in (0, 1):
        g = .72 * g + .14 * (np.roll(g, 1, ax) + np.roll(g, -1, ax))
    return np.sqrt(g)


class Moth:
    def __init__(self, stage, cx, cy, size, turn=0.0, big=False):
        self.st, self.cx, self.cy, self.size, self.big = stage, cx, cy, size, big
        self.c, self.s, self.turn = math.cos(turn), math.sin(turn), turn
        self.v0 = 0.0 if big else .755

    def to(self, side, u, v):
        x, y = side * np.asarray(u) * self.size, (np.asarray(v) - self.v0) * self.size
        return self.cx + x * self.c - y * self.s, self.cy + x * self.s + y * self.c

    def silhouette(self):
        return [self.to(sd, *WINGS[w].outline()) for sd in (-1, 1) for w in (1, 0)]

    def wing(self, side, colour, height_light, sheen, skin, jit, warp, L=7.2, W=2.5):
        """One half: hindwing then forewing, scales laid from the margin in towards the body."""
        st, z = self.st, self.size
        vein, core, behind = skin
        fine = 1.0 if self.big else SMALL / 2.0
        if self.big:
            u, v = U[ON], V[ON]
            fore, F, H = FORE_ON[ON], [a[ON] for a in CF], [a[ON] for a in CH]
            row, col = JJ[ON], II[ON]
        else:                                       # its own weave of scales, each taking the colour of the sites it covers
            p = SMALL / z
            nx, ny = int(1.02 / p), int(1.5 / p)
            jj, ii = np.mgrid[0:ny, 0:nx]
            u, v = ((ii + .5 + .5 * (jj % 2)) * p).ravel(), ((jj + .5) * p).ravel()
            fo, hi, F, H = anatomy(u, v)
            on = fo | hi
            u, v, fore, F, H = u[on], v[on], fo[on], [a[on] for a in F], [a[on] for a in H]
            row = np.clip((v / PITCH).astype(int), 0, NY - 1)
            col = np.clip(np.round(u / PITCH - .5 - .5 * (row % 2)).astype(int), 0, NX - 1)
            L, W = L * fine, W * fine
            colour = covered(colour)
        rgb = colour[row, col].astype(float)
        s, a = np.where(fore, F[0], H[0]), np.radians(np.where(fore, F[4], H[4]))
        t, q = np.where(fore, F[2], H[2]), np.where(fore, F[1], H[1])
        j = jit[row, col]                           # per-site jitter, identical in every moth and on both sides
        below = behind[row, col]                    # the forewing's shadow, all along its rear edge
        shadow = np.where(fore, 1, 1 - .64 * np.exp(-(np.maximum(below - 2, 0) / 6.5) ** 1.4) - .18 * np.exp(-below / 26))
        root = 1 - .35 * np.exp(-(u / .085) ** 2)
        g = height_light[row, col] * shadow * root * (1 - .16 * vein[row, col]) * (1 - (.13 + .20 * ss(.62, .86, q)) * core[row, col]) * (1 + .03 * j[:, 0])
        sp = sheen[row, col] * (24 + 16 * j[:, 5]) * shadow
        glint = (j[:, 6] > .965) * 16 * shadow
        rgb = 1.13 * rgb * g[:, None] * (1 + .02 * j[:, 7:10]) + (sp + glint)[:, None] * (.35 + .65 * rgb / 255)
        sc = fine / z            # jitter scales with the scales
        x, y = self.to(side, u + (j[:, 1] * .74 + warp[row, col, 0]) * sc, v + (j[:, 2] * .74 + warp[row, col, 1]) * sc)
        ang = a + .15 * j[:, 3]
        ang = np.where(side > 0, ang, np.pi - ang) + self.turn
        margin = ss(.955, .985, s)
        ln = L * (1 + .10 * j[:, 4] + .25 * margin)
        wd = W * (1 + .10 * j[:, 5] - .25 * margin)
        teeth = np.floor(2.5 + 1.0 * (j[:, 8] + 1))
        order = np.lexsort((-s, fore))
        st.fill([self.to(side, WINGS[w].root[0] + (np.asarray(o[0]) - WINGS[w].root[0]) * .992,
                         WINGS[w].root[1] + (np.asarray(o[1]) - WINGS[w].root[1]) * .992)
                 for w in (1, 0) for o in [WINGS[w].outline()]], (22, 19, 19))
        for part in (~fore[order], fore[order]):
            o = order[part]
            wi = int(fore[o[0]] == 0)
            self.fringe(side, wi, colour, height_light)
            # ground scales first (broad, dark, tucked away), then the cover scales, as on a real wing
            st.scales(x[o], y[o], ang[o], ln[o] * .95, wd[o] * 1.75, rgb[o] * .83, teeth[o])
            st.scales(x[o], y[o], ang[o], ln[o], wd[o], rgb[o], teeth[o])
            if wi == 0:
                self.rear_edge(side, colour, height_light)
            self.down(side, wi, colour, height_light)

    def rear_edge(self, side, colour, light):
        """The short fringe of the forewing's rear edge, lying over the hindwing."""
        w = WINGS[0]
        rng = np.random.default_rng(83)
        n = 8200 if self.big else 3000
        t = .74 + .66 * rng.random(n)
        a = w.a0 + t * (w.a1 - w.a0)
        R = np.interp(a, ANG, w.R)
        ar, s = np.radians(a), 1 - .012 * rng.random(n)
        u, v = w.root[0] + s * R * np.cos(ar), w.root[1] + s * R * np.sin(ar)
        o = np.flatnonzero((R > .16) & (rng.random(n) < ss(.16, .30, R) * ss(.79, .93, t)))
        rgb = self.lookup(colour, u - .010 * np.cos(ar), v - .012).astype(float) * .86 + np.array([232, 220, 198.]) * .13
        tone = (self.lookup(light, u - .012 * np.cos(ar), v - .012) * (.84 + .42 * rng.random(n)))[:, None]
        L = (1.5 + 2.4 * rng.random(n)) * (.35 + .65 * ss(.2, .6, R)) * (1 if self.big else .34)
        ang = ar + .66 + .24 * rng.standard_normal(n)
        ang = np.where(side > 0, ang, np.pi - ang) + self.turn
        x, y = self.to(side, u, v)
        self.st.hairs(x[o], y[o], ang[o], side * -.4, L[o], (.40 + .2 * rng.random(n))[o] * (1 if self.big else .5), (rgb * tone * .8)[o], np.clip(rgb * tone * 1.1, 0, 250)[o], .55)

    def fringe(self, side, wi, colour, light):
        """Long pale hair-scales standing out from the margin, coloured by the nearest site."""
        w, z = WINGS[wi], self.size
        rng = np.random.default_rng(77 + wi)
        n = int((11000, 10000)[wi] * (1 if self.big else .30))
        t = np.sort(rng.random(n) * 1.5 - .25)
        a = w.a0 + t * (w.a1 - w.a0)
        R = np.interp(a, ANG, w.R)
        lo, hi = ((.33, .80), (.02, .93))[wi]
        outer = ss(lo - .05, lo + .06, t) * (1 - ss(hi - .02, hi + .10, t))
        s = 1 - .035 * rng.random(n)
        ar = np.radians(a)
        u, v = w.root[0] + s * R * np.cos(ar), w.root[1] + s * R * np.sin(ar)
        keep = (u > .03) & (R > .05)
        if wi == 1:
            keep &= WINGS[0].coords(u, v)[0] > .97
        rgb = self.lookup(colour, u - .012 * np.cos(ar), v - .012 * np.sin(ar)).astype(float)
        g = self.lookup(light, u, v)
        pale = rgb * .80 + np.array([232, 220, 198.]) * (.16 + .16 * outer[:, None])
        L = (1.8 + 4.4 * outer) * (.75 + .45 * rng.random(n)) * (1 if self.big else .36)
        wd = (.42 + .24 * rng.random(n)) * (1 if self.big else .55)
        slope = np.interp(a + .8, ANG, w.R) - np.interp(a - .8, ANG, w.R)
        lean = np.where(outer > .02, -.55 * np.arctan2(slope, 2 * np.radians(.8) * R), .5 * (1 if wi == 0 else -1))
        lean = np.where((t < lo), .95 if wi == 0 else .2, np.where(t > hi, -.95, lean))
        ang = ar + lean + .10 * rng.standard_normal(n)
        ang = np.where(side > 0, ang, np.pi - ang) + self.turn
        x, y = self.to(side, u, v)
        o = rng.permutation(n)
        o = o[keep[o]]
        tone = (g * (.82 + .3 * rng.random(n)))[:, None]
        self.st.hairs(x[o], y[o], ang[o], side * .25 * rng.standard_normal(n)[o], L[o], wd[o], (pale * tone * .72)[o], np.clip(pale * tone * 1.12, 0, 250)[o], .55)

    def down(self, side, wi, colour, light):
        """Long silky hairs streaming out of the wing root, each the colour of the site it grows from."""
        w = WINGS[wi]
        rng = np.random.default_rng(91 + wi)
        n = int((1500, 2000)[wi] * (1 if self.big else .2))
        t = rng.random(n) ** (1.0 if wi == 0 else .62)
        a = w.a0 + (-.12 + 1.2 * t) * (w.a1 - w.a0)
        r = (.05 + .27 * rng.random(n) ** 1.7) * (1 if wi == 0 else (.8 + 1.1 * t ** 3))
        ar = np.radians(a)
        u, v = w.root[0] + r * np.cos(ar), w.root[1] + r * np.sin(ar)
        s = r / np.maximum(np.interp(a, ANG, w.R), 1e-9)
        keep = (s < .90) & (u > .03)
        if wi == 1:
            keep &= WINGS[0].coords(u, v)[0] > 1.02
        L = (9 + 15 * rng.random(n)) * np.clip(1.25 - r / .5, .35, 1) * self.size / BIG
        rgb = self.lookup(colour, u, v) * (self.lookup(light, u, v) * (.75 + .5 * rng.random(n)))[:, None]
        ang = ar + .16 * rng.standard_normal(n) + (.10 if wi == 0 else .06)
        ang = np.where(side > 0, ang, np.pi - ang) + self.turn
        x, y = self.to(side, u, v)
        o = np.argsort(-r)
        o = o[keep[o]]
        self.st.hairs(x[o], y[o], ang[o], (side * .35 * rng.standard_normal(n))[o], L[o], .34 * (1 if self.big else .42), (rgb * .7)[o],
                      np.clip(rgb[o] * 1.2 + 14, 0, 250), .5)

    def lookup(self, field, u, v):
        row = np.clip((v / PITCH).astype(int), 0, NY - 1)
        col = np.clip(np.round(u / PITCH - .5 - .5 * (row % 2)).astype(int), 0, NX - 1)
        return field[row, col]

    # ------------------------------------------------------------ the body, shared by all six
    def body(self):
        st, z = self.st, self.size / BIG
        rng = np.random.default_rng(31)
        many = 1.0 if self.big else .21
        thin = z if self.big else z * 1.9
        dark, mid, pale = hexc("#4A3D33"), hexc("#8F7D6A"), hexc("#D8C8AE")

        def put(px, py):                            # body coordinates in large-moth units about (0, 0) = (512, 33)
            return self.to(1, np.asarray(px) / BIG, np.asarray(py) / BIG)

        def form(px, py):
            """How far across the whole body a point lies, -1..1: one round form, so one falloff into the shade."""
            return np.clip(px / np.interp(py, (206, 216, 226, 238, 262, 292, 312, 332, 372, 420, 460, 496), (17, 21, 31, 38, 41, 40, 35, 32, 30, 25, 18, 7)), -1, 1)

        def coat(n, cy, hh, width, length, ang_out, tone, w=.46, spread=.22, cx=0.0, curve=.93):
            """Hairs over a rounded form: n of them, laid from its rear end forward."""
            n = int(n * many)
            t = np.sort(rng.random(n))[::-1]                      # 1 = rear
            p = np.sin((rng.random(n) - .5) * np.pi)               # crowded towards the rim, as on a round form
            hw = width(t)
            px, py = cx + p * hw, cy - hh + 2 * hh * t
            nx = np.clip(.84 * form(px, py) + .12 * p * curve, -.97, .97)
            nz = np.sqrt(1 - nx * nx)
            ny = -.28 + .5 * (t - .35)
            nn = np.sqrt(nx * nx + ny * ny + nz * nz)
            nl = np.clip((nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2]) / nn, 0, 1)
            col = tone(p, t, rng)
            g = (.30 + .95 * nl) * (1 + .16 * rng.standard_normal(n))
            g = g * (1 - .34 * np.exp(-(np.clip(np.hypot((px - 2) / 1.1, py - 201) - 13, 0, 99) / 7) ** 1.5))      # under the head
            col = col * g[:, None]
            ang = np.pi / 2 - ang_out(p, t) + spread * rng.standard_normal(n)
            x, y = put(px, py)
            st.hairs(x, y, ang + self.turn, .5 * p * rng.random(n) * -1, length(p, t) * (.65 + .6 * rng.random(n)) * z,
                     w * thin / z * z, col * .55, np.clip(col * 1.22, 0, 255), .6)

        # soft dark under-body so no wing shows through
        e = np.linspace(0, 2 * np.pi, 80)
        st.fill([put(30 * np.cos(e), 277 + 56 * np.sin(e)), put(20 * np.cos(e) , 392 + 86 * np.sin(e)), put(14 * np.cos(e), 203 + 14 * np.sin(e))], (40, 33, 28))

        def abd_w(t):
            return (31 - 14 * ss(.05, 1, t)) * np.clip(1 - np.clip(t, 0, 1) ** 3.2, .02, 1) ** .6 * (1 - .10 * np.exp(-(t / .1) ** 2)) + .8

        def abd_tone(p, t, r):
            seg = (t * 7.0 + .10 * p * p) % 1.0
            c = mix(mid, pale, .42 * np.exp(-((seg - .78) / .20) ** 2) + .12)
            c = mix(c, dark, .42 * np.exp(-((seg - .06) / .14) ** 2))
            c = mix(c, dark, .50 * np.exp(-(p / .15) ** 2) * (1 - .5 * t))
            return mix(c, hexc("#B07A4C"), .26 * np.ones(len(t)))

        coat(18500, 397, 99, abd_w, lambda p, t: 14 + 9 * t ** 4, lambda p, t: p * (.62 + .30 * (1 - t)) * (1 - .6 * t ** 3), abd_tone, spread=.26)

        def tho_w(t):
            return 37 * np.sqrt(np.clip(1 - np.where(t < .36, (t - .36) / .40, (t - .36) / .70) ** 2, .02, 1))

        def tho_tone(p, t, r):
            c = np.broadcast_to(mid, (len(t), 3))
            c = mix(c, dark, .25 * np.exp(-((t - .30) / .05) ** 2) * (np.abs(p) < .8))
            c = mix(c, dark, .28 * np.exp(-(p / .10) ** 2) * ss(.3, .45, t))
            c = mix(c, hexc("#B07A4C"), .30 * ss(.55, .95, t))
            c = mix(c, pale, .35 * np.exp(-((np.abs(p) - .30) / .12) ** 2) * ss(.35, .5, t))
            return mix(c, dark, .35 * (r.random(len(t)) < .25))

        coat(15000, 280, 64, tho_w, lambda p, t: 16 + 10 * np.abs(p) ** 2 + 6 * t, lambda p, t: p * (1.15 - .55 * t), tho_tone, spread=.26)
        for sd in (-1, 1):                          # the two shoulder tufts, pale along the edge
            coat(4600, 262, 30, lambda t: 13.5 * np.sqrt(np.clip(1 - (2 * t - .9) ** 2 * .82, .03, 1)), lambda p, t: 17 + 6 * t,
                 lambda p, t: sd * (.34 - .30 * t) + .35 * p,
                 lambda p, t, r: mix(mix(np.broadcast_to(mid, (len(t), 3)), pale, .42 * ss(.0, .8, p * sd)), dark, .10 * ss(.1, .9, -p * sd)), cx=sd * 18.5, spread=.18, curve=.42)
        coat(3600, 229, 15, lambda t: 25 * np.sqrt(np.clip(1 - (2 * t - 1) ** 2 * .8, .03, 1)), lambda p, t: 13 + 5 * np.abs(p), lambda p, t: p * 1.25,
             lambda p, t, r: mix(np.broadcast_to(mid, (len(t), 3)), pale, .35 + .55 * ss(.35, .9, t)), spread=.22)
        # head: one rounded crown whose fur flows away from a parting, over the brow, round the eyes, down the neck
        n = int(7600 * many)
        b, rr = rng.uniform(0, 2 * np.pi, n), rng.random(n) ** .5
        hx0, hy0 = 14.6 * rr * np.cos(b), 199.5 + 14.2 * rr * np.sin(b)
        fx, fy = hx0, hy0 - np.clip(hy0, 195.5, 203)
        dist = np.hypot(fx, fy)
        ang0 = np.arctan2(fy, fx) + rng.standard_normal(n) * (.20 + .9 * np.exp(-(dist / 2.2) ** 2))
        beside = np.exp(-((np.abs(hx0) - 13) / 5) ** 2 - ((hy0 - 197.5) / 8) ** 2)        # shorter beside the eyes
        ln0 = (6.2 + 3.6 * ss(200, 212, hy0) + 2.6 * np.exp(-(hx0 / 6) ** 2) * ss(196, 188, hy0)) * (1 - .52 * beside) * (.65 + .6 * rng.random(n))
        nx, ny = .90 * hx0 / 15, .86 * np.where(hy0 > 199.5, .62, 1) * (hy0 - 199.5) / 14.5
        nl = np.clip((nx * LIGHT[0] + ny * LIGHT[1] + np.sqrt(np.clip(1 - nx * nx - ny * ny, .02, 1)) * LIGHT[2]), 0, 1)
        fur = mix(np.broadcast_to(mid, (n, 3)), pale, .50 * np.exp(-(hx0 / 6.5) ** 2) + .12)
        fur = mix(fur, dark, .42 * (rng.random(n) < .22)) * ((.34 + .92 * nl) * (1 + .15 * rng.standard_normal(n)))[:, None]
        rank = np.argsort(-dist)
        outer, side_ = (dist > 6.5) & (hy0 < 194), np.abs(hx0) > 7.5
        bend0 = .5 * rng.standard_normal(n)

        def crown(which):
            o = rank[which[rank]]
            x, y = put(hx0[o], hy0[o])
            st.hairs(x, y, ang0[o] + self.turn, bend0[o], ln0[o] * z, .42 * thin, fur[o] * .55, np.clip(fur[o] * 1.22, 0, 255), .6)

        crown(outer)
        # antennae: feathered combs
        for sd in (-1, 1):
            t = np.linspace(0, 1, 60)
            ax = sd * ((1 - t) ** 2 * 8 + 2 * t * (1 - t) * 36 + t * t * 124)
            ay = (1 - t) ** 2 * 190 + 2 * t * (1 - t) * 112 + t * t * 70
            n = 46 if self.big else 24
            tb = np.linspace(.05, .985, n)
            bx, by = np.interp(tb, t, ax), np.interp(tb, t, ay)
            dx, dy = np.interp(tb, t, np.gradient(ax, t)), np.interp(tb, t, np.gradient(ay, t))
            a = np.arctan2(dy, dx)
            ln = 3.5 + 13.5 * np.sin(np.pi * tb ** .85) ** .9
            for off in (-1, 1):
                x, y = put(bx, by)
                ang = a + off * sd * (1.02 - .25 * tb)
                shade_ = 1.12 if (off * sd < 0) else .86
                c0, c1 = hexc("#6B5A48") * shade_, hexc("#CDB896") * shade_
                st.hairs(x, y, ang + self.turn, -off * sd * .55, ln * z, .58 * thin, c0, c1, .5)
                if self.big:                                    # sensory hairs along every barb
                    m = 16
                    tt = np.tile(np.linspace(.15, .98, m), n)
                    rep = np.repeat(np.arange(n), m)
                    a1 = ang[rep]
                    b1 = -off * sd * .55
                    f, h = ln[rep] * tt, ln[rep] * b1 * tt * tt / 2
                    hx, hy = bx[rep] + f * np.cos(a1) - h * np.sin(a1), by[rep] + f * np.sin(a1) + h * np.cos(a1)
                    for o2 in (-1, 1):
                        x, y = put(hx, hy)
                        st.hairs(x, y, a1 + b1 * tt + o2 * .62, 0, 1.45 * z, .20, hexc("#7C6A55") * shade_, hexc("#B7A283") * shade_, .4)
            x, y = put(ax, ay)
            seg = np.hypot(np.diff(x), np.diff(y))
            st.hairs(x[:-1], y[:-1], np.arctan2(np.diff(y), np.diff(x)), 0, seg * 1.25, (1.9 - 1.1 * t[:-1]) * thin * .9, hexc("#A8957E"), hexc("#D9C8A8"), .05)
        # the rest of the head, over the antenna bases; the eyes sit in it
        crown(~outer & side_)
        for sd in (-1, 1):
            self.eye(put(sd * 15.4, 197.5), 7.2 * z, 8.6 * z, sd)
            m = int(520 * many)                                 # a lid of short hairs lying round the inner rim of the eye
            b = rng.uniform(-1.25, 1.35, m)
            ex, ey = -np.cos(b) * (7.3 + 1.6 * rng.random(m)), np.sin(b) * (8.5 + 1.3 * rng.random(m))
            lx, ly = ex / 7.2, ey / 8.6
            tone = np.where(rng.random(m)[:, None] < .35, dark, mix(mid, pale, .45 * rng.random(m))) * (.62 + .45 * np.clip(-ly * .8 - sd * lx * -.3, -.4, 1))[:, None]
            a = np.arctan2(np.sin(b) * 1.3 + .25, .50 - .25 * np.abs(b))
            x, y = put(sd * (15.4 + ex), 197.5 + ey)
            a = np.where(sd > 0, a, np.pi - a) + .22 * rng.standard_normal(m)
            st.hairs(x, y, a + self.turn, 0, (2.2 + 2.0 * rng.random(m)) * z, .34 * thin, tone * .6, np.clip(tone * 1.2, 0, 255), .6)
        crown(~outer & ~side_)

    def eye(self, at, rx, ry, sd):
        """A compound eye: a dark glossy dome of six-sided facets, each with its own small spark of the light."""
        st, k = self.st, self.st.k
        x, y, rx, ry = (float(at[0]) - st.ox) * k, (float(at[1]) - st.oy) * k, rx * k, ry * k
        m = int(max(rx, ry) + 2)
        x0, y0 = int(x), int(y)
        if min(x0, y0) < m or max(x0, y0) >= st.n - m:
            return
        gy, gx = np.mgrid[-m:m + 1, -m:m + 1].astype(float)
        dx, dy = (gx + x0 + .5 - x) / rx, (gy + y0 + .5 - y) / ry
        d = np.sqrt(dx * dx + dy * dy)
        nz = np.sqrt(np.clip(1 - d * d, 0, 1))
        bend = np.arcsin(np.clip(d, 0, 1)) / np.maximum(d, 1e-6) * 9.5         # facets crowd together towards the rim
        hexa = sum(np.cos(2 * np.pi * (dx * math.cos(b) + dy * math.sin(b)) * bend) for b in (.2, .2 + math.pi / 3, .2 + 2 * math.pi / 3))
        dome = np.clip((hexa + 1.5) / 4.5, 0, 1)
        nl = np.clip(dx * LIGHT[0] + dy * LIGHT[1] + nz * LIGHT[2], 0, 1)
        sky = np.exp(-((dx + .30) ** 2 / .16 + (dy + .40) ** 2 / .10))           # the lamp, broad and soft
        spark = np.exp(-((dx + .34) ** 2 + (dy + .46) ** 2) / .022)
        limb = ss(.70, .98, d) * np.clip(.35 + .9 * (dx * sd * .8 + dy * .5), 0, 1)   # light thrown back by the wing
        c = np.array([15, 10, 9.]) + (nl ** 1.6 * (.45 + .75 * dome))[..., None] * np.array([74, 47, 34.])
        c = c + (sky * (.25 + .95 * dome ** 1.5))[..., None] * np.array([118, 108, 98.]) + (spark * (.55 + .45 * dome))[..., None] * np.array([150, 152, 156.])
        c = c + limb[..., None] * (np.array([46, 40, 31.]) if sd < 0 else np.array([52, 29, 12.]))
        c = c * (.35 + .65 * ss(-1.0, -.35, dx * sd))[..., None] * (1 - .5 * ss(.93, 1.0, d))[..., None]
        on = d <= 1
        part = st.buf[y0 - m:y0 + m + 1, x0 - m:x0 + m + 1]
        part[on] = np.clip(c, 0, 255)[on]


# ---------------------------------------------------------------- the picture
PLACES = (                                         # the five: x, y, tilt
    (118, 776, -.10), (311, 858, -.05), (512, 892, 0.0), (713, 858, .05), (906, 776, .10))


def velvet(st, rng):
    """Bare ground: a one-pixel nap, brushed slightly, with a little more light behind the moth."""
    w, o = st.w, st.over
    nap = rng.standard_normal((w + 8, w + 8)).astype(np.float32)
    nap = (nap + np.roll(nap, 1, 0) * .8 + np.roll(np.roll(nap, 2, 0), 1, 1) * .5) / 1.38
    x = np.arange(w, dtype=np.float32)
    for r in range(0, w, 128):
        h = min(128, w - r)
        yy = (st.oy + np.arange(r, r + h, dtype=np.float32) / w * st.units)[:, None] / 1024
        xx = (st.ox + x[None] / w * st.units) / 1024
        glow = np.exp(-((xx - .47) ** 2 + (yy - .36) ** 2) / .20)
        brush = .035 * np.sin(23 * xx + 9 * yy + 2.2 * np.sin(7 * yy + 3 * xx)) + .03 * np.sin(41 * yy - 13 * xx + 1.7 * np.sin(11 * xx))
        g = .74 + .42 * glow + brush + .165 * nap[r:r + h, :w]
        c = np.clip(VELVET * g[..., None], 0, 255).astype(np.uint8)
        st.buf[r * o:(r + h) * o] = np.repeat(np.repeat(c, o, 0), o, 1)


def loose_dust(st, A, rng, n=70000):
    """Scales from the five parents, carried off by ordinary diffusion."""
    who = rng.integers(0, 5, n)
    row, col = np.nonzero(ON)
    i = rng.integers(0, len(row), n)
    side = np.where(rng.random(n) < .5, -1, 1)
    far = np.exp(rng.uniform(math.log(8), math.log(150), n))
    x = 512 + side * U[row[i], col[i]] * BIG + far * rng.standard_normal(n)
    y = 33 + V[row[i], col[i]] * BIG + far * rng.standard_normal(n)
    dim = rng.uniform(.24, .80, n) * np.exp(-far / 260)
    rgb = A[who, row[i], col[i]] * dim[:, None]
    ang, size, teeth = rng.uniform(0, 2 * np.pi, n), rng.uniform(.8, 1.15, n), rng.integers(2, 5, n)
    clear = np.ones(n, bool)
    for cx, cy, _ in PLACES:
        clear &= np.hypot((x - cx) / 1.25, (y - cy)) > 74
    clear &= rng.random(n) > ss(690, 830, y)                # the five hang on bare velvet
    clear &= (x > -5) & (y > -5) & (x < 1029) & (y < 1029)
    st.scales(x[clear], y[clear], ang[clear], 5.0 * size[clear], 2.75 * size[clear], rgb[clear], teeth[clear], whole=True)


def soft_shadow(moths):
    im = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(im)
    for m in moths:
        off = 9 if m.big else 4
        for x, y in m.silhouette():
            d.polygon([((float(a) + off) / 2, (float(b) + off * 1.5) / 2) for a, b in zip(x, y)], fill=255)
    m = np.asarray(im.filter(ImageFilter.GaussianBlur(5))).astype(np.float32) / 255
    return 1 - .72 * m


WINDOW = 61                                        # sites (122 units) that each scale of the right wing can see
FIRST = 12                                         # for seed 1: dusts 1 to 11 were run and fail the rule; put 1 here to check


def choose(M, eyes, marks, seed):
    """The first dust whose right wing passes the legibility rule (for other seeds, the best of 20)."""
    best = None
    first, last = (FIRST, 40) if seed == 1 else (1, 20)
    for k in range(first, last + 1):
        dust = dust_for(seed, k)
        left, wl = M.dream(dust, None)
        p = int(wl[:, 0].argmax())
        right, w = M.dream(dust, WINDOW)
        tests = rule(p, w, eyes, marks)[0]
        score = 2 * tests["c"] + 2 * tests["e"] + sum(tests.values())
        if best is None or score > best[0]:
            best = (score, left, wl, right, w, k, p, tests)
        if all(tests.values()):
            break
    return best


def paint(seed, sizes_and_views):
    A, eyes, marks = make_parents()
    M = Machine(A)
    _, left, wl, right, w, k, p, tests = choose(M, eyes, marks, seed)
    print("dust", k, "left wing =", NAMES[p], tests)
    # The left wing is one of the five, exactly.
    assert wl[p].min() > .9999
    assert np.array_equal(M.colours(left), A[p][ON])
    # The right wing is none of them, but each of its scales has the very colour that one of the five has at that place
    # (all of them for seed 1; other dusts may leave a few blends on the seams).  All five are there, none above 45%.
    whose = w.argmax(0)
    share = np.bincount(whose, minlength=5) / len(whose)
    taken = (M.colours(right) == A[:, ON][whose, np.arange(len(whose))]).all(-1).mean()
    print("right wing: shares", dict(zip(NAMES, share.round(3).tolist())), "scales taken unchanged", taken)
    assert (w.max(0) > .99).mean() >= .98
    assert seed != 1 or (taken == 1 and share.min() >= .08 and share.max() <= .45)

    def sheet(rgb):
        g = np.zeros((NY, NX, 3))
        g[ON] = rgb
        return grown(g)

    jit = np.random.default_rng(5).uniform(-1, 1, (NY, NX, 10))
    wr = np.random.default_rng(6)
    warp = np.stack([1.1 * lattice_noise(wr, 9), 1.1 * lattice_noise(wr, 9)], -1)   # bends the rows of the weave
    h, *skin = relief()
    light = {}
    for sd in (-1, 1):
        lam, sheen = lit(h, sd)
        light[sd] = (grown(lam[..., None])[..., 0], grown(sheen[..., None])[..., 0])
    for width, view in sizes_and_views:
        st = Stage(width, view)
        rng = np.random.default_rng([seed, 9])
        great = Moth(st, 512, 33, BIG, big=True)
        small = [Moth(st, x, y, 92, turn) for x, y, turn in PLACES]
        velvet(st, rng)
        loose_dust(st, A, rng)
        st.shade(soft_shadow([great] + small))
        for m, a in zip(small, A):
            s = sheet(a[ON])
            for sd in (-1, 1):
                m.wing(sd, s, light[sd][0], light[sd][1], skin, jit, warp)
            m.body()
        great.wing(-1, sheet(M.colours(left)), light[-1][0], light[-1][1], skin, jit, warp)
        great.wing(1, sheet(M.colours(right)), light[1][0], light[1][1], skin, jit, warp)
        great.body()
        yield st.develop()


def render(width, height, seed):
    for picture in paint(seed, [(width, (0.0, 0.0, 1024.0))]):
        return Image.fromarray(picture)
