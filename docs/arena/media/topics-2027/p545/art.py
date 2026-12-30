"""Count the Wakes.

Two crowded boats were crossing the sea side by side.  One of them is gone.  The sea is solved,
not drawn: both boats are moving pressures on deep water (omega^2 = g k), and one pressure stops
twenty seconds before the picture.  Waves carry their energy at half the speed of their crests,
so the wake it left has run on half way and ends in a broad round front.  Nothing is erased.

  wakes()       the two wakes, in one Fourier step
  random_sea()  the ripples, the same at every size
  shade()       sunlight and sky mirrored by each facet of the water
  boat()        the boat that is left and the 135 people in it, as a small height field
  alongside()   the water its hull breaks: bow waves, chop, foam
  paint()       puts them together
"""
import math

import numpy as np
from PIL import Image

# ---- the scene, in canvas units (1024 across, y down) and metres -----------------------
UPM = 11.8                     # canvas units per metre: the frame is 86.8 m square
SPEED = 2.44                   # both boats, m/s (under five knots); their waves are 3.8 m long
TILT = math.radians(12.0)      # the course: to the right, rising by this angle
HEAD = (math.cos(TILT), -math.sin(TILT))      # unit vector along the course
SIDE = (math.sin(TILT), math.cos(TILT))       # and to starboard, down the page
BOAT = (806.0, 202.0)          # the surviving boat: where it presses on the water,
HULL = (BOAT[0] - 20 * HEAD[0], BOAT[1] - 20 * HEAD[1])    # a little ahead of its middle
APART = 440.0                  # the other sailed this far to starboard, level with it
SINCE = 560.0                  # how far the boats would have gone since it was lost
RUN = 89.0                     # seconds since both boats started
GRAV = 9.81
RISE = 0.165                   # slope of the first full crests behind the round front
S0 = 0.18                      # mirror slope: tan(10.2 deg), sun 20.4 deg from overhead


def wakes(n):
    """Linear deep-water waves of two equal moving pressures; one of them stops existing.
    Returns the slopes along the course and to starboard of it, on an n x n frame."""
    ny, nx, dx = 2048, 3072, 0.165
    sig, a, b = 0.334, 3.3, 0.56
    ky = (2 * np.pi * np.fft.fftfreq(ny, dx))[:, None]
    kx = (2 * np.pi * np.fft.rfftfreq(nx, dx))[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    w = np.sqrt(GRAV * k)
    along = kx * HEAD[0] + ky * HEAD[1]
    aside = kx * SIDE[0] + ky * SIDE[1]
    c = 1.1e-4 * k * k
    tau = SINCE / UPM / SPEED
    frame = 1024.0 / UPM
    x0 = 0.70 * nx * dx                                  # left edge of the frame
    y0 = 0.5 * ny * dx - frame / 2 - 100 * math.sin(TILT)  # top edge
    spec = np.zeros_like(k, complex)
    lost = (BOAT[0] + APART * SIDE[0] - SINCE * HEAD[0], BOAT[1] + APART * SIDE[1] - SINCE * HEAD[1])
    for (bx, by), dead, soft in ((BOAT, 0.0, 0.0), (lost, tau, b)):
        tot = np.zeros_like(spec)
        for s in (1, -1):
            q = c - 1j * s * w - 1j * along * SPEED
            q[np.abs(q) < 1e-4] = 1e-4
            q2 = 0.5 * q * q
            tot += (s / 2j) * (np.exp(q2 * soft * soft) - np.exp(q2 * a * a - q * (RUN - dead))) / q \
                * np.exp((-c + 1j * s * w) * dead)
        spec += tot * np.exp(-1j * (kx * (x0 + bx / UPM) + ky * (y0 + by / UPM)))
    press = -k * np.exp(-0.5 * (k * sig) ** 2)
    press[0, 0] = 0.0
    spec *= press / w
    out = []
    left, top, m = x0 / dx + 0.5, y0 / dx + 0.5, frame / dx
    for kk in (along, aside):
        f = np.fft.irfft2(1j * kk * spec, (ny, nx)).astype(np.float32)
        out.append(np.asarray(Image.fromarray(f).resize((n, n), Image.LANCZOS,
                                                        box=(left, top, left + m, top + m))))
    # one gain for both: the crests behind the round front have slope RISE on the lost course
    r = np.arange(-490, -352, 0.5)
    px = (BOAT[0] + APART * SIDE[0] + r * HEAD[0]) * n / 1024
    py = (BOAT[1] + APART * SIDE[1] + r * HEAD[1]) * n / 1024
    gain = RISE / np.abs(out[0][py.astype(int), px.astype(int)]).max()
    return out[0] * gain, out[1] * gain


def random_sea(n, rng, lo, hi, power, wind, spread, rms, order=2):
    """Random-phase slopes with wavelengths lo..hi canvas units: d/dx, d/dy.  The seeded coefficients
    belong to the frame, not to the pixels, so every size shows the same water."""
    m = min(1023, int(math.ceil(1024.0 / lo)))
    iy = np.arange(-m, m + 1)[:, None]
    ix = np.arange(0, m + 1)[None, :]
    z = rng.standard_normal((2 * m + 1, m + 1)).astype(np.float32) \
        + 1j * rng.standard_normal((2 * m + 1, m + 1)).astype(np.float32)
    k = np.hypot(iy, ix).astype(np.float32)
    k[m, 0] = 1
    band = 1 / (1 + (k * hi / 1024.0) ** -8) / (1 + (k * lo / 1024.0) ** 12)
    th = np.arctan2(iy, ix) - wind
    amp = k ** (power / 2) * np.sqrt(band * ((1 - spread) + spread * np.abs(np.cos(th)) ** order))
    # no ripple runs exactly along the picture's own rows or columns: chance would make a "seam"
    amp *= (1 - np.exp(-(ix / 9.0) ** 2) * (k > 60)) * (1 - np.exp(-(iy / 9.0) ** 2) * (k > 60))
    amp[m, 0] = 0
    z *= amp
    z *= rms / math.sqrt(float((np.abs(z * k) ** 2).sum()) / 2)     # per component, on average
    out = []
    for kk in (ix, iy):
        s = np.zeros((n, n // 2 + 1), np.complex64)
        q = (1j * kk * z * (0.5 * n * n)).astype(np.complex64)
        s[:m + 1, :m + 1] = q[m:]
        s[-m:, :m + 1] = q[:m]
        out.append(np.fft.irfft2(s, (n, n)).astype(np.float32) * math.sqrt(2.0))
    return out[0], out[1]


def lin(rgb):
    c = np.asarray(rgb, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def encode(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


DEEP = lin((2, 16, 26))
SKY = lin((40, 88, 108))
EMBER = lin((196, 112, 48))
GOLD = np.array([1.0, 0.60, 0.17], np.float32)


def shade(t, u, depth=1.0):
    """Radiance of a water facet seen from straight above: t = tilt towards the sun, u = across."""
    d2 = (t - S0) ** 2 + u * u
    glint = np.exp(-d2 / (2 * 0.040 ** 2))
    spark = np.exp(-d2 / (2 * 0.013 ** 2))
    halo = np.exp(-d2 / (2 * 0.052 ** 2))
    back = 1.9 * (1 - np.exp(-0.111 * np.exp(-8.5 * t + 1.5 * np.sqrt(u * u + 1e-4))))
    # the sky away from the sun is not even: its bands show as crisp ripples on the backs of waves
    back *= 0.80
    for at, more in ((0.085, 0.18), (0.150, 0.26), (0.190, 0.24), (0.225, 0.22)):
        back += more / (1 + np.exp((t + at) / 0.007))
    out = np.empty(t.shape + (3,), np.float32)
    for i in range(3):
        out[..., i] = DEEP[i] * depth + SKY[i] * 0.40 * back + GOLD[i] * (1.9 * glint + 3.6 * spark) + EMBER[i] * 0.55 * halo
    return out


def tone(x):
    y = 1 - np.exp(-x)
    # very bright glints lose their colour, as they do in the eye
    lum = (y @ np.array([.25, .65, .10], np.float32))[..., None]
    return y + (np.array([1.0, .93, .76], np.float32) - y) * np.clip((lum - .62) * 2.7, 0, 1) ** 1.4


# ---- the surviving boat and the people in it: a small height field, seen from above ----
# Boat coordinates are metres: a = forward, b = to starboard, z = up from the water.
LONG, BEAM = 17.0, 3.05
FLOOR, GUNWALE = 0.08, 0.78
RIM = 0.25                     # the painted plank along the top, three canvas units


def half_beam(a):
    """Half width of the hull at the rim: a fine raked bow, a slightly fuller stern."""
    f = np.clip(a / (LONG / 2), -1, 1)
    e = np.where(f > 0, 2.1, 2.7)
    return 0.5 * BEAM * np.clip(1 - np.abs(f) ** e, 0, 1) ** 0.82


def smax(a, b, k):
    d = np.maximum(k - np.abs(a - b), 0)
    return np.maximum(a, b) + d * d / (4 * k)


def limb(A, B, p, q, r0, r1):
    """Height of a round-ended tapering limb from p to q; falls away steeply outside it."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    h = np.clip(((A - p[0]) * dx + (B - p[1]) * dy) / (dx * dx + dy * dy + 1e-6), 0, 1)
    r = r0 + (r1 - r0) * h
    d2 = ((A - p[0] - h * dx) ** 2 + (B - p[1] - h * dy) ** 2) / (r * r)
    return p[2] + (q[2] - p[2]) * h + r * np.sqrt(np.maximum(1 - d2, 0)) - 16 * r * np.maximum(d2 - 1, 0)


def egg(A, B, c, f, rl, rw, rz):
    """An ellipsoid head-shape: rl along the unit vector f, rw across it, rz high."""
    u = ((A - c[0]) * f[0] + (B - c[1]) * f[1]) / rl
    v = (-(A - c[0]) * f[1] + (B - c[1]) * f[0]) / rw
    d2 = u * u + v * v
    return c[2] + rz * np.sqrt(np.maximum(1 - d2, 0)) - 16 * rz * np.maximum(d2 - 1, 0)


FOAM = 1.5 * lin((214, 208, 190))
AIR = lin((58, 112, 118))
CLOTH = [(52, 70, 104), (206, 200, 186), (188, 196, 202), (44, 58, 88), (92, 116, 140), (120, 142, 160), (168, 124, 62), (150, 112, 70),
         (120, 120, 116), (84, 86, 90), (214, 206, 190), (196, 188, 172), (92, 94, 66), (70, 80, 66),
         (62, 92, 98), (136, 126, 108), (182, 154, 96), (60, 58, 66), (104, 84, 92), (226, 222, 214)]
PALE = [(226, 218, 202), (174, 200, 222), (232, 226, 210), (214, 222, 226), (228, 216, 190), (190, 212, 200), (232, 226, 214)]
TROUSER = [(40, 46, 62), (52, 52, 56), (70, 66, 58), (88, 82, 70), (36, 38, 42), (60, 70, 86)]
SKIN = [(74, 50, 38), (92, 62, 45), (62, 43, 34), (112, 77, 56), (84, 57, 42), (134, 97, 72)]
HAIR = [(26, 21, 20), (32, 26, 24), (22, 19, 19), (40, 32, 28)]


def turn(v, ang):
    c, s = math.cos(ang), math.sin(ang)
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def people(rng):
    """Where everyone sits and how: everyone but the one steering has turned to look back
    to the place, astern and to starboard, where the other boat was lost."""
    out = []
    rows = np.arange(-6.3, 6.85, 0.46)
    for i, a0 in enumerate(rows):
        room = float(half_beam(np.array(a0))) - 0.16
        n = int((2 * room) / 0.45)
        for j in range(n):
            b = (j - (n - 1) / 2) * min(0.52, 2 * room / max(n, 1)) + rng.normal(0, 0.035)
            a = a0 + rng.normal(0, 0.05) + (0.11 if (i + j) % 2 else -0.11)
            rail = j == n - 1 and n >= 3
            if rail:
                b = room - 0.20 + rng.normal(0, 0.04)
            out.append(dict(a=a, b=b, rail=rail, room=room))
    return out


def figure(p, rng, put, noise, target):
    """One person, built from limbs and cloth, handed to put() as height + colour layers."""
    a, b = p['a'], p['b']
    size = p.get('size', 1.0) * rng.uniform(0.95, 1.06)
    gaze = math.atan2(target[1] - b, target[0] - a) + rng.normal(0, 0.16)
    steer = p.get('steer', False)
    rail = p['rail']
    if steer:
        gaze = 0.0
    hips = gaze + (rng.normal(0, 0.35) if rail else rng.uniform(-1.5, 0.7))
    chest = gaze + (hips - gaze) * 0.35
    if steer:
        hips = chest = 0.12
    seat = FLOOR + (0.42 if rail else rng.uniform(0.10, 0.30))
    fh, ft, fg = (turn((1, 0), x) for x in (hips, chest, gaze))
    rh, rt = turn(fh, math.pi / 2), turn(ft, math.pi / 2)
    R = 1.0 * size
    lean = rng.uniform(0.05, 0.16)

    def at(o, f, x, r, y, z):
        return (o[0] + (f[0] * x + r[0] * y) * size, o[1] + (f[1] * x + r[1] * y) * size, z)
    A, B, slot = put.window(a, b, 1.05 * size)
    o = (a, b)
    c = at(o, ft, lean, rt, 0, 0)
    top = seat + 0.52 * size
    cloth = lin(CLOTH[rng.integers(len(CLOTH))]) * rng.uniform(0.85, 1.1)
    legs = lin(TROUSER[rng.integers(len(TROUSER))]) * rng.uniform(0.85, 1.15)
    skin = lin(SKIN[rng.integers(len(SKIN))])
    hair = lin(HAIR[rng.integers(len(HAIR))])
    if 'point' in p:
        cloth = lin(p['cloth'])
    robe = rng.random() < 0.16                      # a long loose garment covers the legs
    hug = rng.random() < 0.2

    # legs
    kz = seat + rng.uniform(0.12, 0.34)
    spread = rng.uniform(0.08, 0.15)
    L = None
    for s in (-1, 1):
        hip = at(o, fh, 0.0, rh, 0.09 * s, seat + 0.08)
        if rail:                                   # kneeling: shins folded behind
            knee = at(o, fh, 0.16, rh, 0.11 * s, FLOOR + 0.12)
            foot = at(o, fh, -0.30, rh, 0.12 * s, FLOOR + 0.07)
        else:
            knee = at(o, fh, 0.40, rh, spread * s, kz)
            foot = at(o, fh, 0.50 + rng.uniform(-0.08, 0.06), rh, 0.09 * s, FLOOR + 0.08)
        h = smax(limb(A, B, hip, knee, 0.112 * R, 0.085 * R), limb(A, B, knee, foot, 0.074 * R, 0.058 * R), 0.04)
        L = h if L is None else smax(L, h, 0.05 if not robe else 0.16)
    slot.add(L + noise.folds(A, B, hips, rng, 0.012), cloth * 0.95 if robe else legs)

    # torso, shoulders, sleeves
    T = limb(A, B, at(o, ft, -0.02, rt, 0, seat + 0.14), at(c, ft, -0.02, rt, 0, top - 0.10), 0.170 * R, 0.165 * R)
    T = smax(T, limb(A, B, at(c, ft, 0, rt, -0.145, top - 0.075), at(c, ft, 0, rt, 0.145, top - 0.075),
                     0.100 * R, 0.100 * R), 0.07)
    hands = []
    for s in (-1, 1):
        sh = at(c, ft, 0.0, rt, 0.165 * s, top - 0.085)
        if p.get('point') == s:
            way = math.atan2(target[1] - b, target[0] - a) + rng.normal(-0.10, 0.12)
            bend = rng.uniform(0.05, 0.22) * s
            reach = rng.uniform(0.34, 0.38) * size
            d, e = turn((1, 0), way + bend), turn((1, 0), way - bend)
            el = (sh[0] + d[0] * reach, sh[1] + d[1] * reach, top - 0.05)
            ha = (el[0] + e[0] * reach, el[1] + e[1] * reach, top + 0.02)
        elif p.get('grief'):
            el = at(c, ft, 0.07, rt, 0.33 * s, top + 0.06)
            ha = at(c, ft, 0.05, rt, 0.075 * s, top + 0.345)
        elif rail:
            el = at(c, ft, 0.20, rt, 0.23 * s, top - 0.22)
            ha = at(c, ft, 0.31, rt, rng.uniform(0.02, 0.16) * s, max(GUNWALE + 0.13, top - 0.24))
        elif steer and s == -1:
            el = at(c, ft, -0.12, rt, -0.24, top - 0.2)
            ha = at(c, ft, -0.44, rt, -0.10, top - 0.10)
        elif hug:
            el = at(c, ft, 0.17, rt, 0.21 * s, top - 0.24)
            ha = at(c, ft, 0.30, rt, -0.02 * s, top - 0.26)
        else:
            el = at(c, ft, 0.12, rt, 0.24 * s, top - 0.24)
            ha = at(c, ft, 0.32, rt, rng.uniform(0.05, 0.15) * s, kz + 0.10)
        T = smax(T, limb(A, B, sh, el, 0.080 * R, 0.066 * R), 0.05)
        bare = rng.random() < 0.35 and p.get('point') != s
        m = tuple(el[i] + (ha[i] - el[i]) * (0.12 if bare else 0.8) for i in range(3))
        T = smax(T, limb(A, B, el, m, 0.062 * R, 0.054 * R), 0.03)
        hands.append(smax(limb(A, B, m, ha, 0.044 * R, 0.038 * R),
                          egg(A, B, (ha[0], ha[1], ha[2]), ft, 0.052 * R, 0.042 * R, 0.03), 0.02))
    col = cloth
    if rng.random() < 0.18:                        # a striped or two-tone top
        w = (A - a) * rt[0] + (B - b) * rt[1] if rng.random() < 0.5 else (A - a) * ft[0] + (B - b) * ft[1]
        band = (0.5 + 0.5 * np.sin(w * 2 * np.pi / rng.uniform(0.07, 0.11)) > 0.62)[..., None]
        col = np.where(band, cloth * 0.45 + lin(CLOTH[rng.integers(len(CLOTH))]) * 0.4, cloth)
    slot.add(T + noise.folds(A, B, chest, rng, 0.013), col)
    if p.get('tube'):                              # a car inner tube worn as a float
        q = at(c, ft, 0.03, rt, 0, 0)
        d = np.hypot(A - q[0], B - q[1])
        rr = 0.095
        ring = top - 0.13 + rr * np.sqrt(np.maximum(1 - ((d - 0.30) / rr) ** 2, 0)) \
            - 16 * rr * np.maximum(((d - 0.30) / rr) ** 2 - 1, 0)
        slot.add(ring, lin((27, 28, 31)), gloss=0.3)
    for h in hands:
        slot.add(h, skin)

    # head
    hz = top + 0.215 * size
    hc = at(c, fg, 0.055, turn(fg, math.pi / 2), 0, hz)
    slot.add(limb(A, B, (c[0], c[1], top - 0.02), (hc[0], hc[1], hz - 0.05), 0.058 * R, 0.055 * R), skin)
    face = (hc[0] + fg[0] * 0.020 * R, hc[1] + fg[1] * 0.020 * R, hz - 0.012)
    slot.add(egg(A, B, face, fg, 0.098 * R, 0.076 * R, 0.10 * R), skin * 1.15)
    slot.add(egg(A, B, (hc[0] + fg[0] * 0.115 * R, hc[1] + fg[1] * 0.115 * R, hz - 0.01), fg, 0.022, 0.016, 0.03), skin * 1.3)
    crown = (hc[0] - fg[0] * 0.018 * R, hc[1] - fg[1] * 0.018 * R, hz + 0.012)
    kind = p.get('head') or rng.choice(['hair', 'hair', 'hair', 'hair', 'scarf', 'cap', 'beanie', 'hood'])
    if kind == 'hair':
        slot.add(egg(A, B, crown, fg, 0.093 * R, 0.083 * R, 0.108 * R) + noise.curl(A, B, 0.006), hair)
    elif kind == 'beanie':
        slot.add(egg(A, B, crown, fg, 0.096 * R, 0.088 * R, 0.112 * R) + noise.curl(A, B, 0.003),
                 lin(CLOTH[rng.integers(len(CLOTH))]) * 0.8)
    elif kind == 'cap':
        cc = lin(CLOTH[rng.integers(len(CLOTH))])
        slot.add(egg(A, B, (hc[0] + fg[0] * 0.085 * R, hc[1] + fg[1] * 0.085 * R, hz + 0.035), fg, 0.078 * R, 0.066 * R, 0.012), cc * 0.65)
        slot.add(egg(A, B, crown, fg, 0.096 * R, 0.087 * R, 0.112 * R), cc)
    else:
        cc = cloth if kind == 'hood' else lin(CLOTH[rng.integers(len(CLOTH))])
        back = (c[0] - ft[0] * 0.12, c[1] - ft[1] * 0.12, top - 0.02)
        S = smax(egg(A, B, crown, fg, 0.106 * R, 0.094 * R, 0.112 * R),
                 limb(A, B, (crown[0], crown[1], hz - 0.035), back, 0.092 * R, 0.120 * R), 0.09)
        slot.add(S + noise.folds(A, B, gaze, rng, 0.010), cc)
    slot.done()


class Noise:
    """Small periodic textures: long cloth folds, and fine curl for hair."""

    def __init__(self, rng):
        n = 256
        k = np.hypot(np.fft.fftfreq(n) * n, (np.fft.fftfreq(n) * n)[:, None])

        def field(c, w):
            z = np.fft.fft2(rng.standard_normal((n, n))) * np.exp(-0.5 * ((k - c) / w) ** 2)
            v = np.real(np.fft.ifft2(z))
            return (v / v.std()).astype(np.float32)
        self.n = n
        self.fold = field(8, 3.5)
        self.fine = field(40, 14)

    def look(self, tex, u, v):
        n = self.n
        u, v = u * n, v * n
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = (u - i).astype(np.float32), (v - j).astype(np.float32)
        i0, i1, j0, j1 = i % n, (i + 1) % n, j % n, (j + 1) % n
        return (tex[i0, j0] * (1 - fu) + tex[i1, j0] * fu) * (1 - fv) + (tex[i0, j1] * (1 - fu) + tex[i1, j1] * fu) * fv

    def folds(self, A, B, ang, rng, amp):
        c, s = math.cos(ang + rng.normal(0, 0.5)), math.sin(ang + rng.normal(0, 0.5))
        u, v = A * c + B * s, -A * s + B * c
        t = self.look(self.fold, u / 1.05 + rng.random(), v / 0.52 + rng.random())
        return amp * (1 - np.abs(t)) * 0.9

    def curl(self, A, B, amp):
        return amp * self.look(self.fine, A / 1.1, B / 1.1)


class Stage:
    """The z-buffer.  The grid lies square with the picture; A, B are boat metres there."""

    def __init__(self, scale, box):
        self.px = scale                             # samples per canvas unit
        self.box = box                              # x0, y0, x1, y1 in canvas units
        w, h = int(round((box[2] - box[0]) * scale)), int(round((box[3] - box[1]) * scale))
        x = (box[0] + (np.arange(w) + 0.5) / scale - HULL[0]) / UPM
        y = (box[1] + (np.arange(h) + 0.5) / scale - HULL[1]) / UPM
        self.A = (x[None, :] * HEAD[0] + y[:, None] * HEAD[1]).astype(np.float32)
        self.B = (x[None, :] * SIDE[0] + y[:, None] * SIDE[1]).astype(np.float32)
        self.Z = np.zeros((h, w), np.float32)
        self.N = np.zeros((h, w, 3), np.float32)
        self.N[..., 2] = 1
        self.C = np.zeros((h, w, 3), np.float32)
        self.G = np.zeros((h, w), np.float32)
        self.least = np.full((h, w), 0.021, np.float32)
        self.step = 1.0 / (scale * UPM)             # metres per sample

    def window(self, a, b, r):
        x = (HULL[0] + UPM * (a * HEAD[0] + b * SIDE[0]) - self.box[0]) * self.px
        y = (HULL[1] + UPM * (a * HEAD[1] + b * SIDE[1]) - self.box[1]) * self.px
        q = r * UPM * self.px
        h, w = self.Z.shape
        s = (slice(max(0, int(y - q)), min(h, int(y + q))), slice(max(0, int(x - q)), min(w, int(x + q))))
        return self.A[s], self.B[s], Slot(self, s)


class Slot:
    """One person (or the hull) being built up on a piece of the stage."""

    def __init__(self, stage, s):
        self.st, self.s = stage, s
        self.h = None

    def add(self, h, colour, tint=None, gloss=0.0):
        """Lay one part over what is already there, wherever it stands higher."""
        if self.h is None:
            self.h = np.full(h.shape, 0.02, np.float32)
            self.n = np.zeros(h.shape + (3,), np.float32)
            self.c = np.zeros(h.shape + (3,), np.float32)
            self.g = np.zeros(h.shape, np.float32)
        up = h > self.h
        rows, cols = np.flatnonzero(up.any(1)), np.flatnonzero(up.any(0))
        if not len(rows):
            return
        s = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        t = (slice(max(0, rows[0] - 1), rows[-1] + 2), slice(max(0, cols[0] - 1), cols[-1] + 2))
        gy, gx = np.gradient(h[t].astype(np.float32), self.st.step)
        o = (slice(s[0].start - t[0].start, s[0].start - t[0].start + rows[-1] + 1 - rows[0]),
             slice(s[1].start - t[1].start, s[1].start - t[1].start + cols[-1] + 1 - cols[0]))
        up = up[s]
        gx, gy = gx[o][up], gy[o][up]
        m = np.sqrt(gx * gx + gy * gy)
        f = np.minimum(1, 2.2 / np.maximum(m, 1e-6))
        z = 1 / np.sqrt(1 + (m * f) ** 2)
        self.h[s][up] = h[s][up]
        self.n[s][up] = np.stack([-gx * f * z, -gy * f * z, z], -1)
        c = np.asarray(colour, np.float32)
        c = np.broadcast_to(c, h.shape + (3,))[s][up] if tint is None else c * tint[s][up][:, None].astype(np.float32)
        self.c[s][up] = c
        self.g[s][up] = gloss

    def done(self):
        st, s = self.st, self.s
        up = self.h > np.maximum(st.Z[s], st.least[s])
        st.Z[s] = np.where(up, self.h, st.Z[s])
        st.N[s][up] = self.n[up]
        st.C[s][up] = self.c[up]
        st.G[s][up] = self.g[up]


def soft(img, r):
    """Cheap wide blur of a float image: shrink, then enlarge."""
    h, w = img.shape
    q = max(1, int(r))
    im = Image.fromarray(img.astype(np.float32)).resize((max(2, w // q), max(2, h // q)), Image.BOX)
    return np.asarray(im.resize((w, h), Image.BICUBIC))


def hull(st, rng, noise):
    A, B = st.A, st.B
    w = half_beam(A).astype(np.float32)
    slope = np.gradient(half_beam(np.linspace(-LONG / 2, LONG / 2, 2001)), LONG / 2000)
    sl = np.interp(A, np.linspace(-LONG / 2, LONG / 2, 2001), np.clip(slope, -2.5, 2.5)).astype(np.float32)
    d = (w - np.abs(B)) / np.sqrt(1 + sl * sl)          # distance inside the rim
    d = np.where(np.abs(A) > LONG / 2, -np.hypot(np.abs(A) - LONG / 2, B), d)
    sheer = GUNWALE + 0.30 * np.clip(np.abs(A) / (LONG / 2), 0, 1) ** 3     # ends rise
    wood = lin((158, 130, 96))
    # long planks: grain and dark seams that follow the hull
    across = B / np.maximum(w, 0.05)
    grain = noise.look(noise.fine, A / 9.0 + 0.3, B / 0.55) * 0.5 + noise.look(noise.fold, A / 7.0, B / 0.5) * 0.5
    plank = np.floor((across * 0.5 + 0.5) * 11)
    seam = np.abs((across * 0.5 + 0.5) * 11 % 1 - 0.5) > 0.46
    tone_ = 1 + 0.10 * grain + 0.10 * np.sin(plank * 12.9898)
    inside = d > 0
    side = np.clip(d / 0.34, 0, 1)
    z = np.where(inside, sheer - (sheer - FLOOR) * (1 - (1 - side) ** 2), 0)
    ribs = (np.abs((A / 0.62) % 1 - 0.5) < 0.055) & (d > 0.05)
    z = z + ribs * 0.05
    tone_ *= (1 - 0.65 * seam) * (1 - 0.2 * ribs)
    lay = Slot(st, (slice(None), slice(None)))
    lay.add(np.where(inside, z, -9), wood * 0.72, tone_)
    del z, ribs, seam, plank, across, tone_
    # thwarts
    for a in np.arange(-6.2, 6.5, 1.55):
        t = (np.abs(A - a) < 0.14) & (d > 0.02)
        lay.add(np.where(t, 0.30, -9),
                wood, 1 + 0.16 * noise.look(noise.fine, B / 5.0, A / 0.5 + a))
    # small decks at bow and stern, in the same red as the rim, worn where people step
    red = lin((198, 36, 20))
    tread = noise.look(noise.fine, A / 4.2 + 0.6, B / 4.2) + 0.8 * noise.look(noise.fold, A / 5.0, B / 5.0 + 0.7)
    for lo, hi in ((LONG / 2 - 1.75, 99), (-99, -LONG / 2 + 1.0)):
        t = (A > lo) & (A < hi) & (d > 0.02)
        s2 = np.abs((B / 0.17) % 1 - 0.5) > 0.44
        lay.add(np.where(t, sheer - 0.05, -9), red, (0.92 + 0.10 * grain) * np.where(s2, 0.4, 1))
        lay.add(np.where(t & (tread > 1.35), sheer - 0.046, -9), wood, (0.9 + 0.14 * grain) * np.where(s2, 0.4, 1))
    # what is carried: fuel cans aft, a coil of rope on the bow deck
    for a, b, c, t in ((-6.75, 0.22, (178, 172, 150), 0.3), (-6.62, -0.36, (64, 92, 122), 1.4), (-6.3, -0.62, (178, 172, 150), 1.2)):
        f = turn((1, 0), t)
        u, v = np.abs((A - a) * f[0] + (B - b) * f[1]), np.abs(-(A - a) * f[1] + (B - b) * f[0])
        h = 0.42 - 0.05 * np.clip(np.maximum(u / 0.18, v / 0.11), 0, 1) ** 8 - 9 * (np.maximum(u / 0.18, v / 0.11) > 1)
        lay.add(h, lin(c))
        lay.add(limb(A, B, (a - 0.09 * f[0], b - 0.09 * f[1], 0.43), (a + 0.07 * f[0], b + 0.07 * f[1], 0.43), 0.022, 0.022), lin(c) * 0.8)
    dd, an = np.hypot(A - 7.05, B), np.arctan2(B, A - 7.05)
    for q0 in (0.10, 0.155, 0.21):
        h = GUNWALE + 0.22 + np.sqrt(np.maximum(1 - ((dd - q0) / 0.030) ** 2, 0)) * 0.03 - 9 * (np.abs(dd - q0) > 0.03)
        lay.add(h, lin((176, 160, 122)), 0.8 + 0.3 * np.sin(an * 60 * q0 / 0.15 + dd * 90))
    # the painted rim, worn to the wood in places
    r = RIM / 2
    q = (d - r * 0.95) / r
    fade = noise.look(noise.fold, A / 6.0, B / 6.0 + 0.4)
    wear = noise.look(noise.fine, A / 5.2 + 0.17, B / 5.2) + 0.7 * fade + 0.9 * np.abs(q) ** 3
    scuff = noise.look(noise.fine, A / 7.0, B / 0.7 + 0.2)
    h = sheer + 0.02 + 0.05 * np.sqrt(np.maximum(1 - np.abs(q) ** 4, 0)) - 3.0 * np.maximum(q * q - 1, 0)
    lay.add(h - 0.002 * scuff, red, 1 + 0.16 * np.clip(fade, -1.6, 1.4) + 0.09 * np.clip(scuff, -2, 2), gloss=0.05)
    lay.add(np.where(wear > 1.75, h + 0.012, -9), wood * 0.8, 1 + 0.2 * scuff)
    # the outboard engine, hung on the stern
    e = -LONG / 2 - 0.02
    lay.add(egg(A, B, (e - 0.10, -0.02, GUNWALE + 0.34), (1, 0), 0.30, 0.17, 0.26), lin((52, 58, 66)), gloss=0.35)
    lay.add(egg(A, B, (e - 0.12, -0.02, GUNWALE + 0.42), (1, 0), 0.21, 0.10, 0.22), lin((150, 154, 156)), gloss=0.25)
    lay.add(limb(A, B, (e + 0.12, 0.0, GUNWALE + 0.46), (e + 0.96, 0.05, GUNWALE + 0.44), 0.028, 0.034), lin((30, 30, 32)))
    lay.done()
    # nobody's knees come through the side: what crosses the rim must pass over it
    st.least = np.where(d > RIM, 0, np.where(d > -0.02, st.Z + 0.035, GUNWALE - 0.02)).astype(np.float32)


def patch():
    """The part of the picture that the boat needs, in canvas units."""
    r = LONG / 2 * UPM + 14
    dx, dy = r * HEAD[0] + 6, r * abs(HEAD[1]) + 26
    return math.floor(HULL[0] - dx), math.floor(HULL[1] - dy), math.ceil(HULL[0] + dx), math.ceil(HULL[1] + dy)


def boat(scale, seed):
    """Colour, cover and light-on-the-water for the patch around the boat."""
    rng = np.random.default_rng(seed + 545)
    box = patch()
    st = Stage(scale, box)
    noise = Noise(rng)
    hull(st, rng, noise)
    target = (-SINCE / UPM + (BOAT[0] - HULL[0]) / UPM, APART / UPM)
    crowd = people(rng)
    rail = [i for i, p in enumerate(crowd) if p['rail'] and abs(p['a']) < 5.6]
    # seven reach out; some hold their heads; some wear an inner tube; a few are small
    for c, (j, one, along) in enumerate(((2, 1, 0), (5, -1, -0.24), (6, -1, 0.32), (11, 1, 0), (14, -1, 0), (18, -1, 0), (21, 1, 0))):
        i = rail[j]
        crowd[i]['a'] += along
        crowd[i]['point'] = one
        crowd[i]['cloth'] = PALE[c]
        crowd[i]['b'] += 0.17 if one < 0 else 0.21
        for near in (rail[j - 1], rail[j + 1]):    # those beside them give them room
            if 'point' not in crowd[near]:
                crowd[near]['b'] -= 0.10
    for i in rng.choice([i for i in range(len(crowd)) if 'point' not in crowd[i] and abs(crowd[i]['a']) < 6], 7, replace=False):
        crowd[i]['grief'] = True
    for i in rng.choice(len(crowd), 16, replace=False):
        if 'grief' not in crowd[i] and not crowd[i]['rail'] and abs(crowd[i]['b']) < crowd[i]['room'] - 0.25:
            crowd[i]['tube'] = True
    for i in rng.choice([i for i in range(len(crowd)) if not crowd[i]['rail'] and len(crowd[i]) == 4], 6, replace=False):
        crowd[i]['size'] = 0.66
    crowd.append(dict(a=-7.18, b=0.14, rail=False, room=1, steer=True, head='cap'))
    for p in crowd:
        figure(p, rng, st, noise, target)

    # light: the same sun as on the water, 20.4 degrees from overhead, ahead of the boat
    Z = st.Z
    tilt = math.tan(2 * math.atan(S0))
    lit = np.ones_like(Z)
    h, w = Z.shape
    reach = 1.5
    k = int(reach * tilt * UPM * scale)
    for i in range(1, k + 1, max(1, k // 26)):
        sx, sy = i * HEAD[0], i * HEAD[1]
        ix, iy = int(round(sx)), int(round(sy))
        up = np.zeros_like(Z)
        ys, xs = max(0, -iy), max(0, ix)
        up[ys:, :w - xs] = Z[:h - ys, xs:]
        over = up - Z - (i / (UPM * scale)) / tilt
        lit = np.minimum(lit, np.clip(1 - over / 0.035, 0, 1))
    ao = np.ones_like(Z)
    for rr, g in ((0.10, 1.3), (0.30, 1.1), (0.8, 0.5)):
        ao *= np.exp(-g * np.maximum(soft(Z, rr * UPM * scale) - Z, 0) / (rr + 0.12))
    nl = math.cos(math.atan(tilt))
    sun = (HEAD[0] * math.sin(math.atan(tilt)), HEAD[1] * math.sin(math.atan(tilt)), nl)
    N = st.N
    lam = np.clip(N[..., 0] * sun[0] + N[..., 1] * sun[1] + N[..., 2] * sun[2], 0, 1) ** 1.1 * lit
    sky = (0.55 + 0.45 * N[..., 2]) * ao
    warm, cool = np.array([1.62, 1.38, 1.05], np.float32), np.array([0.24, 0.32, 0.39], np.float32)
    rgb = st.C
    for i in range(3):
        rgb[..., i] *= lam * warm[i] + sky * cool[i]
    hx, hy = N[..., 0] - sun[0] / (1 + nl), N[..., 1] - sun[1] / (1 + nl)
    spec = np.exp(-(hx * hx + hy * hy) / (2 * 0.10 ** 2)) * st.G * lit
    cover = (Z > 0.03).astype(np.float32)
    for i, g in enumerate((0.9, 0.75, 0.5)):
        rgb[..., i] = (rgb[..., i] + g * spec) * cover
    # the hull keeps the sky off the water on the side away from the sun
    k = int(1.6 * scale)
    i, j = int(round(k * HEAD[0])), int(round(-k * HEAD[1]))
    away = np.zeros_like(cover)
    away[j:, :w - i] = cover[:h - j, i:]
    near_ = np.clip(soft(away, 1.3 * scale), 0, 1)
    return box, rgb, cover, lit, near_


RIPPLES = (          # shortest, longest wave (units), fall-off, heading, how directed (2), slope, stream
    (1.05, 20.0, -4.15, -TILT + 0.12, 0.80, 0.031, 3, 1),
    (16.0, 70.0, -4.0, 0.9, 0.6, 0.014, 2, 2))
SWELL = (430.0, 0.15, 0.021, 30.0)      # one long low swell: length, heading, slope, where it dips


def alongside(n, seed):
    """The water that the hull itself disturbs, within three or four metres of it: a small crest
    peeling off each side of the bow, chop along the waterline, a little foam.  Returns its slices of
    the picture, extra slopes, a gain for the ripples, foam, and the air under the foam."""
    k = n // 1024
    x0, y0, x1, y1 = patch()
    x1 = min(x1, 1024)
    x = ((np.arange(x0 * k, x1 * k) + 0.5) / k - HULL[0]) / UPM
    y = ((np.arange(y0 * k, y1 * k) + 0.5) / k - HULL[1]) / UPM
    A = (x[None, :] * HEAD[0] + y[:, None] * HEAD[1]).astype(np.float32)
    B = (x[None, :] * SIDE[0] + y[:, None] * SIDE[1]).astype(np.float32)
    noise = Noise(np.random.default_rng((seed, 7)))
    side = np.where(B < 0, -1, 1).astype(np.float32)
    P = LONG / 2 * np.sin(np.linspace(-np.pi / 2, np.pi / 2, 61))      # the true distance to the hull
    Q, C = half_beam(P), np.abs(B)
    off = np.full(A.shape, 1e9, np.float32)
    for p, q, dp, dq in zip(P[:-1].tolist(), Q[:-1].tolist(), np.diff(P).tolist(), np.diff(Q).tolist()):
        f = np.clip(((A - p) * dp + (C - q) * dq) / (dp * dp + dq * dq), 0, 1)
        off = np.minimum(off, (A - p - f * dp) ** 2 + (C - q - f * dq) ** 2)
    off = np.sqrt(off) * np.where(C < half_beam(A), -1, 1)
    out = np.maximum(off, 0)

    # the bow crests: a ridge leaving the stem on each side, and two weaker ones inside it
    back = LONG / 2 + 0.05 - A
    wander = noise.look(noise.fold, A / 9.0 + 0.3 * side, B / 9.0)
    ridge = 0.10 + 0.62 * np.maximum(back, 0) ** 0.92 + 0.05 * wander
    ph = (np.abs(B) - ridge) * 0.84
    env = np.clip(back / 0.5, 0, 1) * np.exp(-np.maximum(back, 0) / 2.6) * (1 + 0.25 * wander)
    h = 0.075 * env * np.cos(2 * np.pi * ph / 0.92) * np.exp(-np.where(ph > 0, (ph / 0.30) ** 2, (ph / 1.25) ** 2))
    # the side of the hull sends small waves out as it rocks
    lap = noise.look(noise.fold, A / 6.0, 0.37 * side)
    h += 0.012 * np.cos(2 * np.pi * (out / 0.42 + 0.35 * lap)) * np.exp(-out / 0.5) * (0.7 + 0.3 * lap)
    gy, gx = np.gradient(h, 1 / (k * UPM))
    t = -(gx * HEAD[0] + gy * HEAD[1])
    u = -(gx * SIDE[0] + gy * SIDE[1])
    fore = np.clip(0.55 + A / LONG, 0, 1)
    chop = 1.5 * np.exp(-out / 0.35) * (0.5 + 0.5 * fore) + 1.7 * env * np.exp(-(ph / 0.42) ** 2)

    # foam: torn, thickest where the bow crest breaks, and in a thin line where water meets wood
    lace = np.abs(noise.look(noise.fold, A / 2.2 + 0.05 * wander, B / 1.5)) + 0.8 * np.abs(noise.look(noise.fine, A / 7.0, B / 5.0))
    much = 1.25 * env ** 1.3 * np.exp(-((ph + 0.06) / np.where(ph > -0.06, 0.09, 0.26)) ** 2) \
        + (0.06 + 0.66 * fore) * np.exp(-(out / 0.12) ** 2) * np.clip(0.7 + 0.5 * lap, 0, 1.3)
    thick = np.clip((1.9 * much - 0.62 * lace) / 1.25, 0, 1)
    grain = noise.look(noise.fine, A / 4.0, B / 4.0) + 0.6 * noise.look(noise.fine, A / 2.3 + 0.5, B / 2.3)
    foam = np.clip(thick ** 0.9 * (0.80 + 0.22 * grain) + 0.16 * np.clip(much, 0, 1) ** 1.5 * (1 + 0.4 * grain), 0, 0.92)
    # the air beaten into the water below it shows as a paler green
    air = 0.55 * env ** 1.1 * np.exp(-((ph + 0.22) / np.where(ph > -0.22, 0.20, 0.50)) ** 2) * (0.8 + 0.2 * wander)
    dry = off > -0.1
    foam, air = foam * dry, np.clip(air, 0, 1) * dry
    s = (slice(y0 * k, y1 * k), slice(x0 * k, x1 * k))
    return s, t.astype(np.float32), u.astype(np.float32), chop, foam.astype(np.float32), air.astype(np.float32)


def smooth_crests(t, rx, ry, k):
    """The steep crests close behind the boat are drawn out: their shortest ripples fade
    along the crest but not across it, so that the sunlight lies on them in longer, wetter streaks."""
    x0, x1, y0, y1 = 440, 704, 170, 330
    s = (slice(y0 * k, y1 * k), slice(x0 * k, x1 * k))
    x = ((np.arange(x0 * k, x1 * k) + 0.5) / k - BOAT[0])[None, :]
    y = ((np.arange(y0 * k, y1 * k) + 0.5) / k - BOAT[1])[:, None]
    behind, aside = -(x * HEAD[0] + y * HEAD[1]), np.abs(x * SIDE[0] + y * SIDE[1])

    def ease(v, a, b):
        v = np.clip((v - a) / (b - a), 0, 1)
        return v * v * (3 - 2 * v)
    much = 0.72 * ease(t[s], 0.05, 0.12) * ease(behind, 106, 122) * ease(-behind, -330, -200) * ease(-aside, -56, -40)
    w, h, lie = (x1 - x0) * k, (y1 - y0) * k, 0.23             # the crests lie this far from upright
    for r in (rx, ry):
        v = Image.fromarray(np.ascontiguousarray(r[s])).transform((w, h), Image.AFFINE, (1, lie, -lie * h / 2, 0, 1, 0), Image.BICUBIC)
        v = v.resize((w, 92), Image.LANCZOS).resize((w, h), Image.BICUBIC)
        v = np.asarray(v.transform((w, h), Image.AFFINE, (1, -lie, lie * h / 2, 0, 1, 0), Image.BICUBIC))
        r[s] += (v * 1.15 - r[s]) * much


def paint(n, seed, window=None):
    """The picture on an n x n grid, in linear light (or a window x0, y0, x1, y1 of it)."""
    ss = 2 if n >= 4096 else 1
    wx, wy = wakes(n)
    m = np.hypot(wx, wy)
    f = 0.22 * np.tanh(m / 0.22) / np.maximum(m, 1e-9)
    t, u = -wx * f, wy * f
    del wx, wy, m, f
    # calm: the ripples are livelier in some places than in others, and the deep a little uneven
    calm, depth = random_sea(n, np.random.default_rng((seed, 4)), 160.0, 600.0, -3.0, 0.3, 0.6, 1.0)
    calm, depth = np.tanh(calm), np.tanh(depth)
    by, dt, du, chop, foam, air = alongside(n, seed)
    for lo, hi, power, wind, spread, rms, order, own in RIPPLES:
        rx, ry = random_sea(n, np.random.default_rng((seed, own)), lo, hi, power, wind, spread, rms, order)
        if lo < 2:
            rx *= 1 + 0.18 * calm
            ry *= 1 + 0.18 * calm
            smooth_crests(t, rx, ry, n // 1024)
            rx[by] *= 1 + chop
            ry[by] *= 1 + chop
        t += rx * HEAD[0] + ry * HEAD[1]
        u += rx * SIDE[0] + ry * SIDE[1]
        del rx, ry
    # an old swell passes under everything; it is placed so that the water ahead of the round front
    # lies calm and dark
    length, way, steep, dip = SWELL
    c, s = math.cos(way), math.sin(way)
    at = (np.arange(n, dtype=np.float32) + 0.5) * 1024 / n
    roll = -steep * (1 + 0.3 * calm) * np.cos((at[None, :] * c + at[:, None] * s - dip) * (2 * np.pi / length) + 0.7 * depth)
    t += roll * (c * HEAD[0] + s * HEAD[1])
    u += roll * (c * SIDE[0] + s * SIDE[1])
    depth = 1 + 0.25 * depth
    t[by] += dt
    u[by] += du
    del roll, calm, dt, du, chop
    glow = bloom(t, u)

    x0, y0, x1, y1 = window or (0, 0, n, n)
    out = np.empty((y1 - y0, x1 - x0, 3), np.float32)
    step, pad = 256, 8
    for r0 in range(y0, y1, step):
        r1 = min(y1, r0 + step)
        if ss == 1:
            out[r0 - y0:r1 - y0] = shade(t[r0:r1, x0:x1], u[r0:r1, x0:x1], depth[r0:r1, x0:x1])
            continue
        a, b = max(0, r0 - pad), min(n, r1 + pad)
        big = [np.asarray(Image.fromarray(np.ascontiguousarray(v[a:b])).resize((n * ss, (b - a) * ss), Image.BICUBIC))
               [(r0 - a) * ss:(r1 - a) * ss, x0 * ss:x1 * ss] for v in (t, u)]
        out[r0 - y0:r1 - y0] = shade(*big, np.repeat(np.repeat(depth[r0:r1, x0:x1], ss, 0), ss, 1)).reshape(r1 - r0, ss, x1 - x0, ss, 3).mean((1, 3))
    for i in range(3):
        g = Image.fromarray(glow[..., i])
        for r0 in range(y0, y1, step):
            r1, q = min(y1, r0 + step), 256 / n
            out[r0 - y0:r1 - y0, :, i] += np.asarray(g.resize((x1 - x0, r1 - r0), Image.BICUBIC,
                                                              box=(x0 * q, r0 * q, x1 * q, r1 * q)))
    del t, u, depth
    # foam on the water beside the hull
    gy, gx = by[0].start - y0, by[1].start - x0
    ay, ax = max(0, gy), max(0, gx)
    zy, zx = min(y1 - y0, by[0].stop - y0), min(x1 - x0, by[1].stop - x0)
    if zy > ay and zx > ax:
        s = (slice(ay - gy, zy - gy), slice(ax - gx, zx - gx))
        here = out[ay:zy, ax:zx]
        here += AIR * air[s][..., None]
        here += (FOAM - here) * foam[s][..., None]
    lay_boat(out, n, x0, y0, seed)
    return out


def bloom(t, u):
    """The veil of light that strong glitter throws over its surroundings, on a coarse grid."""
    q = len(t) // 1024
    c = shade(t[::q, ::q], u[::q, ::q]) - DEEP
    c = np.minimum(c, 2.0).reshape(256, 4, 256, 4, 3).mean((1, 3))
    f = np.hypot(np.fft.fftfreq(320)[:, None], np.fft.rfftfreq(320)[None, :])
    c = np.pad(c, ((32, 32), (32, 32), (0, 0)), mode='edge')
    out = np.zeros((256, 256, 3), np.float32)
    for w, g in ((1.6, 0.11), (7.0, 0.05)):
        k = np.exp(-2 * (np.pi * f * w) ** 2)[..., None]
        out += g * np.fft.irfft2(np.fft.rfft2(c, axes=(0, 1)) * k, (320, 320), axes=(0, 1))[32:-32, 32:-32]
    return np.maximum(out, 0) * np.array([1.0, 0.80, 0.55], np.float32)


def lay_boat(out, n, x0, y0, seed):
    """Reduce the boat patch to the picture's pixels and set it on the water."""
    k = n // 1024
    ss = 4 if k >= 4 else 8 // k
    box, (H, W) = patch(), out.shape[:2]
    if min(W, box[2] * k - x0) <= max(0, box[0] * k - x0) or min(H, box[3] * k - y0) <= max(0, box[1] * k - y0):
        return
    box, rgb, cover, lit, near = boat(k * ss, seed)
    h, w = cover.shape

    def down(v):
        return v.reshape((h // ss, ss, w // ss, ss) + v.shape[2:]).mean((1, 3))
    rgb, cover, lit, near = down(rgb), down(cover), down(lit), down(near)
    bx, by = box[0] * k - x0, box[1] * k - y0
    h, w = cover.shape
    ax, ay, zx, zy = max(0, bx), max(0, by), min(W, bx + w), min(H, by + h)
    s = (slice(ay - by, zy - by), slice(ax - bx, zx - bx))
    water = out[ay:zy, ax:zx] * ((0.30 + 0.70 * lit[s]) * (1 - 0.75 * near[s]))[..., None]
    out[ay:zy, ax:zx] = water * (1 - cover[s])[..., None] + rgb[s]


def develop(out):
    for r in range(0, len(out), 256):
        out[r:r + 256] = encode(tone(out[r:r + 256]))
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))


def render(width, height, seed):
    n = 2048 if width <= 2048 else 4096 * math.ceil(width / 4096)
    image = develop(paint(n, seed))
    return image if n == width else image.resize((width, height), Image.BOX)
