"""The Same Tremor.

Two coupled ensembles of the dimensionless Stommel two-box model,
dS = (F(t) - |1-S| S) dt + sigma dW, share one noise stream. World B (bottom)
keeps pushing past the fold F = 1/4; world A (top) eases at F = 0.24. Colour is
the measured lag autocorrelation of the not-yet-tipped futures, ink density is
time spent, and hairlines are drawn only inside each path's true transit window.
"""
import math

import numpy as np
from PIL import Image, ImageFilter

N_STEPS = 6000
T_END = 400.0
N_PATHS = 4000
SIGMA = 0.04
LAG = 15
BUF = 2048
X0, X1 = 160.0, 1888.0        # 80 px margins left/right at 1024
K = 700.0                     # buffer rows per unit S (reviewer's margin fix)
S_REF = (1 - math.sqrt(0.8)) / 2   # start state sits on the mirror axis
STRIDE = 3                    # time ink: one point every STRIDE steps
DEBUG = False
ARC_W = 0.6
GRAIN = 0.75
ARC_K = 5.0
ARC_P = 0.8
SLATE = np.array([0x2f, 0x4b, 0x66], np.float64) / 255.0
PAPER = np.array([0xec, 0xe6, 0xd9], np.float64) / 255.0
STOPS_R = np.array([0.45, 0.62, 0.75, 0.85, 0.93])
STOPS_C = np.array([[0x17, 0x16, 0x1b], [0x3a, 0x1a, 0x17], [0x8e, 0x2a, 0x1a],
                    [0xc9, 0x39, 0x1b], [0xe8, 0x58, 0x2c]], np.float64) / 255.0


def palette(r):
    r = np.asarray(r, np.float64)
    return np.stack([np.interp(r, STOPS_R, STOPS_C[:, c]) for c in range(3)], -1)


def smoothstep(a, b, x):
    u = np.clip((x - a) / (b - a), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def forcing(t):
    ts = (0.24 - 0.05) / (0.22 / 280.0)
    rise = 0.05 + (0.22 / 280.0) * t
    fb = np.where(t <= 280.0, rise, 0.27 - 0.15 * (t - 280.0) / 120.0)
    fa = np.where(t <= ts, rise, 0.24 - 0.12 * (t - ts) / (T_END - ts))
    return fa, fb, ts


def simulate(rng, fa, fb, dt):
    eps0 = math.sqrt(1 - 4 * 0.05)
    s0 = (1 - eps0) / 2 + rng.normal(0.0, SIGMA / math.sqrt(2 * eps0), N_PATHS)
    SA = np.empty((N_STEPS + 1, N_PATHS), np.float32)
    SB = np.empty((N_STEPS + 1, N_PATHS), np.float32)
    a = s0.copy()
    b = s0.copy()
    SA[0] = a
    SB[0] = b
    sq = SIGMA * math.sqrt(dt)
    for k in range(N_STEPS):
        dw = sq * rng.standard_normal(N_PATHS)
        a = a + (fa[k] - np.abs(1 - a) * a) * dt + dw
        b = b + (fb[k] - np.abs(1 - b) * b) * dt + dw
        SA[k + 1] = a
        SB[k + 1] = b
    return SA, SB


def crossing(S):
    hit = S > 0.8
    any_ = hit.any(0)
    tc = np.where(any_, hit.argmax(0), N_STEPS + 1).astype(np.int64)
    return tc


def measure_rho(S, tc):
    n_t = N_STEPS + 1
    raw = np.zeros(n_t)
    cnt = np.zeros(n_t, np.int64)
    steps = np.arange(n_t)
    for k0 in range(LAG, n_t, 500):
        k1 = min(n_t, k0 + 500)
        st = S[k0:k1].astype(np.float64)
        sl = S[k0 - LAG:k1 - LAG].astype(np.float64)
        q = (steps[k0:k1, None] < tc[None, :]).astype(np.float64)
        n = q.sum(1)
        nn = np.maximum(n, 1)
        ma = (st * q).sum(1) / nn
        mb = (sl * q).sum(1) / nn
        a = (st - ma[:, None]) * q
        b = (sl - mb[:, None]) * q
        num = (a * b).sum(1)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        raw[k0:k1] = num / np.maximum(den, 1e-30)
        cnt[k0:k1] = n.astype(np.int64)
    raw[:LAG] = raw[LAG]
    cnt[:LAG] = cnt[LAG]
    held = raw.copy()
    for k in range(1, n_t):
        if cnt[k] < 200:
            held[k] = held[k - 1]
    pad = np.concatenate([np.full(15, held[0]), held, np.full(15, held[-1])])
    c = np.cumsum(np.concatenate([[0.0], pad]))
    sm = (c[31:] - c[:-31]) / 31.0
    return sm, cnt


def windows(S, tc, F):
    s3 = (1 + np.sqrt(1 + 4 * F)) / 2 - 0.01
    tstart = np.full(N_PATHS, -1, np.int64)
    tend = np.full(N_PATHS, N_STEPS, np.int64)
    steps = np.arange(N_STEPS + 1)[:, None]
    for p0 in range(0, N_PATHS, 500):
        p1 = p0 + 500
        s = S[:, p0:p1]
        c = tc[None, p0:p1]
        m1 = (s < 0.55) & (steps < c)
        tstart[p0:p1] = np.where(m1, steps, -1).max(0)
        m2 = (s > s3[:, None]) & (steps > c)
        tend[p0:p1] = np.where(m2, steps, N_STEPS).min(0)
    tipped = tc <= N_STEPS
    tstart = np.where(tipped, np.maximum(tstart, 0), -10)
    tend = np.where(tipped, tend, -10)
    return tstart, tend, tipped


def rows_of(S, top):
    r = np.floor(1024.0 + K * (S.astype(np.float64) - S_REF)).astype(np.int64)
    r = np.clip(r, 0, BUF - 1)
    return (BUF - 1 - r) if top else r


def render(width, height, seed):
    report = []

    def log(msg):
        report.append(msg)
        print(msg)

    rng = np.random.default_rng(seed)
    dt = T_END / N_STEPS
    t = np.arange(N_STEPS + 1) * dt
    fa, fb, ts = forcing(t)
    split = int(math.ceil(ts / dt))
    SA, SB = simulate(rng, fa, fb, dt)

    tcA, tcB = crossing(SA), crossing(SB)
    rhoA, cntA = measure_rho(SA, tcA)
    rhoB, cntB = measure_rho(SB, tcB)
    wA = windows(SA, tcA, fa)
    wB = windows(SB, tcB, fb)
    # the shared past may not know the future: a fall that is only completed in
    # one world is drawn as a hairline only from the split onwards
    diverge = tcA != tcB
    for w in (wA, wB):
        w[0][:] = np.where(diverge & w[2], np.maximum(w[0], split), w[0])

    # ---- self-tests -------------------------------------------------------
    same = np.array_equal(SA[:split], SB[:split])
    back = 0
    for S, tc in ((SA, tcA), (SB, tcB)):
        steps = np.arange(N_STEPS + 1)[:, None]
        for p0 in range(0, N_PATHS, 1000):
            s = S[:, p0:p0 + 1000]
            back += int(((s < 0.6) & (steps > tc[None, p0:p0 + 1000])).any(0).sum())
    log(f"[test] A==B before split step {split}: {same}; tipped paths returning below 0.6: {back}")

    def at(rho, tt):
        return rho[int(round(tt / dt))]
    log(f"[test] rho(t=50)={at(rhoB, 50):.3f} vs e^-0.8={math.exp(-0.8):.3f}")
    for tt in (230, 245, 255):
        eps = math.sqrt(max(0.0, 1 - 4 * fb[int(round(tt / dt))]))
        log(f"[test] rho_B(t={tt})={at(rhoB, tt):.3f} (e^-eps={math.exp(-eps):.3f}, untipped {cntB[int(round(tt / dt))]})")
    for tt in (245, 300):
        log(f"[test] rho_A(t={tt})={at(rhoA, tt):.3f}")
    pre = (tcB < split).mean()
    log(f"[test] tipped before split: {pre:.3%}; A total {np.mean(tcA <= N_STEPS):.3%}; B total {np.mean(tcB <= N_STEPS):.3%}")

    # ---- accumulation ---------------------------------------------------
    xk = X0 + np.arange(N_STEPS + 1) * (X1 - X0) / N_STEPS
    xf = np.floor(xk).astype(np.int64)
    xr = xk - xf
    # gentle entry/exit of the brush at the two ends of time
    env = smoothstep(0, 220, np.arange(N_STEPS + 1)) * smoothstep(N_STEPS, N_STEPS - 160, np.arange(N_STEPS + 1))

    npx = BUF * BUF
    Wt = np.zeros(npx)
    Wm = np.zeros(npx)          # weight times slate fraction
    Wr = np.zeros(npx)          # weight times palette, per channel
    Wg = np.zeros(npx)
    Wb = np.zeros(npx)
    Wa = np.zeros(npx)
    Ar = np.zeros(npx)
    Ag = np.zeros(npx)
    Ab = np.zeros(npx)
    steps = np.arange(N_STEPS + 1)

    sel = np.arange(0, N_STEPS + 1, STRIDE)
    for S, rho, (tstart, tend, tipped), top, Fw in ((SA, rhoA, wA, True, fa), (SB, rhoB, wB, False, fb)):
        pal = palette(rho)[sel]                             # per sampled step
        xs, xsr, ws = xf[sel], xr[sel], (0.05 * STRIDE) * env[sel]
        s3w = (1 + np.sqrt(1 + 4 * Fw)) / 2
        for p0 in range(0, N_PATHS, 500):
            s = S[sel, p0:p0 + 500]
            r = rows_of(s, top)
            m = smoothstep(0.45, 0.85, s.astype(np.float64))
            base = r * BUF
            for xx, ww in ((xs, 1.0 - xsr), (xs + 1, xsr)):
                idx = (base + xx[:, None]).ravel()
                wv = np.broadcast_to((ws * ww)[:, None], s.shape)
                Wt += np.bincount(idx, wv.ravel(), npx)
                Wm += np.bincount(idx, (wv * m).ravel(), npx)
                wp = wv * (1 - m)
                for buf, ch in ((Wr, 0), (Wg, 1), (Wb, 2)):
                    buf += np.bincount(idx, (wp * pal[:, ch][:, None]).ravel(), npx)
            del r, m, base

        # arc ink inside transit windows
        ids = np.nonzero(tipped)[0]
        for c0 in range(0, len(ids), 100):
            pid = ids[c0:c0 + 100]
            segk, segp = [], []
            for p in pid:
                k = np.arange(max(tstart[p], 0), min(tend[p], N_STEPS))
                segk.append(k)
                segp.append(np.full(len(k), p))
            if not segk:
                continue
            k = np.concatenate(segk)
            p = np.concatenate(segp)
            y0 = 1024.0 + K * (S[k, p].astype(np.float64) - S_REF)
            y1 = 1024.0 + K * (S[k + 1, p].astype(np.float64) - S_REF)
            xa, xb = xk[k], xk[k + 1]
            n = np.clip(np.ceil(np.maximum(np.abs(xb - xa), np.abs(y1 - y0))), 1, 32).astype(np.int64)
            fk = np.clip((k - tstart[p]) / 5.0, 0, 1) * np.clip((tend[p] - k) / 15.0, 0, 1)
            rep = np.repeat(np.arange(len(k)), n)
            off = np.arange(len(rep)) - np.repeat(np.cumsum(n) - n, n)
            u = off / n[rep]
            yy = y0[rep] + (y1[rep] - y0[rep]) * u
            xx = xa[rep] + (xb[rep] - xa[rep]) * u
            sv = (S[k, p].astype(np.float64)[rep] * (1 - u) + S[k + 1, p].astype(np.float64)[rep] * u)
            row = np.clip(np.floor(yy).astype(np.int64), 0, BUF - 1)
            if top:
                row = BUF - 1 - row
            m = smoothstep(0.65, 1.1, sv)
            col = palette(rho[k][rep]) * (1 - m)[:, None] + SLATE[None, :] * m[:, None]
            g = smoothstep(0.5, 0.95, sv) ** 2
            wgt = ARC_W * g * fk[rep] * env[k][rep]
            x0i = np.floor(xx).astype(np.int64)
            fr = xx - x0i
            for xi, ww in ((x0i, 1 - fr), (x0i + 1, fr)):
                idx = row * BUF + xi
                wv = wgt * ww
                Wa += np.bincount(idx, wv, npx)
                Ar += np.bincount(idx, wv * col[:, 0], npx)
                Ag += np.bincount(idx, wv * col[:, 1], npx)
                Ab += np.bincount(idx, wv * col[:, 2], npx)
    del SA, SB

    # ---- tone -----------------------------------------------------------
    Wt = Wt.reshape(BUF, BUF)
    Wa = Wa.reshape(BUF, BUF)
    It = 1.0 - np.exp(-(Wt / 4.0) ** 1.3)
    # granulation: thin pigment settles into the paper's tooth, so the edges of
    # each wash break into a fine stipple while the cores stay smooth
    grng = np.random.default_rng(seed + 11)
    raw = grng.normal(128, 45, (BUF, BUF))   # paper grain: the one thing not mirrored
    gimg = Image.fromarray(np.clip(raw, 0, 255).astype(np.uint8), "L")
    gn = np.asarray(gimg.filter(ImageFilter.GaussianBlur(1.1)), np.float64) - 128.0
    gn /= gn.std() + 1e-9
    It = np.clip(It * (1.0 + GRAIN * (1.0 - It) * gn), 0.0, 1.0)
    nz = Wa[Wa > 0]
    q995 = np.quantile(nz, 0.995) if nz.size else 1.0
    Ia = 0.93 * (1.0 - np.exp(-(Wa / (q995 / ARC_K)) ** ARC_P))
    safe_t = np.maximum(Wt, 1e-12)
    Wm = Wm.reshape(BUF, BUF)
    ct = np.stack([(w.reshape(BUF, BUF) + Wm * SLATE[c]) / safe_t
                   for c, w in enumerate((Wr, Wg, Wb))], -1)
    safe_a = np.maximum(Wa, 1e-12)
    ca = np.stack([Ar.reshape(BUF, BUF) / safe_a, Ag.reshape(BUF, BUF) / safe_a,
                   Ab.reshape(BUF, BUF) / safe_a], -1)
    del Wr, Wg, Wb, Wm, Ar, Ag, Ab
    I = 1.0 - (1.0 - It) * (1.0 - Ia)
    den = np.maximum(It + Ia, 1e-12)[..., None]
    colour = (It[..., None] * ct + Ia[..., None] * ca) / den

    # mirror self-test on the pre-paper render (x < 60 % of the time axis)
    xcut = int(X0 + 0.6 * (X1 - X0))
    flip_diff = np.abs(I[:, :xcut] - I[::-1, :xcut]).max()
    log(f"[test] mirror max |dI| for x<60%: {flip_diff:.2e}")
    # anti-scribble: arc ink inside the lips at 53-57 %
    c0, c1 = int(X0 + 0.53 * (X1 - X0)), int(X0 + 0.57 * (X1 - X0))
    band = It[:, c0:c1] > 0.2
    frac = (Wa[:, c0:c1][band] > 0).mean()
    log(f"[test] arc-ink fraction inside lips at 53-57%: {frac:.2%}")
    log(f"[test] top band peak I_t: {It[:BUF // 2 - 300, int(X0 + 0.8 * (X1 - X0)):].max():.3f}; "
          f"bottom bar peak I_t: {It[BUF // 2 + 500:, int(X0 + 0.9 * (X1 - X0))].max():.3f}; "
          f"curtain I_a p95: {np.quantile(Ia[Ia > 0], 0.95):.3f}; q995={q995:.2f}")

    # ---- paper ----------------------------------------------------------
    nrng = np.random.default_rng(seed + 7)
    noise = nrng.normal(0, 1, (BUF, BUF)).astype(np.float32)
    nimg = Image.fromarray(np.clip(noise * 40 + 128, 0, 255).astype(np.uint8), "L")
    nimg = nimg.filter(ImageFilter.GaussianBlur(1.5))
    tooth = np.asarray(nimg, np.float64) - 128.0
    tooth = tooth / (np.abs(tooth).max() + 1e-9) * 0.025 * 2.2
    tooth = np.clip(tooth, -0.025, 0.025)
    gate = 1.0 - smoothstep(0.3, 0.5, I)
    paper = PAPER[None, None, :] * (1.0 + (tooth * gate)[..., None])
    out = paper * (1.0 - I[..., None]) + colour * I[..., None]
    out = np.clip(out, 0, 1)

    chans = []
    for c in range(3):
        im = Image.fromarray(out[..., c].astype(np.float32), "F")
        chans.append(np.asarray(im.resize((width, height), Image.LANCZOS)))
    img = np.clip(np.stack(chans, -1), 0, 1)
    if DEBUG:
        raise RuntimeError("\n".join(report))
    return (img * 255.0 + 0.5).astype(np.uint8)
