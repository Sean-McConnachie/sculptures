# Golden-spiral unraveling — the mathematics

Everything needed to reproduce the `golden_spiral` curves. All lengths are in the
spiral's own units (`r0 = a = 1`); real millimetres are applied later, at the
sculpture stage. Implemented in [`spiral.py`](spiral.py).

## 1. The golden (logarithmic) spiral

A golden spiral multiplies its radius by the golden ratio `φ` every quarter turn:

$$\varphi = \frac{1+\sqrt5}{2}, \qquad r(\theta) = a\,e^{k\theta}, \qquad k = \frac{\ln\varphi}{\pi/2} = \frac{2\ln\varphi}{\pi}$$

In Cartesian coordinates, over two full turns `θ ∈ [0, 4π]`:

$$S(\theta) = a\,e^{k\theta}\,(\cos\theta,\ \sin\theta)$$

Numeric constants (used throughout):

| symbol | meaning | value |
|---|---|---|
| `k` | growth rate | `0.30634896…` |
| `c = √(1+k²)` | speed / length factor | `1.04587572…` |
| `e^{4πk} = φ⁸` | radius growth over `[0,4π]` | `46.97871…` |

## 2. Arc length, and the constant `P`

Because `r' = k r`, the speed is `|S'(θ)| = a\,c\,e^{kθ}`, giving a closed-form
arc length from `0` to `θ`:

$$L(\theta) = a\,c\,\frac{e^{k\theta}-1}{k}, \qquad \theta(s) = \frac1k\ln\!\Big(1 + \frac{k\,s}{a\,c}\Big)$$

The total length over the two turns is the invariant everything is built around:

$$\boxed{\,P = L(4\pi) = a\,c\,\frac{e^{4\pi k}-1}{k} \approx 156.971\,a\,}$$

## 3. Curvature — the intrinsic form

The curvature of the logarithmic spiral is (from `κ = |r²+2r'²−r r''| / (r²+r'²)^{3/2}` with `r'=kr`, `r''=k²r`):

$$\kappa(\theta) = \frac{1}{c\,a\,e^{k\theta}}, \qquad\text{and in arc length}\qquad \boxed{\,\kappa_0(s) = \frac{1}{c\,a + k\,s}\,}$$

a strikingly simple reciprocal-linear function. It runs from `κ₀(0) = 1/(ca) ≈ 0.9561`
at the inner tip down to `κ₀(P) = 1/(c\,a\,e^{4πk}) ≈ 0.02035` at the outer end.
Its integral is the total turning, exactly the angle swept:

$$\int_0^P \kappa_0(s)\,ds = \frac1k\ln\frac{c a + kP}{c a} = 4\pi$$

## 4. Reconstructing a curve from its curvature (Whewell / Cesàro)

A planar curve of length `P` is fixed, up to a rigid placement, by its curvature
as a function of arc length. Reconstruct by integrating twice:

$$\varphi(s) = \varphi_0 + \int_0^s \kappa(\sigma)\,d\sigma \quad\text{(tangent angle)}, \qquad \big(x(s), y(s)\big) = \big(x_0,y_0\big) + \int_0^s \big(\cos\varphi,\ \sin\varphi\big)\,d\sigma$$

The key property: we integrate a **unit-speed** tangent over the fixed domain
`[0, P]`, so the arc length is exactly `P` **for any curvature function**. Length
conservation is therefore automatic — we morph the shape by morphing `κ`.

## 5. The unravel homotopy

Let `u = s/P ∈ [0,1]` (0 = inner tip, 1 = outer/anchor end). Scale the spiral's
curvature by a position-dependent **retention factor**:

$$\boxed{\,\kappa_p(s) = \kappa_0(s)\cdot R(u,p), \qquad R(u,p) = (1-p)^{\,1+\beta(1-u)}\,}$$

with a single shape knob `β` (**default `β = 1.5`**). Properties:

- `R(u,0) = 1` → `p = 0` is the exact golden spiral.
- `R(u,1) = 0` (the exponent is always positive) → `p = 1` is `κ ≡ 0`, a straight line.
- `0 < R(u,p) ≤ 1` for `p < 1` → **curved everywhere; no straight segment, no kink**.
- The exponent `1 + β(1−u)` is largest at the inner tip (`u=0`), so the inner coils
  relax faster than the outer ones. `β = 0` relaxes every point equally (uniform).

The total turning shrinks smoothly with `p`:

$$T(p) = \int_0^P \kappa_p(s)\,ds, \qquad T(0) = 4\pi,\quad T(1) = 0$$

## 6. Placement (anchoring)

Reconstruct the raw curve from `κ_p` with `φ₀ = 0`, then apply the rigid motion
that sends the outer (`s = P`) end to `S(4π)` with the golden spiral's tangent there,

$$T(4\pi) = \frac{(k,\ 1)}{c},$$

i.e. rotate by `α = atan2(1,k) − φ(P)` then translate so the outer end lands on
`S(4π)`. This makes `p = 0` reproduce the original spiral and `p = 1` the straight
tangent line at `θ = 4π`; the outer end stays pinned for every `p`, the inner tip
swings free.

## 7. Numerics

`κ_p` is not elementary-integrable for `β > 0`, so both integrals in §4 are done as
a cumulative trapezoid on a uniform arc-length grid `sᵢ = i·Δs`, `Δs = P/N`
(`N ≈ 800`). The measured polyline length matches `P` to a few parts in `10⁴` and
tightens as the curve straightens (a straight segment integrates exactly). For
`β = 0` there is a closed form: `κ_p` is again `1/(A+Bs)`, i.e. another logarithmic
spiral of growth rate `k/(1−p)` and total turning `(1−p)·4π`.

## 8. v1 — the superseded tangent model (kept for comparison)

The first model straightened the inner arc-length fraction into a tangent line:

$$\kappa_p^{\,v1}(s) = \kappa_0(s)\cdot \mathbb{1}\big[s \ge p\,P\big], \qquad \theta^\*(p) = \frac1k\ln\!\big(1 + p\,(e^{4\pi k}-1)\big)$$

i.e. straight on `[0, pP]`, untouched golden spiral on `[pP, P]`. That forces zero
curvature on the inner part and leaves a curvature jump (a visible kink) at
`s = pP`. §5 replaces it. It remains in `spiral.py` (`unravel_curve`) only for the
side-by-side comparison plot.

## 9. Surface (phase 2) — the offset band

The unravel curve is the **inner edge** `I_p(s)`, with tangent angle `φ_p(s)`. The
**outer edge** is a parallel offset along the outward (convex) normal:

$$O_p(s) = I_p(s) + w\,\big(\sin\varphi_p(s),\ -\cos\varphi_p(s)\big)$$

Because a parallel curve satisfies `O_p'(s) = (1 + w\,κ_p)\,t`, the two edges have
**parallel tangents everywhere** — so the end tab is a rectangle by construction,
with no "make the tangents parallel near 4π" solve needed. Offsetting on the
convex side never cusps (`1 + wκ > 0`); the only failure mode is the band
overlapping an adjacent coil if `w` exceeds the perpendicular coil gap (tightest at
the `p = 0` inner tip), so keep `w` modest there.

The width is one scalar per `p`, interpolated between tunable bounds:

$$w(p) = w_{\min} + (w_{\max} - w_{\min})\,p \qquad (\text{default } 0.8 \to 2.5)$$

`w_min` at `p = 0` (dense coils), `w_max` at `p = 1` (straight, roomy); swap to reverse.

- **Hardware tab.** Extend both edge ends by `l_tab` along the shared end tangent →
  a `w × l_tab` rectangle of parallel rails.
- **Tip fillet.** The `θ = 0` cap is blunt (a "boxed edge"). Round its two corners
  with quadratic Béziers whose control point is the corner, extent `tip_fillet`
  (arc length), defined on the `p = 0` geometry — a light rounding by default.

The closed panel outline is: inner edge → tab out → tab end → outer edge (back) →
tip fillet. Implemented in [`surface.py`](surface.py); the outer edge samples 1:1
with the inner edge, so no separate resolution knob is needed.
