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
curvature by a position-dependent **retention factor** `R(u,p)`:

$$\kappa_p(s) = \kappa_0(s)\cdot R(u,p)$$

The `unravel_type` config selects `R`; both share the shape knob `β`
(**default `β = 1.5`**) and both keep `p=0` pristine, `p=1` straight, and stay C²
(κ continuous) in between.

### 5a. `whole_length` — the whole wire relaxes together (default)

$$\boxed{\,R(u,p) = (1-p)^{\,1+\beta(1-u)}\,}$$

- `R(u,0) = 1` → `p = 0` is the exact golden spiral.
- `R(u,1) = 0` (the exponent is always positive) → `p = 1` is `κ ≡ 0`, a straight line.
- `0 < R(u,p) ≤ 1` for `p < 1` → **curved everywhere; no straight segment, no kink**.
- The exponent `1 + β(1−u)` is largest at the inner tip (`u=0`), so the inner coils
  relax faster than the outer ones. `β = 0` relaxes every point equally (uniform).
- The exponent is **never zero**, so *every* point — outer coils included — loses
  curvature the instant `p>0`: the outer coils open up and sweep across the stack.

### 5b. `upto_p` — a peel front at `u = p` (outer coils locked)

$$\boxed{\,R(u,p) = \begin{cases} 1 & u \ge p \\[2pt] (1-p)^{\,v\,(1+\beta v)},\ \ v=\dfrac{p-u}{p} & u < p \end{cases}\,}$$

A **peel front** sits at `u = p`. Outside it (`u ≥ p`) the factor is exactly `1`, so
`κ_p = κ_0` there and — because §6 anchors the outer end on the pristine spiral — the
whole outer arc `[pP, P]` **coincides exactly with the golden spiral for every `p`**
(numerically: 0 mm deviation). It stays *locked* and never covers itself as `p` grows
up the stack. Inside the front the inner tail straightens, with `v ∈ [0,1]` the
distance behind the front:

- `v=0` at the front (`u=p`) → `R=1`, continuous with the locked outer side (κ
  continuous ⇒ still C², no kink);
- `v=1` at the tip (`u=0`) → `R=(1-p)^{1+β}`, the **same tip law** as `whole_length`;
- `p→0` leaves the whole spiral pristine; `p→1` drives `R→0` for all `u<1` → straight.

This is the smooth analogue of the §8 hard tangent model: same "peel from the inside,
outer arc untouched" idea, but C² instead of G¹ (no curvature jump at the front).

The total turning shrinks smoothly with `p` in both:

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

The offset width need not be constant: the sculpture stage (§11) **tapers it along
the spiral arc** (`w_inner` at the inner tip → `w_outer` at the outer/tab end).
`build_surface` also accepts a constant width — an explicit scalar `w`, or the 1-D
fallback `w(p) = w_min + (w_max−w_min)·p` used by the exploration plots.

- **Hardware tab.** Extend both edge ends by `l_tab` along the shared end tangent →
  a `w × l_tab` rectangle of parallel rails.
- **Tip fillet.** The `θ = 0` cap is blunt (a "boxed edge"). Round its two corners
  with quadratic Béziers whose control point is the corner, extent `tip_fillet`
  (arc length), defined on the `p = 0` geometry — a light rounding by default.

The closed panel outline is: inner edge → tab out → tab end → outer edge (back) →
tip fillet. Implemented in [`surface.py`](surface.py); the outer edge samples 1:1
with the inner edge, so no separate resolution knob is needed.

## 10. Sculpture shape (phase 3) — mirror and fold

One band is lopsided (all its mass to one side of the tab). The sculpture
balances it by **mirroring the band off the tab** into a two-arm panel, then
**folding** that panel up the stacking axis. Implemented in
[`mirror.py`](mirror.py); still plots-only in [`plot_sculpture.py`](plot_sculpture.py).

**Step 1 — mirror (one panel's shape).** Let `C` be the tab centroid and `ψ` the
tab-axis direction (the shared end tangent). The second arm is a rigid image of
the band's outline `A`:

- `rotate` (default): `B = 2C − A` — a 180° point reflection. Same handedness →
  a **partially-completed "S"**. Because the tab rectangle is centrally symmetric
  about its own centroid, `2C − (\text{tab}) = (\text{tab})`: the two arms share
  **one** central tab, not two. As `p → 1` both arms become collinear through `C`
  → a single straight bar.
- `reflect`: mirror `A` across the line through `C` at angle `ψ` → opposite
  handedness, a mirror-symmetric butterfly.
- `perp`: mirror across the line through `C` at `ψ + π/2` → a C.

The planar reflection of a point `x` across the line through `C` at angle `θ` is

$$x' = C + M_\theta\,(x - C), \qquad M_\theta = \begin{pmatrix}\cos 2\theta & \sin 2\theta\\ \sin 2\theta & -\cos 2\theta\end{pmatrix}$$

**Step 2 — fold (up the stacking axis).** Panel `i` of `M` gets `t = i/(M-1)` and

$$p(t) = 1 - |\,2t - 1\,|\quad(0 \to 1 \to 0), \qquad \text{fold}(t) = \begin{cases}+1 & t \le \tfrac12\\ -1 & t > \tfrac12\end{cases}$$

so `p` unravels the coil to a straight sheet at the middle of the stack and
re-ravels it. The returning half (`fold = −1`) is reflected once more across the
tab axis (`M_ψ` about `C`), so it folds to the opposite side — the finished stack
is symmetric (coil → straight → coil, opening the other way). Since every
transform here is rigid, arc length `P` and the whole surface construction of §9
carry through untouched.

## 11. From shape to sculpture (phase 4) — mapping `p` onto the stacking axis

The fold sweep of §10 becomes the third dimension: one plywood panel per stack
step, its `(y, z)` cut face the two-arm band at that step's `p`. Implemented in
[`sculpture.py`](sculpture.py) on the shared `sculpture/` pipeline.

**Scale.** `P` is the master size knob. `total_length` is linear in the inner
radius `r0`, so `r0 = P / total_length(1)` (`spiral.scale_for_length`) makes the
unraveled wire exactly `P` long; everything — points, offsets, arc length —
scales with it. Widths, the tab and the tip fillet are kept in **physical mm**
instead (a plywood strip width is a real constraint, independent of `P`). All
panels are registered by subtracting the fixed anchor `S(θ_max)` (pinned for every
`p`), so the mount lines up down the stack. Because the `S` mirrors the wire about
the tab, the straight (`p→1`) panel spans ≈ `2P`.

**`theta_max`** — how far the spiral winds (default `4π`, two turns). Configured as
a pi-expression string (`"pi"`, `"4*pi"`, `"3.2pi"`, `"pi/2"`, …) parsed by
`spiral.parse_theta`. It only changes the θ-range endpoint; because everything
downstream is arc-length parametrized over `[0, P]`, `P`, the anchor and the
curvature reconstruction all adapt (the total turning at `p=0` is exactly `θ_max`).

**`unravel_type`** — which retention `R(u,p)` shapes the unravel (§5):
`whole_length` (default, §5a) relaxes the whole wire together, so the outer coils
open up and move across the stack; `upto_p` (§5b) peels only the inner arc up to
`u = p` and keeps the outer coils **locked to the pristine spiral** (0 mm
deviation), so they never cover themselves as `p` sweeps the stack. Both keep
`p=0` pristine, `p=1` straight, and stay C² in between; `β` still tunes the
inner-first strength.

**`upto_p_warp`** (upto_p only) — warps how `p` maps onto the layer, on top of
`fold_sequence`'s triangle. With `t` the layer's triangle value (`0` at each
coiled end, `1` at the straight center), applied per half so the `0→1→0` sweep
stays symmetric; inert for `whole_length`. Two shapes:

*`power`* — `p = t^{1/\text{bias}}`, tuned by **`upto_p_bias`**:

- `bias = 1` → the plain linear triangle;
- `bias > 1` → concave, so `dp/dt → ∞` at the ends: `p` **activates fast just
  inside each coiled tip and plateaus toward the center** (the peel front races
  in from the tips, then crawls through the middle);
- `bias < 1` → the opposite (slow at the tips, fast to the center).

*`stepped`* — a smooth **staircase**, tuned by **`upto_p_steps`** `= K`: split
`[0,1]` into `K` equal sub-intervals, each a Hermite smoothstep
`S(x)=3x²−2x³` (`S'(0)=S'(1)=0`), so

$$p = \frac{ j + S(tK - j) }{K}, \qquad j = \min(\lfloor tK\rfloor,\ K-1)$$

is monotonic with **zero slope (p moves slowly) at every `t = j/K`** and quick
motion between. `K=1` is a single S-curve (slow only at the tips and center);
`K=2` adds one plateau at `t=½` → mirrored across the fold, `p` lingers at the
tips, `¼`, center, and `¾` (`p ≈ 0, ½, 1, ½, 0`). This is the "slow at the tips,
center, and ¼/¾" schedule.

**Width.** The band width **tapers along the spiral arc**, the same profile on
every layer (independent of the unravel `p` / stacking `x`):

$$w(u) = \mathrm{lerp}(u,\ w^{xz}_{\min},\ w^{xz}_{\max}), \qquad u = \tfrac{s}{P} = \tfrac{i}{N-1}$$

so `w_xz_min` is the width at the inner (coiled) tip (`u = 0`) and `w_xz_max` at
the outer (straight / tab) end (`u = 1`). The outer edge is then a *variable*
offset `O_i = I_i + w(u_i)·n_i` — no longer a parallel curve — but the tab is
still built from the end tangent so it stays a rectangle and the 180° merge is
unaffected. Because the band is thin where the coils are tightest (the inner
tip), the overlap risk drops; keep `w_xz_min` modest if the innermost coils still
touch.

**`rotate_angle_deg`** — the arm angle for `rotate` mode (default `180`). At `180°`
the tab is centrally symmetric about its centroid, so the two arms share it and
merge into one simple `S` (§9's `s_outline`, one prism/panel). At any other angle
the rotated tab no longer coincides, so the two arms are kept as **separate
prisms** (two bodies/panel), the second arm being the first rotated by that angle
about the tab centroid.

**Panels.** `18 mm` ply + `18 mm` gap ⇒ `36 mm` pitch; `1.8 m` along `x` ⇒
`round(1.8 / 0.036) = 50` slots. `p` follows `fold_sequence(50, mode)`, a triangle
wave peaking at `p ≈ 0.98` (it never reaches the degenerate straight line `p = 1`).
The `fold_mode` config field picks how the returning half sweeps:

- `same` (default) — same `0→1→0` sweep, `fold = +1` throughout: the return half
  re-coils in the *same* handedness, so the whole stack reads as one consistent
  rotate-`S` (symmetric, no mirror). This is the "looks like rotate" default.
- `reflect` — the return half is mirrored across the tab axis (`fold = −1`),
  opposite chirality; viewed down the stack the two ends read as a butterfly (the
  §10 "opposite fold").
- `none` — `p` ramps `0→1` once: a one-directional coiled→straight sweep.

**Bodies.** For `rotate`, the two arms share one tab and merge into a single
simple polygon (`mirror.s_outline`): cut each arm's outline at the tab *far* edge,
keep arm A's two *side* edges, and splice arm B's *body* (only) across — the near
and far tab edges become interior and vanish. One prism, one cut file per panel.
For `reflect` / `perp` the arms overlap, so each stays its own prism (two cut
files per panel) — the STL is intentionally many bodies (see the repo notes).

**Validation.** Each outline is checked with `geometry.profile_is_simple`
(pairwise edge crossings); a band wide enough to overlap a neighbouring coil is
reported so `w`/`P` can be reduced. Merged outlines come out clockwise and are
forced CCW by `build_layers_from_outlines` before the mesh stage.
