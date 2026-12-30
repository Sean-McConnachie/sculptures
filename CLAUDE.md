# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Working style (owner, 2026-12-06)

- **A. Finish without asking.** Try to close every issue (as many as possible) without
  human input: make the sensible call, note it in the issue or commit, and move on.
- **B. One agent by default.** To save tokens, do the work yourself in this session most
  of the time; do not fan out subagents for things a few tool calls can do.
- **C. Subagents only when they clearly pay.** Spawn an independent subagent only for
  big, self-contained work that runs in parallel (e.g. building one artwork from its
  brief), with a tight brief and scope.

<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:7510c1e2 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for persistent knowledge — do NOT use MEMORY.md files

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/SYNC_CONCEPTS.md for details and anti-patterns.

## Session Completion

**When ending a work session**, you MUST complete ALL steps below. Work is NOT complete until `git push` succeeds.

**MANDATORY WORKFLOW:**

1. **File issues for remaining work** - Create issues for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **PUSH TO REMOTE** - This is MANDATORY:
   ```bash
   git pull --rebase
   git push
   git status  # MUST show "up to date with origin"
   ```
5. **Clean up** - Clear stashes, prune remote branches
6. **Verify** - All changes committed AND pushed
7. **Hand off** - Provide context for next session

**CRITICAL RULES:**
- Work is NOT complete until `git push` succeeds
- NEVER stop before pushing - that leaves work stranded locally
- NEVER say "ready to push when you are" - YOU must push
- If push fails, resolve and retry until it succeeds
<!-- END BEADS INTEGRATION -->


## Commands

Environment is managed by **uv** (`pyproject.toml` + committed `uv.lock`).

```bash
uv sync                                   # create/refresh .venv from the lock
uv run python scripts/wave_parabola/sculpture.py   # generate a sculpture (STL + SVG + DXF)
uv run python scripts/nest_dxf.py output/wave_parabola/default/layers   # pack layer DXFs onto sheets
uv run python scripts/golden_spiral/sculpture.py --config X --glb   # + textured GLB for viewing
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --glb b.glb -o out.html
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --site out/   # standalone PWA site
uv run python -m sculpture.sogtools subsample --src scan/ --out small/ --target 600000
uv run python -m arena run --config vanilla          # AI art tournament (arena/configs/*.json)
uv run python -m arena publish output/arena/vanilla/<run>   # -> arena/results/<config>/run.json
uv run python -m website                            # rebuild docs/ (picker, showroom, arena)
```

**Art arena (`arena/`).** Separate from the sculpture pipeline: a co-scientist-style Elo
tournament over *written proposals* for static 2-D computer art on one fixed 1024x1024
canvas. Phases (checkpointed in `state.json`, resumable): brainstorm -> review (+ one
revise) -> Swiss rounds (quick judge, Elo 1200/K32, `arena/elo.py`) -> meta-review ->
evolve top N -> review children -> Swiss rounds (children first) -> finals (round robin,
debate mode, both orders; split = draw). Every role is a Claude Code skill in
`.claude/skills/arena-*` run headless by `arena/sessions.py`: `claude -p "/arena-<role>
tasks/<id>.md"`, cwd = run dir, `--tools Read --permission-mode dontAsk --strict-mcp-config`,
`--settings {"disableAllHooks":true,"claudeMdExcludes":[...]}` (NOT `--setting-sources user`:
that drops project skills; NOT `--safe-mode`/`--bare`: no skills / needs an API key), and
`--json-schema` for the answer. It strips `CLAUDECODE`/`CLAUDE_CODE_*` so it can run inside a
session. Cost: `arena/otel.py` is a 127.0.0.1 OTLP/HTTP-JSON receiver; sessions are tagged
via `OTEL_RESOURCE_ATTRIBUTES` and cost = sum of `claude_code.api_request` `cost_usd`
(cross-checked against the CLI's `total_cost_usd`; the budget uses the larger). The judge is
blind (no Elo, lineage or reviews). Configs (`arena/configs/*.json`, `ArenaConfig` on
`sculpture/config.py`) set sizes, models/effort, `max_cost`, the proposer `focus` and the
judge `rubric`; each config is one tab on the site. Large runs (iteration 4, `topics-2027`) switch on more
config fields, all off by default: `domains` (a `research` phase first: one `/arena-research`
session per domain with WebSearch, the only role that has it; sourced topics go to the
artists), `batch`/`lenses` (parallel brainstorm sessions), `full_rounds`/`pool` (later rounds
only for the leaders), `generations` (repeat meta-review -> evolve -> rounds), `family_cap`,
`provisional_*`, and the plan stops `max_usage`/`max_points`/`breed_until` (`arena/usage.py`:
the account's weekly usage, from the `rate_limit_event` each session reports; private, never
published). Every answer is saved in `answers/`, so a resumed run never pays twice; a
sign-out, limit or outage makes the run wait, not fail (`Unavailable` in `sessions.py`). Run
long tournaments as a memory-capped user unit (`systemd-run --user --unit=... -p MemoryMax=2G`,
~50 MB per session) and tell the other agents first. Test changes for free with a fake CLI via
`ARENA_CLAUDE_BIN`. A config's `extra_fields` (name -> instruction) adds proposal fields
after the title (iteration 3: `topic`, `about`); the judge sees them too. `python -m arena publish <run>` copies
`results.json` to `arena/results/<config>/run.json` (committed); above 60 entries it is slimmed
(`arena/publish.py`) and the whole record goes to `full.json.xz`. `python -m arena implement
<config> <id>` builds a picked proposal: the session (kept alive with `--resume`) writes
`render(width, height, seed)`, `arena/canvas.py` renders it in the sandbox (static check,
`unshare -rn`, nice, rlimits, timeout + the audit hook in `arena/_sandbox.py`; keep every
layer), the artist reads its PNG and revises; the result lands in
`arena/results/<config>/<id>/` (`art.py`, `art.webp`, `build.json`). Runs live under `output/`.
`resolution` (default 1024; `topics-2027` is 4096) is the finished size; proposals stay in 1024
canvas units. `python -m arena render <art.py> -o x.png --size N`: up to 2048 uses the art-render
exception, above that `/srv/dev/.heavy.lock` with 4 GB (AGENTS.md rule 9). For the best quality
skip `implement`: `python -m arena brief <config>` writes a BRIEF.md per winner for one build agent
each, then a blind critic agent and a revision. Check the proposal's facts at source before
publishing: `facts.json` beside `art.py` (`topic`, `evidence`) overrides the proposal's on the wall.

**Website (`website/` -> `docs/`).** `uv run python -m website` rebuilds all of `docs/`:
`/` project picker (`website/templates/picker.html`, canvas previews from the golden-spiral
DXFs in `bench/fixtures` and the published arena results), `/showroom/` (`build_site(...,
page_dir="showroom", pwa=False)`; heavy assets stay at the root), `/arena/`
(`templates/arena.html` + `docs/arena/data/<config>.json`), one site-wide manifest and
`sw.js` (network-first pages/JSON, cache-first assets; retires the old `showroom-*`
worker; it must never navigate/reload open pages). The arena page lists tournaments newest
first; the room shows the selected one's top 3 with a one-paragraph `about` (artist.json
`about`, else the proposal's) and technical notes folded away; "View the code" opens art.py
in Monaco (CDN) and can run it in the visitor's browser with Pyodide (nothing server-side). The showroom's title/models/layout live in `website/showroom.json`. Never edit
`docs/` by hand.

**Showroom (client visualisation).** `sculpture/showroom.py` packages a gaussian-splat
room scan (SOG format: `meta.json` + WebPs, or a zipped `.sog`) plus any number of
sculpture GLBs into ONE self-contained HTML viewer — assets embedded base64, zero
network requests, orbit/fly camera, click-select + move/rotate/scale gizmos, room
calibration, layout export/`--layout` re-bake. The `--site` build (and only it)
adds the self-hosted GoatCounter snippet (`GOATCOUNTER_URL`, host-prefixed page
paths, `ai-art/<event>` events wired from the page HTML, not the bundle;
`--no-analytics` omits it); its service worker handles same-origin GETs only.
`docs/` is served at https://ai-art.jmcc.nz from `main` (built by `python -m website`). Until 2026-12-23
the site was sculptures.jmcc.nz, which now redirects there (path kept). The orphan
`pages-redirect` branch is the old GitHub Pages address: a redirect stub (keeps
path/query/hash, no analytics) plus a self-unregistering `sw.js`; never put the
viewer back on it. GLBs come from `--glb` on a generation
script (`sculpture/gltf.py` — stdlib GLB writer; panel caps get the face-veneer
material, walls the ply edge-grain, with metric UVs; Y-up, origin at floor centre).
Materials live in **`textures/<name>/material.json`** (+`basecolor.jpg`, regenerable
via `textures/generate_textures.py`) and are looked up by folder name through
`sculpture/materials.py` — drop a folder in to add a material (e.g. for aluminium
bars). The viewer app is `sculpture/viewer/` — `bundle.js` (PlayCanvas + app) is
COMMITTED so Python-only users never need node; rebuild with `sculpture/viewer/build.sh`
after touching `src/main.js`. `sculpture/sogtools.py` decimates a SOG scan to a byte
budget (stride subsample over the Morton order + codebook scale-boost to close the
coverage holes) for size-capped embeds; keep the full scan for local viewing.
Note SOG v2 `means` bounds in `meta.json` are **log-encoded** (`sign(v)*(exp(|v|)-1)`
gives metres); splat scans are y-down, the viewer's default room transform flips them.

The nesting CLI (`sculpture/nest.py`) works in **mm** (unlike the metres-based mesh
pipeline) and accepts unit-suffixed lengths (`--width 1.2m` == 1200 mm; bare numbers
are mm; default sheet 1.2 m x 2.4 m). Packing is true-shape: parts are rasterised
onto an occupancy grid (`--resolution`, default 4 mm; finer = tighter but slower)
and placed greedily lowest-top-then-leftmost at candidate angles (`--angles
0,90,180,270` default, or `--angle-step N`), so parts nest into each other's
concavities. It opens as many sheets as needed and writes one `sheet_NNN.dxf` per
sheet into a folder (default `<dir>/nested/`, or `-o DIR`); stale `sheet_*` files
are cleared on re-run. `--spacing`/`--margin` set part and edge gaps (guaranteed
via conservative disc dilation of the raster masks), `--max-sheets` caps output,
`--preview`/`--show` render PNGs. Parts larger than the usable sheet are reported
as unplaceable, never silently dropped.

Packing depth is tiered via `--effort quick|normal|hard|max` (grid resolution,
contact-scored placement + settle-and-refill compaction, seeded multi-start
restarts, and at `max` a spooning pre-pass that fuses pairs of identical parts
that interlock). `--time-budget SECONDS` keeps annealing the packing order for
that long; `--seed` makes randomized search reproducible. Every algorithm change
must be benchmarked: `uv run python bench/run_bench.py --label "<change>"`
appends comparable rows (placed/sheets/fill/runtime per fixture config) to
`bench/results.csv`.

Useful flags on any sculpture script:
`--config NAME` (load a design version, see below), `--q N` (curve samples per layer;
the coarseness/speed knob), `--preview` (write a matplotlib PNG), `--show` (open an
interactive 3-D window), `--no-svg` / `--no-dxf`, `--outdir DIR`.

**Config / versioning.** Each generation script declares a pydantic model of its
parameters (`WaveParabolaConfig`, `GoldenSpiralConfig`, subclasses of
`DesignConfig`); the field defaults are the *seed* design. Each sculpture keeps its
**own** `config/` directory next to its script (`scripts/<sculpture>/config/`,
beside `scripts/<sculpture>/sculpture.py`) — not one monolithic outer one. A design *version* is a JSON file in there, and its **stem
names the output folder**: `--config tall` reads `.../config/tall.json` and writes
to `output/<...>/tall/`, with the effective parameters saved back as
`output/<...>/tall/config.json` (provenance — an output folder is self-describing).
**No `--config` loads `<config_dir>/default.json` if it exists** (so editing that
file is how you change the default run), falling back to model defaults only when it
is absent. Unknown/renamed keys are rejected (`extra='forbid'`), so parameter drift
fails loudly. `--q` (and, for golden_spiral, `--mirror-mode`) override the loaded
config in-place. The machinery lives in `sculpture/config.py`; the `config/` dirs are
committed, `output/` is not.

There is **no test suite or linter configured**. Running a script is the smoke test:
it prints layer count, triangle count, bounding box, and timing, and fails fast if a
profile self-intersects. The core geometry (`sculpture/geometry, layers, mesh,
exporters`) is pure stdlib; `rich` powers progress/logging (`sculpture/progress.py`,
which degrades to stdlib `logging` if absent) and `pydantic` powers the config module
(`sculpture/config.py`). matplotlib (from the venv) is needed *only* for
`--preview`/`--show`.

`sculpture/progress.py` gives every pipeline stage an `indicatif`-style progress bar
plus a shared `rich` logger (`get_logger(__name__)` / `track(seq, "desc")`). Bars auto-
suppress off a TTY and emit log lines instead; silence them with `SCULPTURE_QUIET=1` (or
`set_quiet(True)`), and set verbosity with `SCULPTURE_LOG_LEVEL`. Logs go to **stderr** so
piped STL/SVG on stdout stays clean.

## Architecture

The pattern is **thin per-sculpture scripts on top of a reusable library**: a script in
`scripts/` defines an equation and parameters; everything downstream lives in `sculpture/`
and is shared. The pipeline is four stages, each its own module:

`profiles/geometry` (define curve) → `layers.build_layers` (slice) →
`mesh.build_mesh` (extrude) → `exporters` (write STL + SVG/DXF).

`build_layers` is the `z = f(y)` height-profile path (sampled + sealed against a
flat base). When a panel's face is a full 2-D polygon no `z = f(y)` can describe
(e.g. the `golden_spiral` band), use **`layers.build_layers_from_outlines`**
instead: it takes `outline_for_x(index, x_center) -> [polygon, ...]`, forces each
polygon CCW, and makes one `Layer`/prism per polygon (so a panel can be several
disjoint bodies). Mesh + exporters downstream are identical. Validate such
polygons with `geometry.profile_is_simple` before meshing — `ear_clip` assumes a
simple CCW outline.

Load-bearing conventions that span multiple files — violating any of these breaks output
in non-obvious ways:

- **Axes.** `x` is the stacking axis (one plywood panel per slice); the `y–z` plane is the
  face the CNC routes. A panel is a single 2-D outline extruded through its thickness, so
  its walls are vertical — the core plywood constraint. A profile that needs to vary
  *within* a panel cannot be represented.

- **Units.** All geometry is computed in **metres** and exported in **millimetres** via the
  `scale=1000` default in `exporters.py`. Curve coefficients carry inverse-length units
  (e.g. `a` in `z=a·y²`) and are applied *in metres* before scaling — do not pre-scale them.

- **Winding.** 2-D profiles are stored **counter-clockwise** (`closed_profile` calls
  `ensure_ccw`). `mesh.extrude_layer` depends on that CCW order to emit outward normals
  (back cap keeps order → +x, front cap reversed → −x, walls wound for outward), and
  `geometry.ear_clip` *raises* on non-CCW input. Feeding a CW polygon silently inverts the
  solid's normals.

- **The STL is intentionally many bodies, not one manifold.** Each panel is its own
  watertight prism; flush-adjacent panels (pitch == thickness) share a coincident base edge,
  so the whole-mesh union is not a single 2-manifold. This is correct — the panels are
  separate physical sheets. Validate watertightness *per prism*, never on the welded union.

- **Sealing a curve into a solid.** `closed_profile` turns an open curve into a fillable
  outline by closing it with a flat edge at `base_z`. `base_z` must stay entirely on one side
  of the curve across the y-span or the outline self-intersects; `profile_clearance` measures
  the margin and scripts warn when it is ≤ 0.

- **Coarseness cost.** `q` (curve samples/layer) drives detail. `ear_clip` is O(n²) per cap,
  so large `q` gets slow (≈5 s at q=500 vs ≈160 ms at the q=60 default). `SLICE_PITCH` and
  `LAYER_THICKNESS` are deliberately separate constants: equal → flush glued stack;
  `pitch = thickness + gap` → air gaps.

## Adding a sculpture

Copy the `scripts/wave_parabola/` folder and change three things in `sculpture.py`: the profile curve (`curve_for_x`),
how it sweeps along x, and the panel/pitch/coarseness constants (module-level, in metres).
Slicing, meshing, and all exporters are reused unchanged.
