# sculptures

At the start of July 2026, I started building a bird wing inspired by
[Bunjil](https://www.eness.com/permanent/bunjil).

<p><img src="media/bird_wing.jpg" alt="The bird wing, built by hand" width="420"></p>

This was done largely by hand, using a jigsaw and a 3D printer for the upper
tube. With my awe for mathematics and a technical skillset, I thought the next
logical step would be to design in software, then use a CNC router to cut each
plywood piece.

[**Walk through the showroom →**](https://ai-art.jmcc.nz/showroom/)

[![Three golden-spiral studies placed in a scanned room](media/screenshots/showroom-01.jpg)](https://ai-art.jmcc.nz/showroom/)

Using this approach, it is also possible to optimize the arrangement of parts
to minimize waste (although this particular example, at this scale, has some
uncooperative shapes):

<p>
  <img src="media/nested/sheet_000.png" alt="Nested cut sheet 1" width="32%">
  <img src="media/nested/sheet_001.png" alt="Nested cut sheet 2" width="32%">
  <img src="media/nested/sheet_002.png" alt="Nested cut sheet 3" width="32%">
</p>

This all costs a fair amount of money, so for now, it's staying digital.

---

## Technicalities

Equation-defined 3-D sculptures, built as stacks of flat panels (plywood),
exported as **STL** for viewing/printing and as **SVG + DXF** cut outlines for
CNC routing / laser cutting.

## Idea

You describe a shape with a maths equation, a Python script turns it into a
stack of layers, and you get two coordinated outputs in the **same real-world
dimensions**:

- a solid **STL** mesh — to view the finished assembly in 3-D, and
- one **cut outline per layer** (SVG + DXF) — to route each plywood panel.

The stacking axis is **x** (one panel per slice). The cut face each panel
presents to the router is the **y–z** plane. Because plywood can only be cut
with vertical walls, every panel has a single 2-D outline extruded through its
thickness.

## Layout

```
sculpture/            reusable library (stdlib + rich for progress/logging)
  profiles.py         curve functions (z = a·y²) + interpolation
  geometry.py         2-D polygons, closed-profile builder, ear-clip triangulation
  layers.py           slice a profile-that-varies-along-x into panels
  mesh.py             extrude panels into a watertight triangle mesh
  exporters.py        binary STL + per-layer SVG + per-layer DXF
  gltf.py             textured GLB writer (materials from textures/)
  nest.py             true-shape nesting of layer DXFs onto sheets
  showroom.py         package GLBs + a room scan into the interactive viewer
  progress.py         indicatif-style progress bars + shared rich logger
  preview.py          optional matplotlib PNG / interactive view
  viewer/             showroom viewer app (bundle.js is committed)
scripts/              one folder per sculpture: sculpture.py + config/ design versions
  golden_spiral/      the second sculpture
  wave_parabola/      the first sculpture
  nest_dxf.py         CLI for sculpture/nest.py
arena/                AI art tournament: one AI proposes, another judges, Elo ranks
  configs/            one JSON per iteration (focus + rubric + sizes)
  results/            published tournament results + built pieces (shown on the site)
website/              builds docs/: project picker, showroom page, arena page
.claude/skills/       arena-propose / review / judge / meta-review / evolve / implement
textures/             material library (plywood face/edge, aluminium, …)
bench/                nesting benchmark: fixtures + results.csv
docs/                 the website served at ai-art.jmcc.nz (generated)
media/                images used by this README (photos, screenshots, nested sheets)
freecad/              early FreeCAD drafts
output/               generated STL / SVG / DXF / PNG and arena runs (not committed)
```

The pipeline, in four calls:

```python
layers = build_layers(...)          # 1. slice the profile into panels
mesh   = build_mesh(layers)         # 2. extrude to a triangle mesh
write_binary_stl(mesh, "out.stl")   # 3a. 3-D view / print
write_layer_outlines(layers, "layers/")  # 3b. CNC cut files (SVG + DXF)
```

## The second sculpture — `golden_spiral`

A golden-spiral band, mirrored into two arms, that **unravels along the stacking
axis**: each panel's cut face is the band at one step of the unravel parameter
`p` (0 = coiled, 1 = straight), swept `0 → 1 → 0` so the stack re-coils
symmetrically. Mirror modes (`rotate` / `reflect` / `perp`) and fold modes
(`same` / `reflect` / `none`) give the design versions in
`scripts/golden_spiral/config/` — e.g. `rotate180_reflect`, `reflect_reflect`,
`perp_same`.

```bash
uv run python scripts/golden_spiral/sculpture.py --config rotate180_reflect
uv run python scripts/golden_spiral/sculpture.py --config perp_same --glb   # + textured GLB
```

`--glb` adds a plywood-textured GLB (birch face veneer on the CNC faces, ply
edge-grain on the walls — materials from `textures/`) for the showroom below.

## The first sculpture — `wave_parabola`

Each layer's profile is `z = a·y²`. The coefficient `a` is linearly
interpolated along the stacking axis:

| x       | a    |
|---------|------|
| 0.0 m   | 0.10 |
| 1.0 m   | 0.70 |

Each panel uses `a` evaluated at its **centre** `x = (x₁ + x₂)/2`, held constant
through the slab (vertical walls). Panels are **18 mm thick** with an **18 mm air
gap** between them (so the centre-to-centre `SLICE_PITCH` is 36 mm). Thickness and
gap are defined separately in the script — set `SLICE_GAP = 0` for a flush glued
stack. The parabola is sealed into a solid by a flat base 50 mm below the vertex,
so every panel is watertight.

Run it:

```bash
uv run python scripts/wave_parabola/sculpture.py      # default coarseness (q=60)
uv run python scripts/wave_parabola/sculpture.py --q 200            # finer / slower
uv run python scripts/wave_parabola/sculpture.py --q 24 --preview   # coarse + PNG preview
uv run python scripts/wave_parabola/sculpture.py --show             # interactive 3-D window
```

`--q` is the **coarseness knob**: samples along the curve per layer. Higher =
finer detail and smoother STL, lower = faster generation. Defaults generate in
well under a second.

Outputs land in `output/wave_parabola/<config>/`:
- `wave_parabola.stl`
- `layers/layer_000_x0009mm.svg` … one SVG + DXF per panel (real-scale, mm)
- `wave_parabola.png` (only with `--preview`)

## Showroom — the sculptures in a real room

An interactive 3-D viewer that places the sculpture GLBs inside a gaussian-splat
scan of a real room, so a client can walk the space and rearrange the pieces
(move / rotate / scale gizmos, absolute transform fields, layout export).

**Live viewer (installable PWA):** <https://ai-art.jmcc.nz/showroom/>

| | |
|---|---|
| ![showroom](media/screenshots/showroom-02.jpg) | ![showroom](media/screenshots/showroom-03.jpg) |
| ![showroom](media/screenshots/showroom-04.jpg) | ![showroom](media/screenshots/showroom-05.jpg) |
| ![showroom](media/screenshots/showroom-06.jpg) | ![showroom](media/screenshots/showroom-07.jpg) |

Build it yourself (room scans in SOG format, e.g. from
[SuperSplat](https://superspl.at)):

```bash
# one self-contained HTML file (works from file://, email, anywhere):
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --glb b.glb -o showroom.html

# or a multi-file installable PWA site:
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --site out/ \
    --layout placements.json --title "Golden spiral studies"
# (this repo's docs/ is the whole website; rebuild it with `uv run python -m website`)
```

The `--site` build counts visits with a self-hosted, cookie-free
[GoatCounter](https://www.goatcounter.com) at `stats.jmcc.nz`: page views, plus
events for selecting a sculpture, exporting a layout and installing the app.
Add `--no-analytics` to leave it out. The single-file build makes no network
requests.

## Art arena — one AI proposes, another judges

`arena/` runs a tournament over **written proposals** for art made purely by
computer: a static image on one fixed 1024 × 1024 canvas, computed by a Python
module (numpy + Pillow, no external files). It is modelled on Google's AI
co-scientist, and every role is a Claude Code skill in `.claude/skills/`:

1. **Brainstorm** (`arena-propose`). 20 distinct proposals: concept, visual,
   technique, grounding, hook and risks.
2. **Review** (`arena-review`). Each proposal is scored for novelty, aesthetic
   potential, feasibility on the canvas and specificity. A flagged proposal is
   revised once.
3. **Swiss rounds** (`arena-judge`, quick mode). The judge compares two
   proposals at a time, blind: no ratings, lineage or reviews. Every entry
   starts at Elo 1200 (K 32).
4. **Meta-review** (`arena-meta-review`). What the judge rewards and punishes
   becomes advice for the next generation.
5. **Evolve** (`arena-evolve`). Each of the top 6 breeds a child (refine,
   combine, simplify or diverge). The children are reviewed and play more
   rounds, paired first.
6. **Finals** (`arena-judge`, debate mode). The top 6 play a round robin. Each
   pair is judged twice, in both orders, after a simulated debate, and a split
   verdict is a draw.

The top 3 go to the owner. A picked proposal is then built with
`arena-implement`: the artist writes `render(width, height, seed)`, the sandbox
renders it, and the artist looks at its own PNG and revises (up to 3 renders).

```bash
uv run python -m arena run --config vanilla                  # arena/configs/vanilla.json
uv run python -m arena run --config vanilla --ideas 6 --max-cost 10   # smaller
uv run python -m arena resume output/arena/vanilla/<run>     # phases are checkpointed
uv run python -m arena leaderboard output/arena/vanilla/<run>
uv run python -m arena publish output/arena/vanilla/<run>    # -> arena/results/vanilla/run.json
uv run python -m arena implement vanilla p07                 # build a picked proposal
```

Each **config** in `arena/configs/` is one iteration of the experiment and one
tab on the site. A config sets the tournament size, the models and effort per
role, the budget, the brief's **focus** and the judge's weighted **rubric**:

- `vanilla`: an open brief;
- `philosophy-maths-nature`: every piece rests on a philosophical idea, real
  mathematical structure and a natural phenomenon. The rubric adds weighted
  criteria for each.
- `contemporary`: the same, and every piece is about a live question of our time;
- `topics-2027`: the questions of 2027, at a much larger scale (see below).

**Larger tournaments.** `topics-2027` adds four things to the flow above, each a
config field that is off by default:

- **Research** (`arena-research`). One session per field of life searches the web
  for the open questions of the year. Each topic comes back with sourced facts and
  the main points of view, and the artists build on them.
- **Parallel brainstorms.** Many sessions of 5 ideas each, every one with its own
  topics and its own way in.
- **An active pool.** After the first rounds only the leaders play on.
- **Generations.** Meta-review, breeding and more rounds repeat until the run
  reaches its share of the plan. At most 2 of one family reach the finals, and the
  top 3 come from three different fields.

It stops on the plan's weekly usage (`max_usage`, `breed_until`), which every
session reports. Each answer is saved, so `arena resume` never pays twice. If the
box is signed out or limited, the run waits.

**Size of the pieces.** A config's `resolution` sets the finished size: 1024 for the
first three iterations, 4096 for `topics-2027`. Proposals always use 1024 canvas units,
so the same code draws a quick draft or the original:

```bash
uv run python -m arena render art.py -o draft.png --size 1024
uv run python -m arena render art.py -o full.png --size 4096   # waits for the box's heavy-job lock
```

**From winner to wall.** `arena brief <config>` writes a brief for each winner. An artist
builds the piece from it. A critic who knows nothing about the piece then looks at it as a
thumbnail, whole and close up, and the artist revises. The facts are checked at their
sources; corrections go into `arena/results/<config>/<id>/facts.json` (`topic`,
`evidence`), which the wall shows in place of the proposal's.

**How the sessions run.** Each task is a headless `claude -p "/arena-<role>
tasks/<id>.md"`, started in the run folder and using the logged-in CLI (no API
key). It runs with:

- `--tools Read` and `--permission-mode dontAsk`, so it can read its task file
  and nothing else;
- `--strict-mcp-config`;
- settings that disable hooks and exclude every CLAUDE.md;
- `--json-schema`, so answers come back validated.

**Cost** comes from Claude Code's OpenTelemetry export. The run starts an
OTLP/HTTP receiver on 127.0.0.1 and tags each session with its run, config,
role and task. Cost is the sum of `cost_usd` over the `claude_code.api_request`
events, and the CLI's own `total_cost_usd` is a cross-check. A run stops at its
`max_cost` and still writes its results.

**Where the files go.** Runs are kept in `output/arena/<config>/<time>/` (not
committed): `state.json`, `tasks/`, `calls.jsonl`, `otel.jsonl` (account fields
stripped) and `results.json`.

**Sandboxing.** The model-written art code is sandboxed in layers, but no single
layer is a security boundary:

- a static check: allowlisted imports only, and no file, exec or introspection
  builtins;
- no network (`unshare -rn`);
- `nice -n 10`, CPU and memory rlimits, and a timeout;
- an audit hook that refuses file writes, subprocesses and sockets.

## The website — ai-art.jmcc.nz

`docs/` is the deployed site, built by `uv run python -m website`:

| Path | Page |
|---|---|
| `/` | Project picker. Each project has a live preview: the real golden-spiral panels assembling and turning, and the arena's Elo ladder replaying a tournament. |
| `/showroom/` | The 3-D showroom. Its assets stay at the site root. |
| `/arena/` | The arena: one tab per config, with the podium, Elo race chart, leaderboard, meta-review and every verdict. |

A tab strip links the three pages. One manifest and one service worker cover
the whole site: pages and JSON are network-first, and the heavy assets are
cache-first. The worker also retires the old showroom-only worker.

The inputs are:

- `website/showroom.json`: the showroom's title, models and baked layout;
- the committed `docs/assets`;
- the golden-spiral panel DXFs in `bench/fixtures`;
- `arena/results/`.

Deploying is `bin/deploy ai-art` in hostedslop, which ships `docs/`.

## Viewing in VS Code

- **STL**: install a mesh-viewer extension such as *"3D Viewer for VSCode"*
  (`slevesque.vscode-3d-viewer`), then open `output/wave_parabola/default/wave_parabola.stl`.
- **PNG**: run with `--preview` and open the `.png` directly.
- **SVG**: open a `layers/*.svg` — VS Code previews SVG natively (each is drawn
  at true millimetre scale for the router).

## Units

Geometry is computed in **metres** internally and exported in **millimetres**
(the `scale=1000` default in the exporters), which is what slicers and CAM tools
expect. Note `a` carries units of 1/length, so it is applied in metres before
the coordinates are scaled.

## Adding another sculpture

Copy the `scripts/wave_parabola/` folder and change three things in its
`sculpture.py`:

1. the profile curve (`curve_for_x`) — any `z = f(y)`, e.g. `parabola`, a sine
   wave, a spline;
2. how it varies along x (the parameter sweep);
3. the panel/pitch/coarseness constants.

Everything downstream — slicing, meshing, STL/SVG/DXF export — is reused
unchanged.
