# sculptures

At the start of July 2026, I started building a bird wing inspired by
[Bunjil](https://www.eness.com/permanent/bunjil).

<p><img src="media/bird_wing.jpg" alt="The bird wing, built by hand" width="420"></p>

This was done largely by hand, using a jigsaw and a 3D printer for the upper
tube. With my awe for mathematics and a technical skillset, I thought the next
logical step would be to design in software, then use a CNC router to cut each
plywood piece.

[**Walk through the showroom →**](https://sculptures.jmcc.nz/)

[![Three golden-spiral studies placed in a scanned room](media/screenshots/showroom-01.jpg)](https://sculptures.jmcc.nz/)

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
textures/             material library (plywood face/edge, aluminium, …)
bench/                nesting benchmark: fixtures + results.csv
docs/                 the showroom site served at sculptures.jmcc.nz (generated)
media/                images used by this README (photos, screenshots, nested sheets)
freecad/              early FreeCAD drafts
output/               generated STL / SVG / DXF / PNG (created on run, not committed)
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

**Live viewer (installable PWA):** <https://sculptures.jmcc.nz/>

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

# or a multi-file installable PWA site (this repo's docs/ = https://sculptures.jmcc.nz):
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --site docs \
    --layout placements.json --title "Golden spiral studies"
```

The `--site` build counts visits with a self-hosted, cookie-free
[GoatCounter](https://www.goatcounter.com) at `stats.jmcc.nz`: page views, plus
events for selecting a sculpture, exporting a layout and installing the app.
Add `--no-analytics` to leave it out. The single-file build makes no network
requests.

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
