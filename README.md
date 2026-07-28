# sculptures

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
  progress.py         indicatif-style progress bars + shared rich logger
  preview.py          optional matplotlib PNG / interactive view
scripts/
  wave_parabola.py    the first sculpture (see below)
output/               generated STL / SVG / DXF / PNG (created on run)
```

The pipeline, in four calls:

```python
layers = build_layers(...)          # 1. slice the profile into panels
mesh   = build_mesh(layers)         # 2. extrude to a triangle mesh
write_binary_stl(mesh, "out.stl")   # 3a. 3-D view / print
write_layer_outlines(layers, "layers/")  # 3b. CNC cut files (SVG + DXF)
```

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
python scripts/wave_parabola.py                 # default coarseness (q=60)
python scripts/wave_parabola.py --q 200         # finer / slower
python scripts/wave_parabola.py --q 24 --preview   # coarse + PNG preview
python scripts/wave_parabola.py --show          # interactive 3-D window
```

`--q` is the **coarseness knob**: samples along the curve per layer. Higher =
finer detail and smoother STL, lower = faster generation. Defaults generate in
well under a second.

Outputs land in `output/wave_parabola/`:
- `wave_parabola.stl`
- `layers/layer_000_x0009mm.svg` … one SVG + DXF per panel (real-scale, mm)
- `wave_parabola.png` (only with `--preview`)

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

## Showroom — the sculptures in a real room

An interactive 3-D viewer that places the sculpture GLBs inside a gaussian-splat
scan of a real room, so a client can walk the space and rearrange the pieces
(move / rotate / scale gizmos, absolute transform fields, layout export).

**Live viewer (installable PWA):** <https://sean-mcconnachie.github.io/sculptures/>

| | |
|---|---|
| ![showroom](docs/screenshots/showroom-01.jpg) | ![showroom](docs/screenshots/showroom-02.jpg) |
| ![showroom](docs/screenshots/showroom-03.jpg) | ![showroom](docs/screenshots/showroom-04.jpg) |
| ![showroom](docs/screenshots/showroom-05.jpg) | ![showroom](docs/screenshots/showroom-06.jpg) |
| ![showroom](docs/screenshots/showroom-07.jpg) | |

Build it yourself (room scans in SOG format, e.g. from
[SuperSplat](https://superspl.at)):

```bash
# one self-contained HTML file (works from file://, email, anywhere):
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --glb b.glb -o showroom.html

# or a multi-file installable PWA site (this repo's docs/ = the GitHub Page):
uv run python -m sculpture.showroom --splat scan/ --glb a.glb --site docs \
    --layout placements.json --title "Golden spiral studies"
```

## Viewing in VS Code

- **STL**: install a mesh-viewer extension such as *"3D Viewer for VSCode"*
  (`slevesque.vscode-3d-viewer`), then open `output/wave_parabola/wave_parabola.stl`.
- **PNG**: run with `--preview` and open the `.png` directly.
- **SVG**: open a `layers/*.svg` — VS Code previews SVG natively (each is drawn
  at true millimetre scale for the router).

## Units

Geometry is computed in **metres** internally and exported in **millimetres**
(the `scale=1000` default in the exporters), which is what slicers and CAM tools
expect. Note `a` carries units of 1/length, so it is applied in metres before
the coordinates are scaled.

## Adding another sculpture

Copy `scripts/wave_parabola.py` and change three things:

1. the profile curve (`curve_for_x`) — any `z = f(y)`, e.g. `parabola`, a sine
   wave, a spline;
2. how it varies along x (the parameter sweep);
3. the panel/pitch/coarseness constants.

Everything downstream — slicing, meshing, STL/SVG/DXF export — is reused
unchanged.
