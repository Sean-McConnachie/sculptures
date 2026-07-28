# textures/ — the material library

One folder per material.  A material is `material.json` plus (optionally) the
texture images it references.  Anything that exports or displays a model looks
materials up **by folder name** via `sculpture.materials.load_material("plywood_face")`,
so adding a new material (say, for the aluminium bars) is just:

```
textures/aluminium_bar/
    material.json
    basecolor.jpg      # optional — a plain base_color works too
```

## material.json schema

```jsonc
{
  "description": "human note, ignored by code",
  "base_color": [1.0, 1.0, 1.0],   // linear RGB multiplier (on top of the texture)
  "metallic": 0.0,                 // 0 = dielectric, 1 = metal
  "roughness": 0.85,               // 0 = mirror, 1 = matte
  "texture": "basecolor.jpg",      // optional, relative to this folder
  "tile_u_m": 0.4,                 // physical size (metres) of one texture repeat, u axis
  "tile_v_m": 0.4,                 // same for v; null = "fit one repeat to the part"
                                   //   (used by panel walls: one repeat spans the
                                   //    panel thickness, so ply laminations line up)
  "double_sided": false
}
```

How UV axes land on a part is decided by the exporter, not the material
(`sculpture/gltf.py`): panel **caps** get planar (y, z) UVs; panel **walls** get
u = distance along the outline, v = through the panel thickness.

## Regenerating the images

The committed images are procedural — repaint them (or tweak colours/ply counts)
with:

```bash
uv run python textures/generate_textures.py
```

All patterns are built from periodic noise, so every texture tiles seamlessly.

## Current materials

- `plywood_face` — birch face veneer (panel caps)
- `plywood_edge` — laminated ply edge grain, 13 plies per repeat (panel walls)
- `aluminium` — brushed aluminium (for the upcoming bars)
