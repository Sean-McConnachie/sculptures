"""GLB (glTF 2.0 binary) exporter — the textured-viewing counterpart to the STL.

STL has no UVs or materials, so anything that needs to *look* like plywood goes
through here instead.  The exporter works from :class:`~sculpture.layers.Layer`
objects (not the flat ``TriangleMesh``) because that is where the part semantics
live: every panel becomes **two glTF primitives** —

* the **caps** (front + back CNC faces), textured with the face-veneer material,
  planar-UV-mapped in the (y, z) plane;
* the **walls** (the extruded sides), textured with the edge-grain material,
  UV-mapped u = distance along the outline, v = through the panel thickness
  (so with ``tile_v_m: null`` one texture repeat spans the thickness and the
  ply laminations line up exactly).

All caps share one primitive and all walls another, each indexed (uint32) with
smooth wall normals — far smaller than the faceted STL.  Geometry stays in
**metres** (the glTF convention) and is baked from the library's z-up, x-stacked
frame into glTF's Y-up frame, with the origin at the centre of the footprint on
the floor — so a viewer can drop the model straight onto a floor plane.

Pure stdlib.  Texture images are embedded as-is (JPEG/PNG bytes) in the GLB.
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
from array import array
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .geometry import ear_clip
from .layers import Layer
from .materials import Material, load_material
from .progress import get_logger, track

log = get_logger(__name__)

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942
_F32, _U16, _U32 = 5126, 5123, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963
_REPEAT, _LINEAR, _LINEAR_MIPMAP_LINEAR = 10497, 9729, 9987


@dataclass
class GlbPrimitive:
    """One draw call: indexed triangles in the sculpture frame (x stack, z up, metres)."""

    material: Material
    positions: array = field(default_factory=lambda: array("f"))  # flat xyz
    normals: array = field(default_factory=lambda: array("f"))    # flat xyz
    uvs: array = field(default_factory=lambda: array("f"))        # flat uv
    indices: array = field(default_factory=lambda: array("I"))

    @property
    def vertex_count(self) -> int:
        return len(self.positions) // 3


# --------------------------------------------------------------------------- #
# Layers -> primitives
# --------------------------------------------------------------------------- #

def _wall_vertex_normals(profile: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Smooth outward (y, z) normal per outline vertex (CCW outline => right side out)."""
    n = len(profile)
    edge_normals: List[Tuple[float, float]] = []
    for i in range(n):
        y0, z0 = profile[i]
        y1, z1 = profile[(i + 1) % n]
        dy, dz = y1 - y0, z1 - z0
        length = math.hypot(dy, dz)
        edge_normals.append((dz / length, -dy / length) if length > 0 else (0.0, 0.0))
    out: List[Tuple[float, float]] = []
    for i in range(n):
        ay, az = edge_normals[i - 1]
        by, bz = edge_normals[i]
        sy, sz = ay + by, az + bz
        length = math.hypot(sy, sz)
        out.append((sy / length, sz / length) if length > 0 else edge_normals[i])
    return out


def sculpture_primitives(
    layers: List[Layer],
    face_material: Material,
    edge_material: Material,
) -> List[GlbPrimitive]:
    """Merge all panel caps into one textured primitive and all walls into another."""
    caps = GlbPrimitive(material=face_material)
    walls = GlbPrimitive(material=edge_material)

    cap_tu = face_material.tile_u_m
    cap_tv = face_material.tile_v_m or face_material.tile_u_m
    wall_tu = edge_material.tile_u_m

    for layer in track(layers, "Building GLB primitives", total=len(layers)):
        prof = layer.profile
        n = len(prof)
        x0, x1 = layer.x_lo, layer.x_hi

        # ---- caps: front ring (x0, normal -x) + back ring (x1, normal +x) ----
        base = caps.vertex_count
        for x, nx in ((x0, -1.0), (x1, 1.0)):
            for (y, z) in prof:
                caps.positions.extend((x, y, z))
                caps.normals.extend((nx, 0.0, 0.0))
                caps.uvs.extend((y / cap_tu, z / cap_tv))
        for (i, j, k) in ear_clip(prof):
            caps.indices.extend((base + i, base + k, base + j))          # front, reversed
            caps.indices.extend((base + n + i, base + n + j, base + n + k))  # back

        # ---- walls: ring of n+1 (seam vertex duplicated for the UV wrap) ----
        vnorms = _wall_vertex_normals(prof)
        if edge_material.tile_v_m is None:
            v_front, v_back = 0.0, 1.0                       # one repeat per thickness
        else:
            v_front, v_back = x0 / edge_material.tile_v_m, x1 / edge_material.tile_v_m
        base = walls.vertex_count
        u = 0.0
        for i in range(n + 1):
            y, z = prof[i % n]
            ny, nz = vnorms[i % n]
            if i > 0:
                py, pz = prof[(i - 1) % n]
                u += math.hypot(y - py, z - pz)
            walls.positions.extend((x0, y, z, x1, y, z))
            walls.normals.extend((0.0, ny, nz, 0.0, ny, nz))
            walls.uvs.extend((u / wall_tu, v_front, u / wall_tu, v_back))
        for i in range(n):
            f0, b0 = base + 2 * i, base + 2 * i + 1
            f1, b1 = base + 2 * (i + 1), base + 2 * (i + 1) + 1
            walls.indices.extend((f0, f1, b1, f0, b1, b0))
    return [caps, walls]


# --------------------------------------------------------------------------- #
# GLB writing
# --------------------------------------------------------------------------- #

def _to_gltf_frame(primitives: List[GlbPrimitive], recenter: bool) -> None:
    """Bake sculpture frame (x stack, z up) -> glTF (Y up): (x, y, z) -> (x, z, -y).

    With ``recenter`` the origin lands at the centre of the footprint at floor
    level (min z).  A proper rotation, so triangle winding is preserved.
    """
    if recenter:
        xs = [p for prim in primitives for p in prim.positions[0::3]]
        ys = [p for prim in primitives for p in prim.positions[1::3]]
        zs = [p for prim in primitives for p in prim.positions[2::3]]
        cx = (min(xs) + max(xs)) / 2.0
        cy = (min(ys) + max(ys)) / 2.0
        z0 = min(zs)
    else:
        cx = cy = z0 = 0.0
    for prim in primitives:
        pos, nrm = prim.positions, prim.normals
        for i in range(0, len(pos), 3):
            x, y, z = pos[i], pos[i + 1], pos[i + 2]
            pos[i], pos[i + 1], pos[i + 2] = x - cx, z - z0, cy - y
            nx, ny, nz = nrm[i], nrm[i + 1], nrm[i + 2]
            nrm[i], nrm[i + 1], nrm[i + 2] = nx, nz, -ny


def write_glb(
    primitives: List[GlbPrimitive],
    path: str,
    name: str = "sculpture",
    recenter: bool = True,
) -> str:
    """Write primitives to a binary glTF.  Returns ``path``."""
    if sys.byteorder != "little":
        raise RuntimeError("GLB export requires a little-endian host")
    for prim in primitives:
        nv = prim.vertex_count
        if len(prim.normals) != 3 * nv or len(prim.uvs) != 2 * nv:
            raise ValueError("primitive attribute counts disagree")

    _to_gltf_frame(primitives, recenter)

    binbuf = bytearray()
    buffer_views: List[dict] = []
    accessors: List[dict] = []

    def add_view(data: bytes, target: Optional[int]) -> int:
        while len(binbuf) % 4:
            binbuf.append(0)
        view = {"buffer": 0, "byteOffset": len(binbuf), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        binbuf.extend(data)
        buffer_views.append(view)
        return len(buffer_views) - 1

    def add_accessor(arr: array, comp_type: int, kind: str, target: int,
                     minmax: bool = False) -> int:
        size = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[kind]
        acc = {
            "bufferView": add_view(arr.tobytes(), target),
            "componentType": comp_type,
            "count": len(arr) // size,
            "type": kind,
        }
        if minmax:
            acc["min"] = [min(arr[i::size]) for i in range(size)]
            acc["max"] = [max(arr[i::size]) for i in range(size)]
        accessors.append(acc)
        return len(accessors) - 1

    # materials / textures, deduped by material name
    materials_json: List[dict] = []
    textures_json: List[dict] = []
    images_json: List[dict] = []
    samplers_json: List[dict] = []
    mat_index: Dict[str, int] = {}

    def add_material(mat: Material) -> int:
        if mat.name in mat_index:
            return mat_index[mat.name]
        pbr: dict = {
            "baseColorFactor": list(mat.base_color),
            "metallicFactor": mat.metallic,
            "roughnessFactor": mat.roughness,
        }
        tex_bytes = mat.texture_bytes()
        if tex_bytes is not None:
            if not samplers_json:
                samplers_json.append({
                    "wrapS": _REPEAT, "wrapT": _REPEAT,
                    "magFilter": _LINEAR, "minFilter": _LINEAR_MIPMAP_LINEAR,
                })
            images_json.append({
                "bufferView": add_view(tex_bytes, None),
                "mimeType": mat.texture_mime,
                "name": mat.name,
            })
            textures_json.append({"sampler": 0, "source": len(images_json) - 1})
            pbr["baseColorTexture"] = {"index": len(textures_json) - 1}
        entry = {"name": mat.name, "pbrMetallicRoughness": pbr}
        if mat.double_sided:
            entry["doubleSided"] = True
        materials_json.append(entry)
        mat_index[mat.name] = len(materials_json) - 1
        return mat_index[mat.name]

    prims_json = []
    total_tris = 0
    for prim in primitives:
        prims_json.append({
            "attributes": {
                "POSITION": add_accessor(prim.positions, _F32, "VEC3", _ARRAY_BUFFER, True),
                "NORMAL": add_accessor(prim.normals, _F32, "VEC3", _ARRAY_BUFFER),
                "TEXCOORD_0": add_accessor(prim.uvs, _F32, "VEC2", _ARRAY_BUFFER),
            },
            "indices": (
                add_accessor(array("H", prim.indices), _U16, "SCALAR", _ELEMENT_ARRAY_BUFFER)
                if prim.vertex_count <= 0xFFFF
                else add_accessor(prim.indices, _U32, "SCALAR", _ELEMENT_ARRAY_BUFFER)
            ),
            "material": add_material(prim.material),
            "mode": 4,
        })
        total_tris += len(prim.indices) // 3

    while len(binbuf) % 4:
        binbuf.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "sculpture.gltf"},
        "buffers": [{"byteLength": len(binbuf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": materials_json,
        "meshes": [{"name": name, "primitives": prims_json}],
        "nodes": [{"mesh": 0, "name": name}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if samplers_json:
        gltf["samplers"] = samplers_json
    if textures_json:
        gltf["textures"] = textures_json
        gltf["images"] = images_json

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)

    total = 12 + 8 + len(json_bytes) + 8 + len(binbuf)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", _GLB_MAGIC, 2, total))
        f.write(struct.pack("<II", len(json_bytes), _CHUNK_JSON))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(binbuf), _CHUNK_BIN))
        f.write(bytes(binbuf))

    nv = sum(p.vertex_count for p in primitives)
    log.info("GLB written: %s (%d verts, %d tris, %.1f MB)",
             path, nv, total_tris, total / 1e6)
    return path


def write_sculpture_glb(
    layers: List[Layer],
    path: str,
    face_material: str = "plywood_face",
    edge_material: str = "plywood_edge",
    textures_dir: Optional[str] = None,
    name: str = "sculpture",
) -> str:
    """The one-call path: layers -> textured GLB with face/edge plywood materials."""
    face = load_material(face_material, textures_dir)
    edge = load_material(edge_material, textures_dir)
    prims = sculpture_primitives(layers, face, edge)
    return write_glb(prims, path, name=name)
