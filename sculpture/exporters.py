"""File exporters: binary STL (3-D view / print) and per-layer SVG + DXF (CNC).

Geometry is stored in metres; exporters take a ``scale`` that converts to the
output unit.  The default ``scale=1000.0`` writes millimetres, which is what
almost every slicer, CAM tool and CNC controller expects.
"""
from __future__ import annotations

import math
import os
import struct
from typing import List, Sequence, Tuple

from .layers import Layer
from .mesh import TriangleMesh, Triangle, Vertex
from .progress import get_logger, track

log = get_logger(__name__)

M_TO_MM = 1000.0


# --------------------------------------------------------------------------- #
# STL
# --------------------------------------------------------------------------- #

def _normal(a: Vertex, b: Vertex, c: Vertex) -> Vertex:
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    length = math.sqrt(nx * nx + ny * ny + nz * nz)
    if length == 0.0:
        return (0.0, 0.0, 0.0)
    return (nx / length, ny / length, nz / length)


def write_binary_stl(mesh: TriangleMesh, path: str, scale: float = M_TO_MM) -> str:
    """Write ``mesh`` to a binary STL file (units = metres * ``scale``)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    log.info("Writing STL: %d triangles -> %s", len(mesh.triangles), path)
    with open(path, "wb") as f:
        f.write(b"\0" * 80)                                   # header
        f.write(struct.pack("<I", len(mesh.triangles)))       # triangle count
        for (a, b, c) in track(mesh.triangles, "Writing STL", total=len(mesh.triangles)):
            a = (a[0] * scale, a[1] * scale, a[2] * scale)
            b = (b[0] * scale, b[1] * scale, b[2] * scale)
            c = (c[0] * scale, c[1] * scale, c[2] * scale)
            nx, ny, nz = _normal(a, b, c)
            f.write(struct.pack(
                "<12fH",
                nx, ny, nz,
                a[0], a[1], a[2],
                b[0], b[1], b[2],
                c[0], c[1], c[2],
                0,
            ))
    return path


# --------------------------------------------------------------------------- #
# Per-layer 2-D exports (the CNC cut outlines)
# --------------------------------------------------------------------------- #

def _layer_filename(layer: Layer, ext: str, scale: float) -> str:
    x_mm = int(round(layer.x_center * scale))
    return f"layer_{layer.index:03d}_x{x_mm:04d}mm.{ext}"


def _bounds_2d(points: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    ys = [p[0] for p in points]
    zs = [p[1] for p in points]
    return min(ys), min(zs), max(ys), max(zs)


def write_svg_layer(
    layer: Layer,
    path: str,
    scale: float = M_TO_MM,
    margin_mm: float = 10.0,
    stroke_mm: float = 0.2,
) -> str:
    """Write one layer's cut outline as a real-scale SVG (units = mm).

    ``z`` is flipped so the part appears upright (SVG's y-axis points down).
    The path is stroked, unfilled — a cut contour, not a filled shape.
    """
    pts_mm = [(y * scale, z * scale) for (y, z) in layer.profile]
    y0, z0, y1, z1 = _bounds_2d(pts_mm)
    w = (y1 - y0) + 2 * margin_mm
    h = (z1 - z0) + 2 * margin_mm

    def place(pt: Tuple[float, float]) -> Tuple[float, float]:
        y, z = pt
        return (y - y0 + margin_mm, (z1 - z) + margin_mm)   # flip z -> up

    d_parts: List[str] = []
    for i, p in enumerate(pts_mm):
        x, yy = place(p)
        d_parts.append(f"{'M' if i == 0 else 'L'} {x:.4f} {yy:.4f}")
    d_parts.append("Z")
    d = " ".join(d_parts)

    a_val = layer.meta.get("a")
    meta_comment = (
        f"<!-- layer {layer.index}  x_center={layer.x_center * scale:.2f}mm"
        + (f"  a={a_val:.4f}" if a_val is not None else "")
        + " -->"
    )

    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{w:.3f}mm" height="{h:.3f}mm" '
        f'viewBox="0 0 {w:.3f} {h:.3f}">\n'
        f"  {meta_comment}\n"
        f'  <path d="{d}" fill="none" stroke="black" '
        f'stroke-width="{stroke_mm}"/>\n'
        f"</svg>\n"
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(svg)
    return path


def write_dxf_layer(layer: Layer, path: str, scale: float = M_TO_MM) -> str:
    """Write one layer's outline as a minimal DXF (closed LWPOLYLINE, mm).

    DXF R12-style output that most CAM packages import directly.  ``z`` is
    flipped to match the SVG orientation.
    """
    pts_mm = [(y * scale, z * scale) for (y, z) in layer.profile]
    _, _, _, z1 = _bounds_2d(pts_mm)

    lines: List[str] = [
        "0", "SECTION", "2", "ENTITIES",
        "0", "LWPOLYLINE",
        "8", "0",                       # layer name
        "90", str(len(pts_mm)),         # vertex count
        "70", "1",                      # closed
    ]
    for (y, z) in pts_mm:
        lines += ["10", f"{y:.4f}", "20", f"{z1 - z:.4f}"]   # flip z -> up
    lines += ["0", "ENDSEC", "0", "EOF"]

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def write_layer_outlines(
    layers: List[Layer],
    outdir: str,
    scale: float = M_TO_MM,
    svg: bool = True,
    dxf: bool = True,
) -> List[str]:
    """Write SVG and/or DXF cut outlines for every layer.  Returns file paths."""
    os.makedirs(outdir, exist_ok=True)
    kinds = ", ".join(k for k, on in (("SVG", svg), ("DXF", dxf)) if on) or "no"
    log.info("Writing %s cut outlines for %d panels -> %s/", kinds, len(layers), outdir)
    written: List[str] = []
    for layer in track(layers, "Writing cut outlines", total=len(layers)):
        if svg:
            p = os.path.join(outdir, _layer_filename(layer, "svg", scale))
            written.append(write_svg_layer(layer, p, scale))
        if dxf:
            p = os.path.join(outdir, _layer_filename(layer, "dxf", scale))
            written.append(write_dxf_layer(layer, p, scale))
    return written
