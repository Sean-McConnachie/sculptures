"""sculpture — a small toolkit for equation-defined, layer-built sculptures.

Pipeline
--------
1. Define a profile curve ``z = f(y)`` that varies along the stacking axis x.
2. :func:`build_layers` slices it into plywood panels (pitch / thickness).
3. :func:`build_mesh` extrudes the panels into a watertight triangle mesh.
4. :func:`write_binary_stl` exports the 3-D view/print; :func:`write_layer_outlines`
   exports per-layer SVG/DXF cut files for CNC.

The core (steps 1-4) is pure standard library.  :mod:`sculpture.preview` adds
an optional matplotlib view.
"""
from __future__ import annotations

from .progress import get_logger, set_quiet, track
from .config import (
    DesignConfig,
    config_name,
    load_config,
    output_dir,
    resolve_config,
    save_config,
    write_config_template,
)
from .profiles import Curve, interp_param, lerp, parabola
from .geometry import (
    Point,
    closed_profile,
    ear_clip,
    profile_clearance,
    profile_is_simple,
    sample_curve,
)
from .layers import Layer, build_layers, build_layers_from_outlines
from .mesh import TriangleMesh, Triangle, Vertex, build_mesh, extrude_layer
from .exporters import (
    M_TO_MM,
    write_binary_stl,
    write_dxf_layer,
    write_layer_outlines,
    write_svg_layer,
)
from .materials import Material, available_materials, load_material
from .gltf import GlbPrimitive, sculpture_primitives, write_glb, write_sculpture_glb
from .nest import (
    NestResult,
    Part,
    Placement,
    Sheet,
    nest_directory,
    nest_parts,
    parse_length,
    write_nest_output,
    write_sheet_dxf,
)

__all__ = [
    "get_logger",
    "set_quiet",
    "track",
    "DesignConfig",
    "config_name",
    "load_config",
    "output_dir",
    "resolve_config",
    "save_config",
    "write_config_template",
    "Curve",
    "interp_param",
    "lerp",
    "parabola",
    "Point",
    "closed_profile",
    "ear_clip",
    "profile_clearance",
    "profile_is_simple",
    "sample_curve",
    "Layer",
    "build_layers",
    "build_layers_from_outlines",
    "TriangleMesh",
    "Triangle",
    "Vertex",
    "build_mesh",
    "extrude_layer",
    "Material",
    "available_materials",
    "load_material",
    "GlbPrimitive",
    "sculpture_primitives",
    "write_glb",
    "write_sculpture_glb",
    "M_TO_MM",
    "write_binary_stl",
    "write_dxf_layer",
    "write_layer_outlines",
    "write_svg_layer",
    "NestResult",
    "Part",
    "Placement",
    "Sheet",
    "nest_directory",
    "nest_parts",
    "parse_length",
    "write_nest_output",
    "write_sheet_dxf",
]
