"""Turn layers into a 3-D triangle mesh by extruding each panel along x.

Every layer becomes a closed prism: a front cap, a back cap and a wall for each
edge of its 2-D outline.  Triangle winding is kept consistent so that STL
normals point outward.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

from .geometry import ear_clip
from .layers import Layer
from .progress import get_logger, track

log = get_logger(__name__)

Vertex = Tuple[float, float, float]      # (x, y, z) in metres
Triangle = Tuple[Vertex, Vertex, Vertex]


@dataclass
class TriangleMesh:
    triangles: List[Triangle] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.triangles)

    def extend(self, tris: List[Triangle]) -> None:
        self.triangles.extend(tris)

    def bounds(self) -> Tuple[Vertex, Vertex]:
        """Axis-aligned bounding box as ``(min_xyz, max_xyz)``."""
        xs = [v[0] for t in self.triangles for v in t]
        ys = [v[1] for t in self.triangles for v in t]
        zs = [v[2] for t in self.triangles for v in t]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def extrude_layer(layer: Layer) -> List[Triangle]:
    """Extrude one layer's outline from ``x_lo`` to ``x_hi`` into a closed prism.

    The 2-D outline is CCW in the (y, z) plane, so:

    * the **back** cap (at ``x_hi``) keeps that order -> normal points +x,
    * the **front** cap (at ``x_lo``) is reversed        -> normal points -x,
    * each **wall** is wound so its normal points away from the solid.
    """
    prof = layer.profile
    n = len(prof)
    x0, x1 = layer.x_lo, layer.x_hi

    front: List[Vertex] = [(x0, y, z) for (y, z) in prof]
    back: List[Vertex] = [(x1, y, z) for (y, z) in prof]

    tris: List[Triangle] = []

    caps = ear_clip(prof)
    for (i, j, k) in caps:
        tris.append((back[i], back[j], back[k]))        # +x face
        tris.append((front[i], front[k], front[j]))     # -x face (reversed)

    for i in range(n):
        j = (i + 1) % n
        # Wall of edge prof[i]->prof[j]; winding chosen for an outward normal.
        tris.append((front[i], front[j], back[j]))
        tris.append((front[i], back[j], back[i]))

    return tris


def build_mesh(layers: List[Layer]) -> TriangleMesh:
    log.info("Extruding %d panels into a triangle mesh", len(layers))
    mesh = TriangleMesh()
    for layer in track(layers, "Extruding panels", total=len(layers)):
        mesh.extend(extrude_layer(layer))
    log.info("Mesh built: %d triangles across %d panels", len(mesh), len(layers))
    return mesh
