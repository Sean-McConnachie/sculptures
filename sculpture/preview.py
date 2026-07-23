"""Optional 3-D preview via matplotlib.

Kept separate and lazily imported so the core library has zero third-party
dependencies.  For interactive inspection an STL viewer (see README) is faster
and smoother than matplotlib; this exists for a quick PNG or a look without
leaving Python.
"""
from __future__ import annotations

from typing import Optional

from .mesh import TriangleMesh
from .progress import get_logger

log = get_logger(__name__)

M_TO_MM = 1000.0


def preview_mesh(
    mesh: TriangleMesh,
    png_path: Optional[str] = None,
    show: bool = False,
    scale: float = M_TO_MM,
    elev: float = 22.0,
    azim: float = -60.0,
) -> Optional[str]:
    """Render ``mesh`` as shaded triangles; save a PNG and/or show a window.

    Returns the PNG path if one was written.  Raises a helpful error if
    matplotlib is not installed.
    """
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for preview_mesh; install it with "
            "`pip install matplotlib`, or view the exported STL instead."
        ) from exc

    log.info("Rendering matplotlib preview (%d triangles)", len(mesh.triangles))
    faces = [
        [(vx * scale, vy * scale, vz * scale) for (vx, vy, vz) in tri]
        for tri in mesh.triangles
    ]

    fig = plt.figure(figsize=(11, 6))
    ax = fig.add_subplot(111, projection="3d")
    coll = Poly3DCollection(faces, edgecolor=(0, 0, 0, 0.12), linewidths=0.2)
    coll.set_facecolor((0.82, 0.71, 0.55))   # plywood-ish
    ax.add_collection3d(coll)

    (minx, miny, minz), (maxx, maxy, maxz) = mesh.bounds()
    minx, miny, minz = minx * scale, miny * scale, minz * scale
    maxx, maxy, maxz = maxx * scale, maxy * scale, maxz * scale
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_zlim(minz, maxz)
    ax.set_box_aspect((maxx - minx, maxy - miny, maxz - minz))
    ax.set_xlabel("x (mm)  [stacking]")
    ax.set_ylabel("y (mm)")
    ax.set_zlabel("z (mm)")
    ax.view_init(elev=elev, azim=azim)

    out: Optional[str] = None
    if png_path:
        fig.savefig(png_path, dpi=130, bbox_inches="tight")
        out = png_path
    if show:
        plt.show()
    else:
        plt.close(fig)
    return out
