"""The material library: one folder per material under ``textures/``.

A material is ``textures/<name>/material.json`` plus the texture images it
references (see ``textures/README.md`` for the schema).  Exporters and viewers
look materials up **by name**, so applying a different look to a model — or to
one part of a model (panel caps vs walls, an aluminium bar) — is just naming a
different folder.

Pure stdlib; the images themselves are only ever passed through as bytes.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .progress import get_logger

log = get_logger(__name__)

# Repo-root textures/ is the default library location.
DEFAULT_TEXTURES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "textures"
)

_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


@dataclass
class Material:
    """PBR metallic-roughness material, glTF-shaped."""

    name: str
    base_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.9
    texture_path: Optional[str] = None   # absolute path to the basecolor image
    tile_u_m: float = 0.4                # metres per texture repeat along u
    tile_v_m: Optional[float] = 0.4      # None = fit one repeat to the part
    double_sided: bool = False

    def texture_bytes(self) -> Optional[bytes]:
        if not self.texture_path:
            return None
        with open(self.texture_path, "rb") as f:
            return f.read()

    @property
    def texture_mime(self) -> Optional[str]:
        if not self.texture_path:
            return None
        ext = os.path.splitext(self.texture_path)[1].lower()
        mime = _MIME.get(ext)
        if mime is None:
            raise ValueError(f"unsupported texture format {ext!r} in material {self.name!r}")
        return mime


def load_material(name: str, textures_dir: Optional[str] = None) -> Material:
    """Load ``<textures_dir>/<name>/material.json`` into a :class:`Material`."""
    root = textures_dir or DEFAULT_TEXTURES_DIR
    folder = os.path.join(root, name)
    path = os.path.join(folder, "material.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"no material {name!r}: {path} not found "
            f"(available: {', '.join(available_materials(root)) or 'none'})"
        )
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    known = {"description", "base_color", "metallic", "roughness", "texture",
             "tile_u_m", "tile_v_m", "double_sided"}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"material {name!r}: unknown keys {sorted(unknown)}")

    rgb = data.get("base_color", [1.0, 1.0, 1.0])
    rgba = tuple(rgb) + (1.0,) if len(rgb) == 3 else tuple(rgb)

    texture_path = None
    if data.get("texture"):
        texture_path = os.path.join(folder, data["texture"])
        if not os.path.isfile(texture_path):
            raise FileNotFoundError(
                f"material {name!r} references missing texture {texture_path} "
                f"(run `uv run python textures/generate_textures.py`?)"
            )

    return Material(
        name=name,
        base_color=rgba,
        metallic=float(data.get("metallic", 0.0)),
        roughness=float(data.get("roughness", 0.9)),
        texture_path=texture_path,
        tile_u_m=float(data.get("tile_u_m", 0.4)),
        tile_v_m=None if data.get("tile_v_m", 0.4) is None else float(data.get("tile_v_m")),
        double_sided=bool(data.get("double_sided", False)),
    )


def available_materials(textures_dir: Optional[str] = None) -> List[str]:
    root = textures_dir or DEFAULT_TEXTURES_DIR
    if not os.path.isdir(root):
        return []
    return sorted(
        d for d in os.listdir(root)
        if os.path.isfile(os.path.join(root, d, "material.json"))
    )
