"""Showroom: package sculpture GLBs + a gaussian-splat room scan into ONE html file.

The output is a fully self-contained interactive viewer (PlayCanvas engine,
splat renderer, placement gizmos, layout export — see ``sculpture/viewer/``):
every asset is embedded base64 and loaded from memory, so the file needs **zero
network access** and survives strict Content-Security-Policy hosts, ``file://``
double-clicks, and email attachments alike.  Hand the file (or a hosted link to
it) to a client and they can walk the room and drag the sculptures around.

Room scans come in as **SOG** — the WebP-based gaussian-splat format produced by
SuperSplat / `splat-transform` (a ``meta.json`` + a handful of ``.webp`` files,
or the same zipped into a single ``.sog``).  Sculptures come in as GLBs from
:mod:`sculpture.gltf` (``--glb`` on a generation script).

Usage::

    uv run python -m sculpture.showroom \
        --splat scans/livingroom/meta.json \
        --glb output/golden_spiral/sculpture/rotate180_reflect/golden_spiral.glb \
        --glb output/golden_spiral/sculpture/perp_same/golden_spiral.glb \
        --title "Golden spiral studies" \
        -o output/showroom/showroom.html

``--layout placements.json`` bakes a saved arrangement (the JSON the viewer's
"Copy layout" button produces) in as the starting layout.  ``--fragment`` emits
page-content-only HTML (no doctype/html/body shell) for hosts that wrap pages
themselves.

The viewer bundle (``sculpture/viewer/bundle.js``) is committed; rebuilding it
needs node (``sculpture/viewer/build.sh``) but *using* it does not.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import zipfile
from typing import List, Optional, Tuple

from .progress import get_logger

log = get_logger(__name__)

VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")

SOG_KEYS = ("means", "scales", "quats", "sh0", "shN")


def pack_sog(splat_path: str) -> bytes:
    """Return the room scan as a single .sog zip (the engine unzips in-memory).

    Accepts a ``.sog`` file (passed through), a SOG ``meta.json``, or a directory
    containing one.  WebP payloads are already compressed, so entries are stored,
    not deflated.
    """
    if os.path.isdir(splat_path):
        splat_path = os.path.join(splat_path, "meta.json")
    if not os.path.isfile(splat_path):
        raise FileNotFoundError(f"splat scene not found: {splat_path}")

    if splat_path.lower().endswith(".sog"):
        with open(splat_path, "rb") as f:
            return f.read()

    if not splat_path.lower().endswith(".json"):
        raise ValueError(
            f"unsupported splat input {splat_path!r} — expected a .sog bundle, a SOG "
            f"meta.json, or a directory containing meta.json (convert .ply scenes with "
            f"the `splat-transform` npm tool)"
        )

    folder = os.path.dirname(os.path.abspath(splat_path))
    with open(splat_path, encoding="utf-8") as f:
        meta = json.load(f)
    files = [fn for key in SOG_KEYS for fn in (meta.get(key) or {}).get("files", [])]
    if not files:
        raise ValueError(f"{splat_path} does not look like SOG metadata (no component files)")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(splat_path, "meta.json")
        for fn in files:
            src = os.path.join(folder, fn)
            if not os.path.isfile(src):
                raise FileNotFoundError(f"SOG component missing: {src}")
            z.write(src, fn)
    log.info("Packed SOG scene: %d splats, %d files, %.1f MB",
             meta.get("count", 0), len(files) + 1, buf.tell() / 1e6)
    return buf.getvalue()


def _model_names(glb_paths: List[str]) -> List[Tuple[str, str]]:
    """Resolve display names: NAME=path wins; else file stem; parent dir on collision."""
    entries = []
    for spec in glb_paths:
        if "=" in spec and not os.path.exists(spec):
            name, path = spec.split("=", 1)
            entries.append([name, path])
        else:
            entries.append([None, spec])
    stems = [os.path.splitext(os.path.basename(p))[0] for _, p in entries]
    for i, entry in enumerate(entries):
        if entry[0] is None:
            entry[0] = (
                os.path.basename(os.path.dirname(os.path.abspath(entry[1])))
                if stems.count(stems[i]) > 1 else stems[i]
            )
    seen: dict = {}
    for entry in entries:
        n = seen.get(entry[0], 0)
        seen[entry[0]] = n + 1
        if n:
            entry[0] = f"{entry[0]}_{n + 1}"
    return [(name, path) for name, path in entries]


def build_showroom(
    splat_path: str,
    glb_paths: List[str],
    out_path: str,
    title: str = "Sculpture showroom",
    layout_path: Optional[str] = None,
    fragment: bool = False,
) -> str:
    """Assemble the single-file viewer.  Returns ``out_path``."""
    template_path = os.path.join(VIEWER_DIR, "template.html")
    bundle_path = os.path.join(VIEWER_DIR, "bundle.js")
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(
            f"{bundle_path} missing — build it once with sculpture/viewer/build.sh (needs node)"
        )
    with open(template_path, encoding="utf-8") as f:
        page = f.read()
    with open(bundle_path, encoding="utf-8") as f:
        bundle = f.read()
    if "</script" in bundle.lower():
        raise ValueError("viewer bundle contains '</script' and cannot be inlined")

    sog = pack_sog(splat_path)

    models = []
    for name, path in _model_names(glb_paths):
        with open(path, "rb") as f:
            data = f.read()
        log.info("Embedding %s: %s (%.1f MB)", name, path, len(data) / 1e6)
        models.append({"name": name, "b64": base64.b64encode(data).decode("ascii")})

    layout = None
    if layout_path:
        with open(layout_path, encoding="utf-8") as f:
            layout = json.load(f)

    data = {
        "title": title,
        "splat_b64": base64.b64encode(sog).decode("ascii"),
        "models": models,
        "layout": layout,
    }
    data_js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    page = page.replace("__SHOWROOM_TITLE__", html.escape(title))
    page = page.replace("__SHOWROOM_DATA__", data_js)
    page = page.replace("__SHOWROOM_BUNDLE__", bundle)

    if not fragment:
        page = (
            '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{html.escape(title)}</title>\n</head>\n<body>\n{page}\n</body>\n</html>\n"
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(page)
    log.info("Showroom written: %s (%.1f MB, %d model(s))",
             out_path, os.path.getsize(out_path) / 1e6, len(models))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Package sculpture GLBs + a gaussian-splat room scan into one "
                    "self-contained interactive HTML viewer.")
    parser.add_argument("--splat", required=True,
                        help="room scan: .sog bundle, SOG meta.json, or a directory with one")
    parser.add_argument("--glb", action="append", required=True, metavar="[NAME=]PATH",
                        help="sculpture GLB to place (repeatable); optional NAME= display name")
    parser.add_argument("--title", default="Sculpture showroom")
    parser.add_argument("--layout", default=None,
                        help="placements.json exported from the viewer, baked in as start layout")
    parser.add_argument("--fragment", action="store_true",
                        help="emit page-content HTML without the <!doctype>/<html>/<body> shell")
    parser.add_argument("-o", "--out", default=os.path.join("output", "showroom", "showroom.html"))
    args = parser.parse_args()

    path = build_showroom(
        splat_path=args.splat,
        glb_paths=args.glb,
        out_path=args.out,
        title=args.title,
        layout_path=args.layout,
        fragment=args.fragment,
    )
    size = os.path.getsize(path) / 1e6
    print(f"showroom: {path}  ({size:.1f} MB)")
    print("open it directly in a browser, or host/share the single file")


if __name__ == "__main__":
    main()
