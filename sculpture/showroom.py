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
import hashlib
import html
import io
import json
import math
import os
import zipfile
from typing import List, Optional, Tuple

from .progress import get_logger

log = get_logger(__name__)

VIEWER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer")

SOG_KEYS = ("means", "scales", "quats", "sh0", "shN")

# Self-hosted GoatCounter (no cookies, no IPs stored).  Only the PWA site
# (``build_site``) counts; the single-file showroom stays zero-network.  One
# dashboard serves several apps, so page paths are prefixed with the host and
# event paths with the app name.  GoatCounter skips localhost by itself.
GOATCOUNTER_URL = "https://stats.jmcc.nz"
GOATCOUNTER_APP = "sculptures"


def _analytics_head(goatcounter: str) -> str:
    """GoatCounter page-view snippet for ``<head>``."""
    return (
        "<script>\n"
        "  window.goatcounter = { path: function (p) { return location.host + p } }\n"
        "</script>\n"
        f'<script data-goatcounter="{goatcounter}/count" async '
        f'src="{goatcounter}/count.js"></script>\n'
    )


def _analytics_events(app: str) -> str:
    """GoatCounter events, wired from outside the bundle (end of ``<body>``).

    Meaningful actions only, fixed low-cardinality names, no personal data:
    the first sculpture selected per visit (list button or click in the room —
    both mark its ``#object-list`` button active), a layout export (copy or
    download), and a PWA install.
    """
    return (
        "<script>\n"
        "(function () {\n"
        "  function ev(name, title) {\n"
        "    var gc = window.goatcounter;\n"
        f"    if (gc && gc.count) gc.count({{ path: '{app}/' + name, title: title, event: true }});\n"
        "  }\n"
        "  var list = document.getElementById('object-list');\n"
        "  if (list && window.MutationObserver) new MutationObserver(function (_, obs) {\n"
        "    if (!list.querySelector('button.active:not(.room-btn)')) return;\n"
        "    ev('select-sculpture', 'Select sculpture');\n"
        "    obs.disconnect();\n"
        "  }).observe(list, { subtree: true, attributes: true, attributeFilter: ['class'] });\n"
        "  document.addEventListener('click', function (e) {\n"
        "    if (e.target.closest && e.target.closest('#btn-copy, #btn-download'))\n"
        "      ev('export-layout', 'Export layout');\n"
        "  });\n"
        "  window.addEventListener('appinstalled', function () { ev('install-app', 'Install app'); });\n"
        "})();\n"
        "</script>\n"
    )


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


def _write_icons(out_dir: str) -> List[str]:
    """Paint the PWA icons (golden spiral on charcoal).  Needs Pillow."""
    from PIL import Image, ImageDraw

    names = []
    size = 512
    img = Image.new("RGBA", (size, size), (22, 20, 15, 255))
    draw = ImageDraw.Draw(img)
    cx = cy = size / 2
    # archimedean spiral, drawn as a fading golden stroke
    points = []
    turns = 3.2
    for i in range(400):
        t = i / 399
        theta = t * turns * 2 * math.pi
        r = 8 + t * (size * 0.36)
        points.append((cx + r * math.cos(theta), cy + r * math.sin(theta)))
    for i in range(len(points) - 1):
        w = 6 + int(18 * (i / len(points)))
        draw.line([points[i], points[i + 1]], fill=(217, 164, 65, 255), width=w)
    for s in (512, 192):
        icon = img if s == 512 else img.resize((s, s), Image.LANCZOS)
        name = f"icon-{s}.png"
        icon.save(os.path.join(out_dir, name))
        names.append(name)
    return names


def build_site(
    splat_path: str,
    glb_paths: List[str],
    out_dir: str,
    title: str = "Sculpture showroom",
    layout_path: Optional[str] = None,
    goatcounter: Optional[str] = GOATCOUNTER_URL,
    page_dir: str = "",
    nav_html: str = "",
    pwa: bool = True,
) -> dict:
    """Build a multi-file installable PWA site (for GitHub Pages or any static host).

    Unlike the single-file build, assets are served as real files: no base64
    inflation, individually cacheable, and precached by a service worker so the
    installed app works offline.  ``goatcounter`` is the GoatCounter base URL
    that counts visits (``None`` builds the site without analytics).

    ``page_dir`` puts the viewer page in a subfolder (``showroom`` ->
    ``showroom/index.html``) while assets, bundle and icons stay at the site
    root; ``nav_html`` is inserted at the top of ``<body>``; ``pwa=False`` leaves
    the manifest and service worker to the caller (the multi-project site in
    ``website/`` writes one for the whole site).  Returns the files written, as
    site-relative path -> bytes.
    """
    page_dir = page_dir.strip("/")
    base = "../" * (page_dir.count("/") + 1) if page_dir else ""
    template_path = os.path.join(VIEWER_DIR, "template.html")
    bundle_path = os.path.join(VIEWER_DIR, "bundle.js")
    if not os.path.isfile(bundle_path):
        raise FileNotFoundError(
            f"{bundle_path} missing — build it once with sculpture/viewer/build.sh (needs node)"
        )
    with open(template_path, encoding="utf-8") as f:
        page = f.read()

    assets_dir = os.path.join(out_dir, "assets")
    icons_dir = os.path.join(out_dir, "icons")
    os.makedirs(assets_dir, exist_ok=True)
    os.makedirs(icons_dir, exist_ok=True)

    files: dict = {}          # site-relative path -> bytes (for the SW precache hash)

    sog = pack_sog(splat_path)
    with open(os.path.join(assets_dir, "room.sog"), "wb") as f:
        f.write(sog)
    files["assets/room.sog"] = sog

    models = []
    for name, path in _model_names(glb_paths):
        with open(path, "rb") as f:
            data = f.read()
        fn = f"assets/{name}.glb"
        with open(os.path.join(out_dir, fn), "wb") as f:
            f.write(data)
        files[fn] = data
        models.append({"name": name, "url": base + fn})
        log.info("Site asset %s: %.1f MB", fn, len(data) / 1e6)

    layout = None
    if layout_path:
        with open(layout_path, encoding="utf-8") as f:
            layout = json.load(f)

    with open(bundle_path, "rb") as f:
        bundle = f.read()
    with open(os.path.join(out_dir, "bundle.js"), "wb") as f:
        f.write(bundle)
    files["bundle.js"] = bundle

    data = {"title": title, "splat_url": base + "assets/room.sog", "models": models,
            "layout": layout}
    data_js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("__SHOWROOM_TITLE__", html.escape(title))
    page = page.replace("__SHOWROOM_DATA__", data_js)
    page = page.replace("<script>__SHOWROOM_BUNDLE__</script>",
                        f'<script src="{base}bundle.js"></script>\n'
                        "<script>if ('serviceWorker' in navigator) "
                        f"navigator.serviceWorker.register('{base}sw.js');</script>")

    head_extra = body_extra = ""
    if goatcounter:
        head_extra = _analytics_head(goatcounter.rstrip("/"))
        body_extra = _analytics_events(GOATCOUNTER_APP)

    index = (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="theme-color" content="#16140f">\n'
        f'<link rel="manifest" href="{base}manifest.webmanifest">\n'
        f'<link rel="icon" href="{base}icons/icon-192.png">\n'
        f'<link rel="apple-touch-icon" href="{base}icons/icon-192.png">\n'
        f"{head_extra}"
        f"<title>{html.escape(title)}</title>\n</head>\n<body>\n{nav_html}{page}\n{body_extra}"
        "</body>\n</html>\n"
    )
    index_rel = f"{page_dir}/index.html" if page_dir else "index.html"
    os.makedirs(os.path.dirname(os.path.join(out_dir, index_rel)), exist_ok=True)
    with open(os.path.join(out_dir, index_rel), "w", encoding="utf-8") as f:
        f.write(index)
    files[index_rel] = index.encode("utf-8")

    try:
        icon_names = _write_icons(icons_dir)
        for n in icon_names:
            with open(os.path.join(icons_dir, n), "rb") as f:
                files[f"icons/{n}"] = f.read()
    except ImportError:
        log.warning("Pillow unavailable — site built without icons")
        icon_names = []
    if not pwa:
        log.info("Showroom page built: %s (manifest + service worker left to the caller)",
                 os.path.join(out_dir, index_rel))
        return files

    manifest = {
        "name": title,
        "short_name": "Showroom",
        "description": "Interactive 3-D sculpture showroom — place the pieces in a "
                       "scanned room.",
        "start_url": ".",
        "scope": ".",
        "display": "standalone",
        "background_color": "#16140f",
        "theme_color": "#16140f",
        "icons": [
            {"src": f"icons/icon-{s}.png", "sizes": f"{s}x{s}", "type": "image/png",
             "purpose": purpose}
            for s in (192, 512) if f"icon-{s}.png" in icon_names
            for purpose in ("any", "maskable")
        ],
    }
    manifest_bytes = json.dumps(manifest, indent=1).encode("utf-8")
    with open(os.path.join(out_dir, "manifest.webmanifest"), "wb") as f:
        f.write(manifest_bytes)
    files["manifest.webmanifest"] = manifest_bytes

    version = hashlib.sha256(
        b"".join(hashlib.sha256(files[k]).digest() for k in sorted(files))
    ).hexdigest()[:10]
    precache = ["."] + sorted(files)
    sw = (
        f"const CACHE = 'showroom-{version}';\n"
        f"const ASSETS = {json.dumps(precache)};\n"
        "self.addEventListener('install', (e) => {\n"
        "    e.waitUntil(caches.open(CACHE).then((c) => c.addAll(ASSETS))\n"
        "        .then(() => self.skipWaiting()));\n"
        "});\n"
        "self.addEventListener('activate', (e) => {\n"
        "    e.waitUntil(caches.keys().then((keys) => Promise.all(\n"
        "        keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))\n"
        "    )).then(() => self.clients.claim()));\n"
        "});\n"
        "self.addEventListener('fetch', (e) => {\n"
        "    // same-origin GETs only: analytics and other hosts go straight to the network\n"
        "    if (e.request.method !== 'GET' ||\n"
        "        new URL(e.request.url).origin !== self.location.origin) return;\n"
        "    e.respondWith(caches.match(e.request, { ignoreSearch: true })\n"
        "        .then((r) => r || fetch(e.request)));\n"
        "});\n"
    )
    with open(os.path.join(out_dir, "sw.js"), "w", encoding="utf-8") as f:
        f.write(sw)

    total = sum(len(v) for v in files.values())
    log.info("PWA site built: %s (%.1f MB across %d files, cache v%s)",
             out_dir, total / 1e6, len(files) + 1, version)
    return files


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
    parser.add_argument("--site", default=None, metavar="DIR",
                        help="instead of one HTML file, build a multi-file installable "
                             "PWA site into DIR (index.html + assets + manifest + "
                             "service worker) — for GitHub Pages / any static host")
    parser.add_argument("--no-analytics", action="store_true",
                        help=f"--site only: leave out the GoatCounter snippet "
                             f"({GOATCOUNTER_URL}) that counts visits and a few events")
    parser.add_argument("-o", "--out", default=os.path.join("output", "showroom", "showroom.html"))
    args = parser.parse_args()

    if args.site:
        build_site(
            splat_path=args.splat,
            glb_paths=args.glb,
            out_dir=args.site,
            title=args.title,
            layout_path=args.layout,
            goatcounter=None if args.no_analytics else GOATCOUNTER_URL,
        )
        print(f"PWA site: {args.site}/  (serve the folder, or point GitHub Pages at it)")
        return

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
