"""Build ``docs/``: the whole of ai-art.jmcc.nz, from what is committed.

    uv run python -m website

Pages:
    /            project picker (templates/picker.html), live previews of each project
    /showroom/   the 3-D showroom (sculpture.showroom.build_site, page_dir="showroom")
    /arena/      the art arena, one tab per config (templates/arena.html + arena/results/)

The showroom's heavy files stay at the site root (assets/, bundle.js, icons/), so a
rebuild does not churn them.  One manifest and one service worker cover the whole site:
pages and JSON are network-first (updates show at once, cache when offline), everything
else cache-first.  The worker also retires the old showroom-only worker, whose
cache-first copy of ``/`` would otherwise keep returning visitors on the old page.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DOCS = os.path.join(REPO, "docs")
TEMPLATES = os.path.join(HERE, "templates")
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from sculpture.showroom import GOATCOUNTER_URL, _analytics_head, build_site  # noqa: E402

ARENA_CONFIGS = os.path.join(REPO, "arena", "configs")
ARENA_RESULTS = os.path.join(REPO, "arena", "results")

VIEW_SIZE = 1600             # pixels a side of the copy shown in the gallery
ON_REQUEST: set = set()      # full-size originals: served, but not precached by the service worker

ICON_HOME = ('<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">'
             '<rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/>'
             '<rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/></svg>')
TABS = [("projects", "", "Projects"), ("showroom", "showroom/", "Showroom"), ("arena", "arena/", "Art arena")]

# The showroom page has its own stylesheet, so its tab strip carries literal values.
FLOAT_NAV_CSS = """
@font-face { font-family: "Space Grotesk"; src: url("../fonts/space-grotesk-latin.woff2") format("woff2");
  font-weight: 300 700; font-display: swap; }
.jm-nav { position: fixed; top: 16px; right: max(16px, env(safe-area-inset-right, 0px)); z-index: 25;
  display: inline-flex; gap: 2px; padding: 4px; border-radius: 999px; background: rgba(24, 22, 17, 0.86);
  border: 1px solid rgba(236, 229, 214, 0.14); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
  font: 500 13px/1 "Space Grotesk", system-ui, sans-serif; letter-spacing: 0.01em; }
.jm-tab { display: inline-flex; align-items: center; gap: 7px; color: #cfc6b4; text-decoration: none;
  padding: 9px 14px; border-radius: 999px; transition: background .2s, color .2s; white-space: nowrap; }
.jm-tab svg { width: 13px; height: 13px; flex: none; }
.jm-tab:hover { color: #ece5d6; background: rgba(236, 229, 214, 0.08); }
.jm-tab[aria-current="page"] { color: #16140f; background: #d9a441; }
.jm-tab:focus-visible { outline: 2px solid #d9a441; outline-offset: 2px; }
@media (max-width: 680px) { .jm-tab:not([data-key="projects"]) { display: none; } }
"""


def nav(active: str, base: str, floating: bool = False) -> str:
    links = []
    for key, path, label in TABS:
        href = (base + path) or "./"
        cur = ' aria-current="page"' if key == active else ""
        icon = ICON_HOME if key == "projects" else ""
        links.append(f'<a class="jm-tab" data-key="{key}" href="{href}"{cur}>{icon}{label}</a>')
    html = f'<nav class="jm-nav" aria-label="Projects">{"".join(links)}</nav>'
    return f"<style>{FLOAT_NAV_CSS}</style>\n{html}\n" if floating else html


def write(rel: str, data: bytes | str, files: dict) -> None:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    path = os.path.join(DOCS, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw)
    files[rel] = raw


def shared_css(base: str) -> str:
    with open(os.path.join(TEMPLATES, "shared.css"), encoding="utf-8") as f:
        return f.read().replace("__BASE__", base)


# ------------------------------------------------------------------ showroom
def build_showroom(files: dict) -> dict:
    with open(os.path.join(HERE, "showroom.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    icons_before = {n: open(p, "rb").read() for n, p in
                    ((os.path.basename(p), p) for p in glob.glob(os.path.join(DOCS, "icons", "*.png")))}
    with tempfile.TemporaryDirectory() as tmp:
        layout_path = None
        if cfg.get("layout") is not None:
            layout_path = os.path.join(tmp, "layout.json")
            with open(layout_path, "w", encoding="utf-8") as f:
                json.dump(cfg["layout"], f)
        # Sources are read fully before being written back, so building in place is safe.
        sources = {m["name"]: open(os.path.join(DOCS, m["glb"]), "rb").read() for m in cfg["models"]}
        glbs = []
        for name, data in sources.items():
            p = os.path.join(tmp, f"{name}.glb")
            with open(p, "wb") as f:
                f.write(data)
            glbs.append(f"{name}={p}")
        splat = os.path.join(tmp, "room.sog")
        shutil.copyfile(os.path.join(DOCS, cfg["splat"]), splat)
        out = build_site(splat, glbs, DOCS, title=cfg["title"], layout_path=layout_path,
                         goatcounter=GOATCOUNTER_URL, page_dir="showroom",
                         nav_html=nav("showroom", "../", floating=True), pwa=False)
    _keep_identical_icons(icons_before, out)
    files.update(out)
    return cfg


def _keep_identical_icons(before: dict, files: dict) -> None:
    """build_site re-encodes the icons; keep the committed bytes when the pixels match."""
    from PIL import Image, ImageChops

    for name, old in before.items():
        rel = f"icons/{name}"
        new = files.get(rel)
        if new is None or new == old:
            continue
        a, b = Image.open(io.BytesIO(old)).convert("RGBA"), Image.open(io.BytesIO(new)).convert("RGBA")
        if a.size == b.size and ImageChops.difference(a, b).getbbox() is None:
            write(rel, old, files)


# -------------------------------------------------------------------- picker
def golden_spiral_layers() -> list:
    from sculpture.nest import read_dxf_outlines

    layers = []
    for path in sorted(glob.glob(os.path.join(REPO, "bench", "fixtures", "golden_spiral", "*.dxf"))):
        x = int(re.search(r"_x(\d+)mm", path).group(1))
        for pts, *_ in read_dxf_outlines(path)[:1]:
            step = max(1, len(pts) // 72)
            layers.append({"x": x, "p": [[round(a), round(b)] for a, b in pts[::step]]})
    return layers


def arena_runs() -> list:
    runs = []
    for path in sorted(glob.glob(os.path.join(ARENA_RESULTS, "*", "run.json"))):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        E = d["entries"]
        if d.get("slim"):       # hundreds of entries: the card replays the finalists' matches only
            keep = {x for m in d["matches"] if m["phase"] == "finals" for x in (m["a"], m["b"])}
            play = [m for m in d["matches"] if m["phase"] == "finals" or (m["a"] in keep and m["b"] in keep)]
        else:
            keep, play = set(E), d["matches"]
        runs.append({
            "config": d["config"], "label": d["label"], "iteration": d["iteration"],
            "titles": {k: v["proposal"]["title"] for k, v in E.items() if k in keep},
            "gen0": [k for k, v in E.items() if k in keep and (v["generation"] == 0 or d.get("slim"))],
            "timeline": [[m["a"], m["b"], m["winner"], m["elo_after"][m["a"]], m["elo_after"][m["b"]],
                          m["phase"]] for m in play],
            "verdicts": sum(len(m["verdicts"]) for m in d["matches"]),
            "ideas": sum(1 for v in E.values() if v["generation"] == 0),
        })
    return sorted(runs, key=lambda r: -r["iteration"])      # the card replays the newest first


def arena_thumbs(files: dict) -> list:
    """Small copies of the built winners, for the picker card's backdrop."""
    from PIL import Image

    out = []
    tops = []
    for path in glob.glob(os.path.join(ARENA_RESULTS, "*", "run.json")):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        tops.append((-d["iteration"], os.path.basename(os.path.dirname(path)), d["top"]))
    for _, name, top in sorted(tops):       # newest tournament first
        for eid in top:
            art = os.path.join(ARENA_RESULTS, name, eid, "art.webp")
            if os.path.exists(art):
                img = Image.open(art).convert("RGB").resize((480, 480), Image.LANCZOS)
                buf = io.BytesIO()
                img.save(buf, "WEBP", quality=72, method=6)
                rel = f"media/arena-{name}-{eid}.webp"
                write(rel, buf.getvalue(), files)
                out.append(rel)
    return out


def build_picker(files: dict, showroom_cfg: dict) -> None:
    layers = golden_spiral_layers()
    runs = arena_runs()
    data = {"showroom": {"layers": layers}, "arena": {"configs": runs, "art": arena_thumbs(files)}}
    n_configs = len([f for f in os.listdir(ARENA_CONFIGS) if f.endswith(".json")])
    chips_s = [f"{len(showroom_cfg['models'])} sculptures", f"{len(layers)} panels each", "walk · rearrange"]
    if runs:
        chips_a = [f"{sum(r['ideas'] for r in runs)} ideas", f"{sum(r['verdicts'] for r in runs)} verdicts",
                   f"{n_configs} iterations"]
    else:
        chips_a = ["Elo tournament", "blind judging", f"{n_configs} iterations"]
    li = lambda xs: "".join(f"<li>{x}</li>" for x in xs)  # noqa: E731
    with open(os.path.join(TEMPLATES, "picker.html"), encoding="utf-8") as f:
        page = f.read()
    page = (page.replace("__SHARED_CSS__", shared_css(""))
                .replace("__ANALYTICS_HEAD__", _analytics_head(GOATCOUNTER_URL))
                .replace("__NAV__", nav("projects", ""))
                .replace("__SHOWROOM_CHIPS__", li(chips_s))
                .replace("__ARENA_CHIPS__", li(chips_a))
                .replace("__SITE_DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
    write("index.html", page, files)


def build_media(files: dict) -> None:
    from PIL import Image

    src = os.path.join(REPO, "media", "screenshots", "showroom-01.jpg")
    img = Image.open(src).convert("RGB")
    img.thumbnail((1280, 1280), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=62, method=6)
    write("media/showroom-backdrop.webp", buf.getvalue(), files)


def build_fonts(files: dict) -> None:
    for path in glob.glob(os.path.join(HERE, "fonts", "*")):
        with open(path, "rb") as f:
            write(f"fonts/{os.path.basename(path)}", f.read(), files)


# --------------------------------------------------------------------- arena
def _built(name: str, eid: str, files: dict) -> dict | None:
    """A built piece from arena/results/<config>/<id>/ (art.webp + artist.json + steps/), copied into docs."""
    src = os.path.join(ARENA_RESULTS, name, eid)
    art = os.path.join(src, "art.webp")
    if not os.path.exists(art):
        return None
    from PIL import Image

    base = f"media/{name}/{eid}"
    with open(art, "rb") as f:
        raw = f.read()
    write(f"arena/{base}/art.webp", raw, files)
    img = Image.open(io.BytesIO(raw))
    info: dict = {"image": f"{base}/art.webp", "full": f"{base}/art.webp", "size": img.width}
    if img.width > VIEW_SIZE:       # the wall shows a smaller copy; the original loads on request
        buf = io.BytesIO()
        img.convert("RGB").resize((VIEW_SIZE, VIEW_SIZE), Image.LANCZOS).save(buf, "WEBP", quality=86, method=6)
        write(f"arena/{base}/view.webp", buf.getvalue(), files)
        info["image"] = f"{base}/view.webp"
        ON_REQUEST.add(f"arena/{base}/art.webp")
    code = os.path.join(src, "art.py")
    if os.path.exists(code):
        with open(code, "rb") as f:
            write(f"arena/{base}/art.py", f.read(), files)
        info["code"] = f"{base}/art.py"
    meta_path = os.path.join(src, "artist.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        for k in ("title", "about", "about_by", "statement", "summary", "iterations", "render_seconds"):
            if meta.get(k) not in (None, ""):
                info[k] = meta[k]
        steps = []
        for st in meta.get("steps") or []:
            sp = os.path.join(src, st.get("file", ""))
            if st.get("file") and os.path.exists(sp):
                with open(sp, "rb") as f:
                    write(f"arena/{base}/{st['file']}", f.read(), files)
                steps.append({"image": f"{base}/{st['file']}", "caption": st.get("caption", "")})
        info["steps"] = steps
    facts = os.path.join(src, "facts.json")     # topic and evidence, corrected at source after the tournament
    if os.path.exists(facts):
        with open(facts, encoding="utf-8") as f:
            info.update({k: v for k, v in json.load(f).items() if k in ("topic", "evidence")})
    return info


def _page_data(d: dict) -> dict:
    """What the storyboard needs of a large run: text for the winners' story, numbers for the rest."""
    if not d.get("slim"):
        return d
    from arena.publish import notable

    close, _ = notable(d)
    entries = {k: {**e, "history": [], "proposal": e["proposal"] if k in d["top"] else
                   {f: e["proposal"][f] for f in ("title", "topic") if f in e["proposal"]},
                   "changes": e.get("changes", "") if k in close else ""} for k, e in d["entries"].items()}
    # Verdict texts: the finals, and each winner's last matches before them. For the rest, who met whom.
    last: dict = {}
    for i, m in enumerate(d["matches"]):
        if m["phase"] != "finals":
            for x in (m["a"], m["b"]):
                if x in d["top"]:
                    last.setdefault(x, []).append(i)
    told = {i for xs in last.values() for i in xs[-8:]}
    matches = [m if m["phase"] == "finals" or i in told else
               {**{k: m[k] for k in ("phase", "a", "b", "score_a", "winner", "elo_after")},
                "verdicts": [{} for _ in m["verdicts"]]} for i, m in enumerate(d["matches"])]
    return {**d, "entries": entries, "matches": matches}


def _lineage(d: dict, e: dict) -> str:
    if not e.get("parent"):
        return "Proposed in the first brainstorm"
    E = d["entries"]
    s = f"Bred from \u201c{E[e['parent']]['proposal']['title']}\u201d ({e['strategy']}"
    if e.get("rival"):
        s += f", with \u201c{E[e['rival']]['proposal']['title']}\u201d"
    return s + ")"


def build_arena(files: dict) -> None:
    sys.path.insert(0, REPO)
    from arena.settings import ArenaConfig  # noqa: E402

    index, gallery = [], []
    for path in sorted(glob.glob(os.path.join(ARENA_CONFIGS, "*.json"))):
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path, encoding="utf-8") as f:
            cfg = ArenaConfig.model_validate(json.load(f))
        result = os.path.join(ARENA_RESULTS, name, "run.json")
        available = os.path.exists(result)
        index.append({"config": name, "label": cfg.label, "iteration": cfg.iteration, "summary": cfg.summary,
                      "available": available})
        if not available:
            continue
        with open(result, encoding="utf-8") as f:
            d = json.load(f)
        for eid, e in d["entries"].items():
            built = _built(name, eid, files)
            if built:
                e["built"] = built
        for rank, eid in enumerate(d["top"], 1):
            e, b = d["entries"][eid], d["entries"][eid].get("built") or {}
            p = e["proposal"]
            about, by = b.get("about"), b.get("about_by") or "artist"
            if not about and p.get("about"):
                about, by = p["about"], "proposal"
            if not about:
                about, by = p["concept"], "proposal"
            gallery.append({
                "config": name, "label": cfg.label, "iteration": cfg.iteration, "rank": rank, "id": eid,
                "title": b.get("title") or p["title"], "proposal_title": p["title"],
                "about": about, "about_by": by, "topic": b.get("topic") or p.get("topic", ""),
                "statement": b.get("statement", ""), "summary": b.get("summary", ""),
                "concept": p["concept"], "technique": p["technique"], "evidence": b.get("evidence") or p.get("evidence", ""),
                "image": b.get("image"), "full": b.get("full"), "size": b.get("size"), "code": b.get("code"),
                "elo": e["elo"], "record": f"{e['wins']}\u2013{e['losses']}" + (f"\u2013{e['draws']}" if e["draws"] else ""),
                "lineage": _lineage(d, e),
                "iterations": b.get("iterations"), "render_seconds": b.get("render_seconds"),
            })
            thumb = f"media/arena-{name}-{eid}.webp"
            index[-1].setdefault("top", []).append({"id": eid, "rank": rank, "title": b.get("title") or p["title"],
                                                    "thumb": thumb if thumb in files else None})
        write(f"arena/data/{name}.json", json.dumps(_page_data(d), separators=(",", ":")), files)
    index.sort(key=lambda c: -c["iteration"])          # most recent tournament first
    gallery.sort(key=lambda g: (-g["iteration"], g["rank"]))
    with open(os.path.join(TEMPLATES, "arena.html"), encoding="utf-8") as f:
        page = f.read()
    data = {"configs": index, "gallery": gallery}
    page = (page.replace("__SHARED_CSS__", shared_css("../"))
                .replace("__ANALYTICS_HEAD__", _analytics_head(GOATCOUNTER_URL))
                .replace("__NAV__", nav("arena", "../"))
                .replace("__ARENA_INDEX__", json.dumps(data).replace("</", "<\\/")))
    write("arena/index.html", page, files)


# ----------------------------------------------------------------------- PWA
def build_pwa(files: dict) -> None:
    icons = sorted(n for n in files if n.startswith("icons/"))
    manifest = {
        "name": "AI art · jmcc.nz", "short_name": "AI art",
        "description": "Equation-defined plywood sculptures in a walkable room, and an AI art tournament.",
        "start_url": "./", "scope": "./", "display": "standalone",
        "background_color": "#16140f", "theme_color": "#16140f",
        "icons": [{"src": n, "sizes": f"{s}x{s}", "type": "image/png", "purpose": p}
                  for n in icons for s in [int(re.search(r"(\d+)", n).group(1))] for p in ("any", "maskable")],
    }
    write("manifest.webmanifest", json.dumps(manifest, indent=1), files)
    pages = {"index.html": "./", "showroom/index.html": "showroom/", "arena/index.html": "arena/"}
    precache = sorted(pages.get(k, k) for k in files if k not in ON_REQUEST)
    version = hashlib.sha256(b"".join(hashlib.sha256(files[k]).digest() for k in sorted(files))).hexdigest()[:10]
    sw = f"""// ai-art.jmcc.nz service worker (built by `python -m website`; do not edit)
const CACHE = 'site-{version}';
const PRECACHE = {json.dumps(precache)};
self.addEventListener('install', (e) => {{
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(PRECACHE)).then(() => self.skipWaiting()));
}});
self.addEventListener('activate', (e) => {{
  e.waitUntil((async () => {{
    // Drop older caches (incl. the retired showroom-* worker's) and take over quietly.
    // Never navigate or reload open pages: an update must not interrupt anyone.
    const keys = await caches.keys();
    await Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)));
    await self.clients.claim();
  }})());
}});
self.addEventListener('fetch', (e) => {{
  const req = e.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;  // analytics and other hosts: straight to the network
  const fresh = req.mode === 'navigate' || url.pathname.endsWith('/') ||
                /\\.(html|json|webmanifest)$/.test(url.pathname);
  if (fresh) {{
    e.respondWith(fetch(req).then((res) => {{
      if (res.ok) {{ const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }}
      return res;
    }}).catch(() => caches.match(req, {{ ignoreSearch: true }})));
  }} else {{
    e.respondWith(caches.match(req, {{ ignoreSearch: true }}).then((r) => r || fetch(req)));
  }}
}});
"""
    with open(os.path.join(DOCS, "sw.js"), "w", encoding="utf-8") as f:
        f.write(sw)
    total = sum(len(v) for k, v in files.items() if k not in ON_REQUEST)
    print(f"site: {len(files) + 1} files, {total / 1e6:.1f} MB precached, cache site-{version}")


def main() -> int:
    files: dict = {}
    showroom_cfg = build_showroom(files)
    build_fonts(files)
    build_media(files)
    build_picker(files, showroom_cfg)
    build_arena(files)
    build_pwa(files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
