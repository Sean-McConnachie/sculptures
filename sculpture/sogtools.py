"""SOG (gaussian-splat) utilities: decimate a room scan to a byte budget.

SOG stores one texel per splat across a set of same-sized lossless WebP images
(means split into hi/lo bytes, quats, scales, colour), with quantisation
codebooks in ``meta.json``.  That layout makes *subsampling* cheap and safe:
pick a subset of splat indices and repack their encoded texels into smaller
textures — codebooks, bounds and semantics stay untouched, so there is no
re-quantisation loss.  Because `splat-transform` writes splats in Morton
(spatial) order, a fixed-stride subset is spatially uniform: the scene gets
lighter everywhere rather than developing holes.

Used to shrink showroom scenes to fit embed/hosting size limits (the full-
quality scan remains the default for local viewing).

Needs numpy + Pillow (already present via matplotlib).

    uv run python -m sculpture.sogtools subsample \
        --src scans/room/meta.json --out scans/room_small --target 600000
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from typing import List

from .progress import get_logger

log = get_logger(__name__)

# meta.json component keys whose textures hold one texel per splat
PER_SPLAT = [("means", (0, 1)), ("scales", (0,)), ("quats", (0,)), ("sh0", (0,))]
# shN: files[0] = centroids (per-cluster, copied verbatim), files[1] = per-splat labels
SHN_LABELS_INDEX = 1


def subsample_sog(src_meta: str, out_dir: str, target: int,
                  scale_boost: float = 0.0) -> str:
    """Write a decimated copy of a SOG scene to ``out_dir``.  Returns its meta path.

    ``scale_boost`` is a linear factor applied to every splat's size to close the
    coverage holes decimation opens (fewer splats -> each must span more surface).
    ``0`` = automatic: ``sqrt(count / kept)``, which keeps total splat area
    roughly constant.  ``1`` disables the compensation.  Implemented by shifting
    the shared log-space scales codebook in ``meta.json`` — no texel changes.
    """
    import numpy as np
    from PIL import Image

    if os.path.isdir(src_meta):
        src_meta = os.path.join(src_meta, "meta.json")
    folder = os.path.dirname(os.path.abspath(src_meta))
    with open(src_meta, encoding="utf-8") as f:
        meta = json.load(f)

    count = int(meta["count"])
    if target >= count:
        raise ValueError(f"target {target} >= splat count {count}; nothing to do")
    # evenly-spaced stride over the Morton-ordered splats
    idx = np.unique((np.arange(target, dtype=np.float64) * count / target).astype(np.int64))
    n = len(idx)
    width = 1024
    height = math.ceil(n / width)
    log.info("Subsampling SOG: %d -> %d splats (%.0f%%), %dx%d textures",
             count, n, 100.0 * n / count, width, height)

    os.makedirs(out_dir, exist_ok=True)

    per_splat_files: List[str] = []
    for key, positions in PER_SPLAT:
        files = meta[key]["files"]
        per_splat_files += [files[p] for p in positions]
    if meta.get("shN"):
        per_splat_files.append(meta["shN"]["files"][SHN_LABELS_INDEX])
        centroids = meta["shN"]["files"][0]
        shutil.copyfile(os.path.join(folder, centroids), os.path.join(out_dir, centroids))

    for fn in per_splat_files:
        img = Image.open(os.path.join(folder, fn)).convert("RGBA")
        data = np.asarray(img).reshape(-1, 4)[:count]
        out = np.zeros((width * height, 4), dtype=np.uint8)
        out[:n] = data[idx]
        Image.fromarray(out.reshape(height, width, 4), "RGBA").save(
            os.path.join(out_dir, fn), "WEBP", lossless=True, quality=100, method=6)
        log.info("  %s: %.2f MB -> %.2f MB", fn,
                 os.path.getsize(os.path.join(folder, fn)) / 1e6,
                 os.path.getsize(os.path.join(out_dir, fn)) / 1e6)

    meta["count"] = n
    if scale_boost != 1.0:
        boost = scale_boost if scale_boost > 0 else math.sqrt(count / n)
        codebook = meta.get("scales", {}).get("codebook")
        if codebook:
            meta["scales"]["codebook"] = [v + math.log(boost) for v in codebook]
            log.info("Scale compensation: x%.2f on all splats", boost)
        else:
            log.warning("No scales codebook in meta.json; cannot scale-compensate")
    out_meta = os.path.join(out_dir, "meta.json")
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, separators=(",", ":"))
    total = sum(os.path.getsize(os.path.join(out_dir, p)) for p in os.listdir(out_dir))
    log.info("Subsampled scene: %s (%.1f MB total)", out_dir, total / 1e6)
    return out_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="SOG gaussian-splat utilities.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subsample", help="decimate a scene to ~target splats")
    s.add_argument("--src", required=True, help="source meta.json (or its directory)")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--target", type=int, required=True, help="approximate splat count to keep")
    s.add_argument("--scale-boost", type=float, default=0.0,
                   help="linear splat-size factor to close decimation holes "
                        "(0 = auto sqrt(count/kept), 1 = off)")
    args = parser.parse_args()

    if args.cmd == "subsample":
        subsample_sog(args.src, args.out, args.target, scale_boost=args.scale_boost)


if __name__ == "__main__":
    main()
