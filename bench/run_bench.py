#!/usr/bin/env python3
"""Benchmark battery for sculpture.nest — appends one CSV row per config.

Run after every algorithm change with a label describing it::

    uv run python bench/run_bench.py --label "tier1-disc-dilation"

Results accumulate in ``bench/results.csv`` (git-tracked) so packing quality
and runtime are comparable across revisions.  Fixtures live in
``bench/fixtures/`` and are committed; nothing is written to disk by the
packing runs themselves.

Columns: timestamp, git_rev, label, config, fixture, parts, placed,
unplaceable, sheets, fill_pct (placed material / used sheet area), runtime_s,
params (the kwargs actually passed).

Unknown kwargs are dropped against the current ``nest_parts`` signature, so
the same battery runs on old and new revisions of the module.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import inspect
import os
import subprocess
import sys
import time

os.environ.setdefault("SCULPTURE_QUIET", "1")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sculpture.nest import load_parts, nest_parts  # noqa: E402

FIXTURES = os.path.join(_REPO_ROOT, "bench", "fixtures")
RESULTS = os.path.join(_REPO_ROOT, "bench", "results.csv")

# The fixed battery.  Params pin everything that matters so rows are
# comparable across revisions; new tiers add configs, old ones never change.
CONFIGS = [
    # name, fixture, part multiplier, nest_parts kwargs
    ("gs_ortho",    "golden_spiral", 1,  dict(resolution_mm=4.0)),
    ("gs_step15",   "golden_spiral", 1,  dict(resolution_mm=4.0,
                                             angles=[k * 15.0 for k in range(24)])),
    ("wave_small",  "wave_arches",   1,  dict(resolution_mm=4.0)),
    ("wave_360",    "wave_arches",   60, dict(resolution_mm=4.0)),
    # effort presets (resolution etc. chosen by the preset) — added with tier 1
    ("gs15_effort_normal", "golden_spiral", 1,
     dict(angles=[k * 15.0 for k in range(24)], effort="normal")),
    ("gs15_effort_hard",   "golden_spiral", 1,
     dict(angles=[k * 15.0 for k in range(24)], effort="hard")),
    ("wave_360_effort_normal", "wave_arches", 60, dict(effort="normal")),
    ("wave_360_effort_hard",   "wave_arches", 60, dict(effort="hard")),
    # tiers 4+5: annealing budget and the max preset (spooning on)
    ("wave_360_effort_max",    "wave_arches", 60, dict(effort="max")),
    ("wave_360_hard_anneal30", "wave_arches", 60, dict(effort="hard", time_budget_s=30.0)),
]


def _git_rev() -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=_REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=_REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _multiply(parts, times):
    if times <= 1:
        return parts
    out = []
    for i in range(times):
        for p in parts:
            out.append(dataclasses.replace(p, name=f"{p.name}_c{i:02d}"))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--label", required=True, help="short description of the change under test")
    ap.add_argument("--configs", default=None,
                    help="comma-separated subset of config names (default: all)")
    ap.add_argument("--csv", default=RESULTS)
    args = ap.parse_args()

    wanted = set(args.configs.split(",")) if args.configs else None
    supported = set(inspect.signature(nest_parts).parameters)
    rev = _git_rev()
    stamp = datetime.datetime.now().isoformat(timespec="seconds")

    new_file = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["timestamp", "git_rev", "label", "config", "fixture", "parts",
                        "placed", "unplaceable", "sheets", "fill_pct", "runtime_s", "params"])
        for name, fixture, mult, kwargs in CONFIGS:
            if wanted and name not in wanted:
                continue
            dropped = {k for k in kwargs if k not in supported}
            if dropped:
                print(f"{name}: SKIPPED (unsupported params: {sorted(dropped)})")
                continue
            parts = _multiply(load_parts(os.path.join(FIXTURES, fixture)), mult)
            t0 = time.perf_counter()
            res = nest_parts(parts, **kwargs)
            dt = time.perf_counter() - t0
            fill = (sum(s.fill_fraction for s in res.sheets) / len(res.sheets) * 100
                    if res.sheets else 0.0)
            row = [stamp, rev, args.label, name, fixture, len(parts), res.placed,
                   len(res.unplaceable), len(res.sheets), f"{fill:.2f}", f"{dt:.2f}",
                   ";".join(f"{k}={v}" for k, v in sorted(kwargs.items()))]
            w.writerow(row)
            f.flush()
            print(f"{name}: {res.placed}/{len(parts)} placed, {len(res.sheets)} sheets, "
                  f"avg fill {fill:.2f}%, {dt:.2f}s")
    print(f"\nAppended to {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
