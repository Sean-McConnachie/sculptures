"""Command line: ``uv run python -m arena {run,resume,leaderboard,publish,brief,implement,render}``."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

from . import canvas, settings
from .tournament import Tournament

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(_REPO_ROOT, "output", "arena")
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Config fields that may be overridden on the command line (e.g. for a small smoke run).
OVERRIDABLE = {"ideas": int, "rounds": int, "evolve": int, "evo_rounds": int, "finals": int, "top": int,
               "concurrency": int, "max_cost": float, "proposer_effort": str, "reviewer_effort": str,
               "judge_effort": str, "debate_effort": str, "seed": int, "batch": int, "full_rounds": int,
               "pool": int, "generations": int, "max_usage": float, "max_points": float, "breed_until": float}


def _overrides(p: argparse.ArgumentParser) -> None:
    for name, kind in OVERRIDABLE.items():
        p.add_argument("--" + name.replace("_", "-"), type=kind, default=None, help=f"override the config's {name}")


def _picked(a: argparse.Namespace) -> dict:
    return {k: getattr(a, k) for k in OVERRIDABLE if getattr(a, k) is not None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arena", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="start a tournament for one config")
    run.add_argument("--config", required=True, help=f"one of {settings.available()} or a path to a JSON")
    run.add_argument("--out", help=f"run directory (default {os.path.relpath(RUNS)}/<config>/<timestamp>)")
    run.add_argument("--until", help="stop after this phase (e.g. research); resume to go on")
    _overrides(run)

    res = sub.add_parser("resume", help="continue an interrupted tournament")
    res.add_argument("run_dir")
    res.add_argument("--until", help="stop after this phase (e.g. research); resume to go on")
    _overrides(res)

    lb = sub.add_parser("leaderboard", help="print the standings of a run")
    lb.add_argument("run_dir")

    pub = sub.add_parser("publish", help="copy a run's results.json to arena/results/<config>/run.json (for the site)")
    pub.add_argument("run_dir")

    br = sub.add_parser("brief", help="write a build brief for each top entry of a published config")
    br.add_argument("config")

    imp = sub.add_parser("implement", help="build a picked proposal: code, sandboxed render, self-review")
    imp.add_argument("config", help="config whose published results hold the proposal")
    imp.add_argument("entry", help="entry id, e.g. p07")
    imp.add_argument("--turns", type=int, default=3, help="renders the artist gets (default 3)")
    imp.add_argument("--effort", default="high")
    imp.add_argument("--max-cost", type=float, default=15.0)

    rnd = sub.add_parser("render", help="render one art module in the sandbox")
    rnd.add_argument("art")
    rnd.add_argument("-o", "--out", default=None)
    rnd.add_argument("--seed", type=int, default=1)

    a = ap.parse_args(argv)

    if a.cmd == "run":
        cfg, name = settings.load(a.config)
        out = a.out or os.path.join(RUNS, name, time.strftime("%Y%m%d-%H%M%S"))
        if os.path.exists(os.path.join(out, "state.json")):
            ap.error(f"{out} already holds a run; use `resume`")
        t = Tournament(out, cfg=cfg, name=name, overrides=_picked(a))
        t.log(f"run {t.dir}  config {name}")
        t.run(until=a.until)
        return 0
    if a.cmd == "resume":
        t = Tournament(a.run_dir, overrides=_picked(a))
        t.log(f"resume {t.dir}  (done: {', '.join(t.state['done']) or 'nothing'})")
        t.run(until=a.until)
        return 0
    if a.cmd == "leaderboard":
        t = Tournament(a.run_dir)
        for i, eid in enumerate(t.ranked(), 1):
            e = t.entries[eid]
            gen = f"g{e['generation']}" + (f"<{e['parent']}" if e["parent"] else "")
            print(f"{i:3d}. {e['elo']:6.0f}  {e['wins']:2d}-{e['losses']}-{e['draws']}  {eid} {gen:9s} "
                  f"{e['proposal']['title']}")
        print(f"     {len(t.state['matches'])} matches, done: {', '.join(t.state['done'])}")
        return 0
    if a.cmd == "publish":
        src = os.path.join(a.run_dir, "results.json")
        with open(src, encoding="utf-8") as f:
            data = json.load(f)
        dest_dir = os.path.join(RESULTS, data["config"])
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, "run.json")
        shutil.copyfile(src, dest)
        print(f"{os.path.relpath(dest, _REPO_ROOT)}  ({data['run']}, {len(data['entries'])} entries, "
              f"{len(data['matches'])} matches, top {', '.join(data['top'])})")
        return 0
    if a.cmd == "brief":
        from .briefs import write_briefs

        for path in write_briefs(a.config):
            print(os.path.relpath(path, _REPO_ROOT))
        return 0
    if a.cmd == "implement":
        from .implement import implement

        implement(a.config, a.entry, turns=a.turns, effort=a.effort, max_cost=a.max_cost)
        return 0
    if a.cmd == "render":
        r = canvas.render(a.art, seed=a.seed)
        if not r.ok:
            print(r.error, file=sys.stderr)
            return 1
        out = a.out or os.path.splitext(a.art)[0] + ".png"
        with open(out, "wb") as f:
            f.write(r.png)
        print(f"{out}  ({r.seconds:.1f}s, {r.stats})")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
