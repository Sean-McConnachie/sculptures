"""Build a picked proposal: ``python -m arena implement <config> <entry-id>``.

One ``arena-implement`` session, kept alive across turns with ``--resume``:

1. the artist writes the module from the proposal (and the judge's critiques);
2. the harness renders it in the sandbox (:mod:`arena.canvas`);
3. the artist reads its own PNG (or the error) and revises, or says it is done;

up to ``turns`` renders.  The best successful render is kept in
``arena/results/<config>/<id>/`` as ``art.py`` + ``art.webp`` (what the site shows)
and ``build.json`` (turns, the artist's assessments, cost).  Working files go to
``output/arena/<config>/implement-<id>-<time>/``.
"""
from __future__ import annotations

import io
import json
import os
import time

from . import canvas
from .otel import Receiver
from .sessions import Sessions
from .settings import DEFAULT_MODEL
from .tournament import proposal_md

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

CODE_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["code", "notes"],
               "properties": {"code": {"type": "string"}, "notes": {"type": "string"}}}
TURN_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["done", "assessment", "code", "notes"],
               "properties": {"done": {"type": "boolean"}, "assessment": {"type": "string"},
                              "code": {"type": "string"}, "notes": {"type": "string"}}}


def critiques(d: dict, eid: str) -> list[str]:
    out = []
    for m in d["matches"]:
        for v in m["verdicts"]:
            if eid in (v["first"], v["second"]):
                other = v["second"] if v["first"] == eid else v["first"]
                res = "won" if v["winner"] == eid else "lost"
                out.append(f"({res} vs \"{d['entries'][other]['proposal']['title']}\", {m['phase']}) {v['critique'][eid]}")
    return out


def implement(config: str, eid: str, turns: int = 3, model: str = DEFAULT_MODEL, effort: str = "high",
              max_cost: float = 15.0, seed: int = 1) -> str:
    with open(os.path.join(RESULTS, config, "run.json"), encoding="utf-8") as f:
        d = json.load(f)
    e = d["entries"][eid]
    size = d["settings"].get("resolution", canvas.UNITS)
    work = os.path.join(_REPO_ROOT, "output", "arena", config, f"implement-{eid}-{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(work, exist_ok=True)
    crit = "\n".join(f"- {c}" for c in critiques(d, eid)) or "- (none)"
    task = (f"# Task\nBuild this proposal.\n\n## Canvas contract\n{canvas.brief(size)}\n\n"
            f"## The proposal ({eid}, Elo {e['elo']:.0f}, from the \"{d['label']}\" tournament)\n"
            f"{proposal_md(e['proposal'])}\n\n## What the judge said about it\n{crit}\n")
    log = {"config": config, "entry": eid, "title": e["proposal"]["title"], "seed": seed, "turns": []}

    def say(msg: str) -> None:
        print(f"{time.strftime('%H:%M:%S')}  {eid}  {msg}", flush=True)

    best = None
    with Receiver(os.path.join(work, "otel.jsonl")) as rx:
        sess = Sessions(work, rx, {"run": os.path.basename(work), "config": config}, max_cost)
        out, sid = sess.start(skill="arena-implement", task_id=f"implement-{eid}", task=task, schema=CODE_SCHEMA,
                              model=model, effort=effort, role="implement", persist=True)
        code, done = out["code"], False
        for turn in range(1, turns + 1):
            path = os.path.join(work, f"render-{turn}.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            res = canvas.render(path, seed=seed, width=size, height=size)
            entry = {"turn": turn, "ok": res.ok, "seconds": round(res.seconds, 1), "stats": res.stats,
                     "error": res.error[-600:] if not res.ok else ""}
            if res.ok:
                with open(os.path.join(work, f"render-{turn}.png"), "wb") as f:
                    f.write(res.png)
                best = (code, res.png, turn)
                say(f"turn {turn}: rendered in {res.seconds:.1f}s")
                msg = (f"The harness rendered your module in {res.seconds:.1f} s: `render-{turn}.png` in your "
                       "working folder. Read it, look at it at full size and as a thumbnail, and compare it with "
                       "the proposal's visual description point by point. Then return done/assessment/code/notes.")
            else:
                say(f"turn {turn}: failed: {res.error.splitlines()[-1][:140]}")
                msg = f"Your module failed in the harness:\n```\n{res.error}\n```\nFix it and return the full module."
            log["turns"].append(entry)
            if (res.ok and done) or turn == turns:
                break
            out, sid = sess.resume(session_id=sid, message=msg, task_id=f"implement-{eid}-t{turn}",
                                   schema=TURN_SCHEMA, model=model, effort=effort, role="implement",
                                   skill="arena-implement")
            entry["assessment"], done = out["assessment"], out["done"]
            say(f"artist: {'done' if done else 'revising'}: {out['assessment'][:160]}")
            if done and res.ok and out["code"].strip() == code.strip():
                break
            code = out["code"] or code
        log["cost_usd"] = round(sess.spent(), 3)
        log["sessions"] = sess.calls()
    if best is None:
        raise RuntimeError(f"{eid}: no turn rendered; see {work}")
    from PIL import Image

    code, png, turn = best
    dest = os.path.join(RESULTS, config, eid)
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(dest, "art.py"), "w", encoding="utf-8") as f:
        f.write(code)
    buf = io.BytesIO()
    Image.open(io.BytesIO(png)).convert("RGB").save(buf, "WEBP", quality=90, method=6)
    with open(os.path.join(dest, "art.webp"), "wb") as f:
        f.write(buf.getvalue())
    log["kept_turn"] = turn
    with open(os.path.join(dest, "build.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=1)
    say(f"kept turn {turn} -> {os.path.relpath(dest, _REPO_ROOT)} (${log['cost_usd']:.2f})")
    return dest
