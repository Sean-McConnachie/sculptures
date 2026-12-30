"""Publish a run: ``python -m arena publish <run>`` -> ``arena/results/<config>/``.

A small tournament is copied whole to ``run.json``.  A large one (hundreds of entries,
thousands of verdicts) is published in two files:

- ``run.json``: every entry and match, with full text only where it is needed: the winners,
  their ancestors and the finalists, and the verdicts on them;
- ``full.json.xz``: everything, for the record.
"""
from __future__ import annotations

import json
import lzma
import os
import shutil

LARGE = 60  # entries


def notable(d: dict) -> tuple[set, set]:
    """(winners and their ancestors, those plus the finalists)."""
    E, close, todo = d["entries"], set(), list(d["top"])
    while todo:
        e = todo.pop()
        if e not in close:
            close.add(e)
            todo += [x for x in (E[e].get("parent"), E[e].get("rival")) if x]
    return close, close | {x for m in d["matches"] if m["phase"] == "finals" for x in (m["a"], m["b"])}


def slim(d: dict) -> dict:
    close, named = notable(d)
    entries = {}
    for eid, e in d["entries"].items():
        if eid in named:
            entries[eid] = {**e, "history": e["history"] if eid in close else []}
            continue
        p, r = e["proposal"], e.get("review")
        entries[eid] = {**e, "history": [], "changes": "",
                        "proposal": {k: p[k] for k in ("title", "topic", "about") if k in p} | {"concept": p["concept"]},
                        "review": {k: v for k, v in r.items() if k not in ("critique", "suggestions")} if r else None}
    matches = []
    for m in d["matches"]:
        if m["phase"] == "finals" or m["a"] in d["top"] or m["b"] in d["top"]:
            matches.append(m)
        else:
            matches.append({**{k: v for k, v in m.items() if k != "elo_before"},
                            "verdicts": [{k: v[k] for k in ("first", "second", "winner", "margin")} for v in m["verdicts"]]})
    topics = [{"domain": t["domain"], "question": t["question"]} for t in d.get("topics") or []]
    return {**d, "entries": entries, "matches": matches, "topics": topics, "slim": True}


def publish(run_dir: str, results: str) -> str:
    src = os.path.join(run_dir, "results.json")
    with open(src, encoding="utf-8") as f:
        d = json.load(f)
    dest = os.path.join(results, d["config"], "run.json")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if len(d["entries"]) <= LARGE:
        shutil.copyfile(src, dest)
    else:
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(slim(d), f, separators=(",", ":"))
        with lzma.open(os.path.join(os.path.dirname(dest), "full.json.xz"), "wt", encoding="utf-8") as f:
            json.dump(d, f, separators=(",", ":"))
    print(f"{dest}  ({os.path.getsize(dest) / 1e6:.1f} MB; {d['run']}, {len(d['entries'])} entries, "
          f"{len(d['matches'])} matches, top {', '.join(d['top'])})")
    return dest
