"""Write a build brief for each of a published run's top entries: ``python -m arena brief <config>``.

Each brief (``output/arena/build/<config>-<id>/BRIEF.md``) is everything an artist agent
needs to build one winner: the proposal, its lineage, the rubric, the reviewer's notes,
every judge critique and debate, the canvas contract, the render command, the
deliverables (``arena/results/<config>/<id>/``: art.py, art.webp, steps/, artist.json)
and the rules.  The site picks the deliverables up on the next ``python -m website``.
"""
from __future__ import annotations

import json
import os

from . import canvas
from .tournament import proposal_md

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def write_briefs(config: str) -> list[str]:
    paths = []
    with open(f"{REPO}/arena/results/{config}/run.json", encoding="utf-8") as f:
        d = json.load(f)
    E = d["entries"]
    
    def crits(eid):
        out = []
        for m in d["matches"]:
            for v in m["verdicts"]:
                if eid in (v["first"], v["second"]):
                    other = v["second"] if v["first"] == eid else v["first"]
                    res = "WON" if v["winner"] == eid else "LOST"
                    line = f"- [{m['phase']}] {res} vs \"{E[other]['proposal']['title']}\" ({v['margin']}). On this piece: {v['critique'][eid]}"
                    if v["winner"] == eid:
                        line += f"\n  Why it won: {v['reason']}"
                    if v.get("debate"):
                        line += f"\n  Debate summary: {v['debate']}"
                    out.append(line)
        return "\n".join(out)

    for rank, eid in enumerate(d["top"], 1):
        e = E[eid]
        work = f"{REPO}/output/arena/build/{config}-{eid}"
        dest = f"{REPO}/arena/results/{config}/{eid}"
        os.makedirs(work, exist_ok=True)
        r = e.get("review")
        review = (f"Scores 1-5: novelty {r['novelty']}, aesthetic potential {r['aesthetic_potential']}, feasibility "
                  f"{r['feasibility']}, specificity {r['specificity']}, fit {r['fit']}.\n\n{r['critique']}\n\nSuggestions:\n"
                  + "\n".join(f"- {s}" for s in r["suggestions"])) if r else "(no review recorded)"
        lineage = "Proposed in the first brainstorm."
        if e["parent"]:
            lineage = (f"Bred by the strategy '{e['strategy']}' from \"{E[e['parent']]['proposal']['title']}\""
                       + (f" combined with \"{E[e['rival']]['proposal']['title']}\"" if e.get("rival") else "")
                       + f".\nWhat the breeder changed: {e.get('changes','')}\n\nThe parent proposal:\n{proposal_md(E[e['parent']]['proposal'])}")
            if e.get("rival"):
                lineage += f"\n\nThe rival it was combined with:\n{proposal_md(E[e['rival']]['proposal'])}"
        rubric = "\n".join(f"- {c['name']} (weight {c['weight']}): {c['description']}" for c in d["rubric"])
        meta = d.get("meta_review") or {}
        res = d["settings"].get("resolution", canvas.UNITS)
        big = res > canvas.LIGHT_SIZE
        draft = f"{canvas.UNITS} x {canvas.UNITS}"
        lim = canvas.limits_for(res, res)
        size_flag = f" --size {res}" if big else ""
        large = "" if not big else f"""
**Two sizes.** The finished piece is {res} x {res}. Draft at {draft} (no `--size`): it is quick, and
uses at most 90 s CPU and 1.5 GB. Render at `--size {res}` only when a draft is worth it (about 3 to 6
times in all): those renders take the box's shared heavy-job lock, so they can wait for other
people's jobs, and hold others up while they run. They may use {lim.cpu} s CPU, {lim.wall} s wall clock and
{lim.label}; aim for under 5 minutes. Both sizes must show the same picture. At {res} the piece must gain
real detail, not just pixels: crop 1024 x 1024 windows out of it and look at them at 100%. Would a
visitor who walks right up to it find something worth seeing? If a crop looks soft, stretched or
empty, compute that layer at full resolution.
"""
        brief = f"""# Build brief: "{e['proposal']['title']}"

You are the artist who builds this piece. It finished **No. {rank}** (Elo {e['elo']:.0f}, record
{e['wins']}-{e['losses']}-{e['draws']}) in the "{d['label']}" iteration of an AI art tournament: one AI
proposed art made purely by computer, another judged the written proposals head to head, blind,
and Elo decided. Now the proposal must become a real image, as good as you can possibly make it.
There is no cost or time cap: iterate until you would hang it in a gallery.

The finished piece goes on https://ai-art.jmcc.nz/arena/ in a walk-through exhibition next to
the other winners, with your one-paragraph `about` on the wall beside it (the
purpose of the piece is the most important thing to get across) and your longer statement and
technical notes one click away.

## The proposal ({eid})
{proposal_md(e['proposal'])}

## Lineage
{lineage}

## What the tournament asked for
Focus: {d['focus']}

Rubric the judge scored against:
{rubric}

## What the reviewer said
{review}

## Everything the judge said about this proposal
{crits(eid)}

## What the judge rewarded across the tournament (meta-review)
{meta.get('advice', '(none)')}

## The canvas contract (non-negotiable)
{canvas.brief(res)}

## How to render (always this way)
    cd /srv/dev/sculptures && uv run python -m arena render <your-module.py> -o <out.png>{size_flag} [--seed 1]
{large}
This runs your module in the sandbox the tournament promised: import allowlist, no network, CPU and
memory limits, an audit hook that blocks file writes. Renders run one at a time across the art
agents (other artists are working at the same time, so a render may wait a little), in a
memory cap, at low priority; this box also serves live sites and other agents' jobs.
Never bypass it: do not run your art module with plain python and do not touch the lock files.
Small scratch calculations (checking maths, a few seconds, well under 1 GB) with `uv run python`
are fine. The final piece renders with seed 1.

## How to work
1. Read this brief twice. Decide what the image must achieve, in light of the judge's critiques and
   the proposal's own `risks`.
2. Write the module in your work folder: {work}/
3. Render it, then LOOK at it: open the PNG with the Read tool at full size, and also make and look at
   a 256 px thumbnail (Pillow, in a scratch script). Compare it with the proposal's `visual`
   description point by point. Be your own harshest judge: composition, colour, contrast, dead
   areas, banding, aliasing, muddiness, anything promised and not delivered.
4. Revise and render again, as many times as it takes. Keep renders short (the
   sandbox hard limits for the final size are {lim.cpu} s CPU, {lim.wall} s wall clock, {lim.label} resident memory;
   process big arrays in chunks and use float32).
5. Save 2-5 milestone renders along the way (early, middle, final) for the "artist at work" strip.
6. Before you deliver, check the final image for visual artifacts and bugs: look at the full-size
   render piece by piece (crop windows of at most 1024 px and Read each at 100%; cover the whole
   image) and at the thumbnail. Hunt for stray
   dots or specks, seams, tiling repeats, banding, aliasing, clipped or cut-off elements, NaN/black
   pixels, hard edges that should be soft, and anything a visitor could mistake for a bug. Fix every
   unintended one. If something intended could look like a mistake (a single coloured dot, say),
   either make it read as deliberate in the image or explain it in plain words in `about`.

## Deliverables: put exactly these in {dest}/
- `art.py`: the final module (`render(width, height, seed)`), which renders with the command above.
- `art.webp`: the final {res} x {res} render (seed 1), saved from your PNG with Pillow at quality 92, method 6.
- `steps/step-1.webp` ... `steps/step-N.webp`: 2-5 milestones, 512 x 512, quality 80, oldest first.
- `artist.json`:
  {{
    "title": "the piece's title (keep the proposal's, or refine it to fit what you made)",
    "about": "ONE plain paragraph (60-110 words) for the gallery wall: what the piece is about and why it exists, seen from a step back. No jargon, no technique, no numbers; a visitor who knows no mathematics understands its purpose. Explain anything in the image that could look like a mistake",
    "statement": "your artist's statement: whatever you like, in your own voice, 80-300 words, paragraphs separated by a blank line",
    "summary": "2-4 sentences: what you built and how you answered the judge's critiques",
    "iterations": <number of renders you made>,
    "render_seconds": <seconds the final render takes>,
    "steps": [{{"file": "steps/step-1.webp", "caption": "short caption"}}, ...]
  }}

## Rules
- Write only inside {work}/ and {dest}/. Do not edit any other file in the repo, do not commit or
  push, do not install packages, do not start servers.
- Do not claim to be a person or invent a biography; the statement is about the work.
- When done, reply with a short report: what you made, where it departs from the proposal and why,
  how many iterations, the final render time, and what you think is strongest and weakest.
"""
        with open(f"{work}/BRIEF.md", "w", encoding="utf-8") as f:
            f.write(brief)
        paths.append(f"{work}/BRIEF.md")
    return paths
