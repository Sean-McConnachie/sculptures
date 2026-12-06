"""The tournament, modelled on Google's AI co-scientist, over written proposals.

    brainstorm -> review (+ revise) -> Swiss rounds -> meta-review -> evolve ->
    review children -> Swiss rounds (children first) -> finals -> results

Every model call is a Claude Code skill session (:mod:`arena.sessions`):
``arena-propose``, ``arena-review``, ``arena-judge``, ``arena-meta-review`` and
``arena-evolve`` in ``.claude/skills/``.  The judge is blind: it sees two
proposals and the rubric, never ratings, lineage or reviews.

A run directory holds:

    state.json     config, entries, matches, completed phases (resumable)
    tasks/         the task file each session read
    calls.jsonl    one line per session: role, time, CLI cost, session id
    otel.jsonl     OpenTelemetry from every session (cost per API request)
    results.json   what `python -m arena publish` copies to arena/results/<config>/
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import canvas, elo
from .otel import Receiver, cost_by
from .sessions import BudgetExceeded, SessionError, Sessions
from .settings import ArenaConfig, rubric_text

PROPOSAL_FIELDS = {
    "title": "Short, specific title",
    "concept": "2-3 sentences: what the viewer sees first, discovers later, and should feel or think",
    "visual": "The finished image: composition, focal point, palette, texture, scale of detail, edges",
    "technique": "How to compute it with numpy/Pillow inside the budget, specific enough to build",
    "grounding": "The ideas, mathematics or natural phenomena it rests on (or 'none')",
    "hook": "One sentence: why this beats the other entries",
    "risks": "What could go wrong when built, and how the technique avoids it",
}
STRATEGIES = ["refine", "combine", "simplify", "diverge"]


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def proposal_fields(extra: dict | None = None) -> dict:
    """The base fields, with a config's extra fields (e.g. topic, about) right after the title."""
    out = {"title": PROPOSAL_FIELDS["title"], **(extra or {})}
    out.update({k: v for k, v in PROPOSAL_FIELDS.items() if k not in out})
    return out


def proposal_schema(fields: dict | None = None) -> dict:
    return _obj({k: {"type": "string", "description": v} for k, v in (fields or PROPOSAL_FIELDS).items()})


PROPOSAL_SCHEMA = proposal_schema()


def proposals_schema(n: int, fields: dict | None = None) -> dict:
    return _obj({"proposals": {"type": "array", "minItems": n, "maxItems": n, "items": proposal_schema(fields)}})


SCORE = {"type": "integer", "minimum": 1, "maximum": 5}
REVIEW_SCHEMA = _obj({
    "novelty": SCORE, "aesthetic_potential": SCORE, "feasibility": SCORE, "specificity": SCORE, "fit": SCORE,
    "verdict": {"type": "string", "enum": ["pass", "revise"]},
    "critique": {"type": "string"},
    "suggestions": {"type": "array", "items": {"type": "string"}},
})
JUDGE_SCHEMA = _obj({
    "critique_a": {"type": "string"}, "critique_b": {"type": "string"}, "debate": {"type": "string"},
    "winner": {"type": "string", "enum": ["A", "B"]},
    "margin": {"type": "string", "enum": ["slight", "clear", "decisive"]},
    "reason": {"type": "string"},
})
META_SCHEMA = _obj({
    "rewards": {"type": "array", "items": {"type": "string"}},
    "punishes": {"type": "array", "items": {"type": "string"}},
    "advice": {"type": "string"},
})
def evolve_schema(fields: dict | None = None) -> dict:
    return _obj({**{k: {"type": "string", "description": v} for k, v in (fields or PROPOSAL_FIELDS).items()},
                 "changes": {"type": "string", "description": "What changed from the parent and why it wins"}})


EVOLVE_SCHEMA = evolve_schema()


def proposal_md(p: dict) -> str:
    """Every field the proposal has, in its own order (configs may add fields such as topic)."""
    return "\n".join(f"**{k.capitalize()}:** {v}" for k, v in p.items())


class Tournament:
    def __init__(self, run_dir: str, cfg: ArenaConfig | None = None, name: str | None = None,
                 overrides: dict | None = None):
        self.dir = os.path.abspath(run_dir)
        os.makedirs(self.dir, exist_ok=True)
        self.state_path = os.path.join(self.dir, "state.json")
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                self.state = json.load(f)
        else:
            if cfg is None or name is None:
                raise FileNotFoundError(f"no run at {self.dir}")
            self.state = {"config_name": name, "config": cfg.model_dump(), "run": os.path.basename(self.dir),
                          "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "finished": None,
                          "done": [], "entries": {}, "matches": [], "meta_review": None}
        if overrides:
            self.state["config"].update(overrides)
        self.cfg = ArenaConfig.model_validate(self.state["config"])
        self.fields = proposal_fields(self.cfg.extra_fields)
        self.name = self.state["config_name"]
        self.lock = threading.RLock()
        self.sessions: Sessions | None = None
        self.save()

    # ------------------------------------------------------------------ utils
    def log(self, msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')}  {msg}"
        print(line, flush=True)
        with self.lock, open(os.path.join(self.dir, "run.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def save(self) -> None:
        with self.lock:
            tmp = self.state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=1)
            os.replace(tmp, self.state_path)

    @property
    def entries(self) -> dict:
        return self.state["entries"]

    def ok_ids(self) -> list[str]:
        return [e for e, v in self.entries.items() if v["status"] == "ok"]

    def ranked(self) -> list[str]:
        return sorted(self.ok_ids(), key=lambda e: (-self.entries[e]["elo"], -self.entries[e]["wins"], e))

    def played(self) -> set[frozenset]:
        return {frozenset((m["a"], m["b"])) for m in self.state["matches"]}

    def parallel(self, fn, items) -> list:
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.concurrency)) as pool:
            return list(pool.map(fn, items))

    def phase(self, name: str, fn) -> None:
        if name in self.state["done"]:
            return
        self.log(f"== {name}  (spent ${self.sessions.spent():.2f})")
        fn()
        with self.lock:
            self.state["done"].append(name)
        self.save()

    def standings(self, n: int = 6) -> None:
        for i, eid in enumerate(self.ranked()[:n], 1):
            e = self.entries[eid]
            self.log(f"   {i}. {e['elo']:6.0f}  {e['wins']}-{e['losses']}-{e['draws']}  {eid}  {e['proposal']['title']}")

    def context(self) -> str:
        """Canvas, focus and rubric: shared by every task file."""
        extra = ""
        if self.cfg.extra_fields:
            extra = ("## Extra proposal fields in this tournament\n"
                     + "\n".join(f"- `{k}`: {v}" for k, v in self.cfg.extra_fields.items()) + "\n\n")
        return (f"## Canvas\n{canvas.PROPOSAL_BRIEF}\n\n## Focus of this tournament\n{self.cfg.focus}\n\n"
                f"{extra}## Rubric the judge scores against\n{rubric_text(self.cfg)}\n")

    def ask(self, skill: str, task_id: str, task: str, schema: dict, role: str, model: str, effort: str) -> dict:
        return self.sessions.run(skill=skill, task_id=task_id, task=task, schema=schema, model=model,
                                 effort=effort, role=role)

    # --------------------------------------------------------------- phases
    def run(self) -> None:
        c = self.cfg
        with Receiver(os.path.join(self.dir, "otel.jsonl")) as rx:
            self.sessions = Sessions(self.dir, rx, {"run": self.state["run"], "config": self.name}, c.max_cost)
            try:
                self.phase("brainstorm", self.brainstorm)
                self.phase("review", lambda: self.review_all(0))
                for r in range(1, c.rounds + 1):
                    self.phase(f"round-{r}", lambda r=r: self.play_round(f"round-{r}"))
                if c.evolve:
                    self.phase("meta-review", self.meta_review)
                    self.phase("evolve", self.evolve)
                    self.phase("review-children", lambda: self.review_all(1))
                    children = {e for e, v in self.entries.items() if v["generation"] > 0}
                    for r in range(1, c.evo_rounds + 1):
                        self.phase(f"evo-round-{r}", lambda r=r: self.play_round(f"evo-round-{r}", focus=children))
                if c.finals > 1:
                    self.phase("finals", self.finals)
                if not self.state["finished"]:
                    self.state["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            except BudgetExceeded as e:
                self.log(f"!! budget reached: {e}. Stopping; results reflect what was played.")
            finally:
                self.save()
                path = self.write_results()
                self.log(f"== results: {path}")
                self.log(f"   {self.sessions.calls()} sessions, ${self.sessions.spent():.2f} "
                         f"(OTel ${rx.total():.2f}, CLI ${self.sessions.cli_cost:.2f})")
                self.standings(c.top)

    def new_entry(self, proposal: dict, generation: int, parent: str | None = None, strategy: str | None = None,
                  rival: str | None = None, changes: str = "") -> str:
        with self.lock:
            eid = f"p{len(self.entries) + 1:02d}"
            self.entries[eid] = {"id": eid, "generation": generation, "parent": parent, "strategy": strategy,
                                 "rival": rival, "changes": changes,
                                 "proposal": {k: proposal[k] for k in self.fields},
                                 "review": None, "history": [], "status": "pending", "error": "",
                                 "elo": elo.INITIAL, "wins": 0, "losses": 0, "draws": 0}
            return eid

    def brainstorm(self) -> None:
        task = (f"# Task\nMode: brainstorm\nCount: {self.cfg.ideas}\n\n{self.context()}")
        out = self.ask("arena-propose", "brainstorm", task, proposals_schema(self.cfg.ideas, self.fields), "propose",
                       self.cfg.proposer_model, self.cfg.proposer_effort)
        for p in out["proposals"]:
            eid = self.new_entry(p, 0)
            self.log(f"   {eid}  {p['title']}")
        self.save()

    # ----------------------------------------------------------- reflection
    def review_all(self, generation: int) -> None:
        ids = [e for e, v in self.entries.items() if v["generation"] == generation and v["status"] != "ok"]
        self.parallel(self.review, ids)
        revised = sum(1 for e in ids if self.entries[e]["history"])
        failed = [e for e in ids if self.entries[e]["status"] != "ok"]
        self.log(f"   reviewed {len(ids)}, revised {revised}" + (f", failed {', '.join(failed)}" if failed else ""))

    def review_task(self, e: dict) -> str:
        advice = (self.state.get("meta_review") or {}).get("advice")
        return (f"# Task\nReview this proposal.\n\n{self.context()}\n"
                + (f"## Meta-review advice so far\n{advice}\n\n" if advice else "")
                + f"## The proposal\n{proposal_md(e['proposal'])}\n")

    def review(self, eid: str) -> None:
        e = self.entries[eid]
        try:
            if e["review"] is None:
                rv = self.ask("arena-review", f"review-{eid}", self.review_task(e), REVIEW_SCHEMA, "review",
                              self.cfg.judge_model, self.cfg.reviewer_effort)
                with self.lock:
                    e["review"] = rv
                    self.save()
                if rv["verdict"] == "revise" and not e["history"]:  # revise once, even across a resume
                    task = (f"# Task\nMode: revise\nCount: 1\n\n{self.context()}\n"
                            f"## The proposal\n{proposal_md(e['proposal'])}\n\n## The review\n"
                            f"Scores (1-5): novelty {rv['novelty']}, aesthetic potential {rv['aesthetic_potential']}, "
                            f"feasibility {rv['feasibility']}, specificity {rv['specificity']}, fit {rv['fit']}\n\n"
                            f"{rv['critique']}\n\nSuggestions:\n" + "\n".join(f"- {s}" for s in rv["suggestions"]))
                    out = self.ask("arena-propose", f"revise-{eid}", task, proposals_schema(1, self.fields), "revise",
                                   self.cfg.proposer_model, self.cfg.proposer_effort)
                    with self.lock:
                        e["history"].append({"proposal": e["proposal"], "review": rv})
                        e["proposal"] = {k: out["proposals"][0][k] for k in self.fields}
                        e["review"] = None  # the revision gets its own review
                        self.save()
                    self.log(f"   {eid}  revised: {e['proposal']['title']}")
                    rv2 = self.ask("arena-review", f"review-{eid}-r", self.review_task(e), REVIEW_SCHEMA, "review",
                                   self.cfg.judge_model, self.cfg.reviewer_effort)
                    with self.lock:
                        e["review"] = rv2
            with self.lock:
                e["status"], e["error"] = "ok", ""
                self.save()
        except BudgetExceeded:
            raise
        except SessionError as err:
            with self.lock:
                # A proposal that was never reviewed still competes; a review is advice, not a gate.
                e["status"], e["error"] = "ok", f"review failed: {str(err)[:300]}"
                self.save()
            self.log(f"   {eid}  review failed, entering unreviewed: {str(err)[:120]}")

    # -------------------------------------------------------------- ranking
    def verdict(self, first: str, second: str, phase: str, mode: str, tag: str = "") -> dict | None:
        ea, eb = self.entries[first], self.entries[second]
        task = (f"# Task\nMode: {mode}\n\n## Canvas\n{canvas.PROPOSAL_BRIEF}\n\n"
                f"## Rubric\n{rubric_text(self.cfg)}\n\n## Proposal A\n{proposal_md(ea['proposal'])}\n\n"
                f"## Proposal B\n{proposal_md(eb['proposal'])}\n")
        effort = self.cfg.debate_effort if mode == "debate" else self.cfg.judge_effort
        try:
            out = self.ask("arena-judge", f"{phase}-{first}-{second}{tag}", task, JUDGE_SCHEMA, f"judge-{mode}",
                           self.cfg.judge_model, effort)
        except SessionError as err:
            self.log(f"   judge failed for {first} vs {second}: {str(err)[:160]}")
            return None
        return {"first": first, "second": second, "winner": first if out["winner"] == "A" else second,
                "margin": out["margin"], "critique": {first: out["critique_a"], second: out["critique_b"]},
                "debate": out["debate"], "reason": out["reason"]}

    def order(self, a: str, b: str, phase: str) -> tuple[str, str]:
        h = int(hashlib.sha256(f"{self.cfg.seed}:{phase}:{a}:{b}".encode()).hexdigest(), 16)
        return (a, b) if h % 2 == 0 else (b, a)

    def apply(self, phase: str, a: str, b: str, verdicts: list[dict]) -> None:
        wins_a = sum(1 for v in verdicts if v["winner"] == a)
        score_a = wins_a / len(verdicts)  # 1, 0, or 0.5 for a split pair of verdicts
        ea, eb = self.entries[a], self.entries[b]
        before = {a: round(ea["elo"], 1), b: round(eb["elo"], 1)}
        ea["elo"], eb["elo"] = elo.updated(ea["elo"], eb["elo"], score_a)
        if score_a == 0.5:
            ea["draws"] += 1
            eb["draws"] += 1
        else:
            w, l = (ea, eb) if score_a > 0.5 else (eb, ea)
            w["wins"] += 1
            l["losses"] += 1
        self.state["matches"].append({
            "phase": phase, "a": a, "b": b, "score_a": score_a,
            "winner": a if score_a > 0.5 else b if score_a < 0.5 else None,
            "verdicts": verdicts, "elo_before": before,
            "elo_after": {a: round(ea["elo"], 1), b: round(eb["elo"], 1)}})

    def play(self, pairs: list[tuple[str, str]], phase: str, both_orders: bool = False, mode: str = "quick") -> None:
        jobs = []
        for a, b in pairs:
            first, second = self.order(a, b, phase)
            jobs.append((a, b, first, second, ""))
            if both_orders:
                jobs.append((a, b, second, first, "-swap"))
        results = self.parallel(lambda j: self.verdict(j[2], j[3], phase, mode, j[4]), jobs)
        by_pair: dict[tuple, list] = {}
        for (a, b, *_), v in zip(jobs, results):
            if v:
                by_pair.setdefault((a, b), []).append(v)
        with self.lock:
            for a, b in pairs:  # in pairing order, so ratings are reproducible
                if by_pair.get((a, b)):
                    self.apply(phase, a, b, by_pair[(a, b)])
            self.save()
        self.log(f"   {len(by_pair)}/{len(pairs)} matches decided")
        self.standings()

    def play_round(self, phase: str, focus: set[str] | None = None) -> None:
        rng = random.Random(f"{self.cfg.seed}:{phase}")
        ratings = {e: self.entries[e]["elo"] for e in self.ok_ids()}
        pairs = elo.pair_round(ratings, self.played(), rng, focus={f for f in (focus or ()) if f in ratings})
        self.play(pairs, phase)

    def finals(self) -> None:
        leaders = self.ranked()[: self.cfg.finals]
        self.log(f"   finalists: {', '.join(leaders)}")
        pairs = [(a, b) for i, a in enumerate(leaders) for b in leaders[i + 1:]]
        self.play(pairs, "finals", both_orders=True, mode="debate")

    # ------------------------------------------------- meta-review, evolution
    def meta_review(self) -> None:
        blocks = []
        for m in self.state["matches"]:
            for v in m["verdicts"]:
                w, l = v["winner"], v["second"] if v["winner"] == v["first"] else v["first"]
                blocks.append(f"- WINNER \"{self.entries[w]['proposal']['title']}\" ({v['margin']}): "
                              f"{v['critique'][w]}\n  LOSER \"{self.entries[l]['proposal']['title']}\": "
                              f"{v['critique'][l]}\n  Why: {v['reason']}")
        standings = "\n".join(f"{i}. {self.entries[e]['proposal']['title']} (Elo {self.entries[e]['elo']:.0f})"
                              for i, e in enumerate(self.ranked(), 1))
        task = (f"# Task\nMeta-review the tournament so far.\n\n## Focus\n{self.cfg.focus}\n\n"
                f"## Rubric\n{rubric_text(self.cfg)}\n\n## Standings\n{standings}\n\n"
                f"## Every verdict so far\n" + "\n".join(blocks) + "\n")
        out = self.ask("arena-meta-review", "meta-review", task, META_SCHEMA, "meta-review",
                       self.cfg.judge_model, self.cfg.judge_effort)
        self.state["meta_review"] = out
        self.log(f"   advice: {out['advice'][:240]}")

    def critiques_of(self, eid: str) -> list[str]:
        out = []
        for m in self.state["matches"]:
            for v in m["verdicts"]:
                if eid in (v["first"], v["second"]):
                    other = v["second"] if v["first"] == eid else v["first"]
                    res = "won" if v["winner"] == eid else "lost"
                    out.append(f"({res} vs \"{self.entries[other]['proposal']['title']}\", {v['margin']}) "
                               f"{v['critique'][eid]}")
        return out

    def evolve(self) -> None:
        leaders = self.ranked()[: self.cfg.evolve]
        bred = {v["parent"] for v in self.entries.values() if v["parent"]}  # resumed: don't breed twice
        advice = (self.state.get("meta_review") or {}).get("advice", "")
        jobs = []
        for i, pid in enumerate(leaders):
            if pid in bred:
                continue
            strategy = STRATEGIES[i % len(STRATEGIES)]
            rival = next((r for r in leaders if r != pid), None) if strategy == "combine" else None
            jobs.append((pid, strategy, rival))

        def breed(job):
            pid, strategy, rival = job
            p = self.entries[pid]
            rv = p.get("review")
            review = (f"{rv['critique']}" if rv else "(none)")
            crit = "\n".join(f"- {c}" for c in self.critiques_of(pid)) or "- (none)"
            task = (f"# Task\nStrategy: {strategy}\n\n{self.context()}\n"
                    f"## Meta-review advice\n{advice or '(none)'}\n\n"
                    f"## Parent (Elo {p['elo']:.0f}, record {p['wins']}-{p['losses']}-{p['draws']})\n"
                    f"{proposal_md(p['proposal'])}\n\n## The judge on the parent\n{crit}\n\n"
                    f"## The reviewer on the parent\n{review}\n")
            if rival:
                task += f"\n## Rival to combine with\n{proposal_md(self.entries[rival]['proposal'])}\n"
            try:
                return job, self.ask("arena-evolve", f"evolve-{pid}-{strategy}", task, evolve_schema(self.fields), "evolve",
                                     self.cfg.proposer_model, self.cfg.proposer_effort)
            except SessionError as err:
                self.log(f"   evolve {pid} ({strategy}) failed: {str(err)[:160]}")
                return None

        for res in self.parallel(breed, jobs):
            if res:
                (pid, strategy, rival), out = res
                eid = self.new_entry(out, self.entries[pid]["generation"] + 1, pid, strategy, rival, out["changes"])
                self.log(f"   {eid}  <- {pid} ({strategy})  {out['title']}")
        self.save()

    # --------------------------------------------------------------- results
    def results(self) -> dict:
        """Everything the site needs, and nothing private (no account data, no task files)."""
        otel_path = os.path.join(self.dir, "otel.jsonl")
        by_role = {k: round(v, 4) for k, v in sorted(cost_by(otel_path, "arena.role").items())}
        ranked = self.ranked()
        return {
            "config": self.name, "label": self.cfg.label, "iteration": self.cfg.iteration,
            "summary": self.cfg.summary, "focus": self.cfg.focus, "extra_fields": self.cfg.extra_fields,
            "rubric": [c.model_dump() for c in self.cfg.rubric],
            "settings": {k: getattr(self.cfg, k) for k in ("ideas", "rounds", "evolve", "evo_rounds", "finals",
                                                          "top", "proposer_model", "judge_model", "seed")},
            "run": self.state["run"], "created": self.state["created"], "finished": self.state["finished"],
            "phases": self.state["done"],
            "cost": {"total_usd": round(self.sessions.spent(), 2) if self.sessions else None,
                     "by_role_usd": by_role, "sessions": self.sessions.calls() if self.sessions else None,
                     "source": "OpenTelemetry (claude_code.api_request cost_usd), API-rate estimate"},
            "ranking": ranked, "top": ranked[: self.cfg.top],
            "entries": self.entries, "matches": self.state["matches"], "meta_review": self.state["meta_review"],
        }

    def write_results(self) -> str:
        path = os.path.join(self.dir, "results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.results(), f, indent=1)
        return path
