"""Run one arena skill as a headless Claude Code session.

Each task becomes ``claude -p "/arena-<role> tasks/<id>.md"``, started in the run
directory, so the session sees the repo's ``.claude/skills/`` but nothing else of
the dev environment:

- ``--settings {"disableAllHooks": true, "claudeMdExcludes": [...]}``: no bd hook,
  no CLAUDE.md / AGENTS.md from the repo or /srv/dev in the context;
- ``--strict-mcp-config``: no MCP servers or connectors;
- ``--tools Read --permission-mode dontAsk``: it can read its task file (the run
  directory is its working directory) and nothing else;
- ``--json-schema``: the answer comes back validated, in ``structured_output``.

It uses the logged-in Claude Code (no API key).  Cost: every session exports
OpenTelemetry to :class:`arena.otel.Receiver`; the CLI's own ``total_cost_usd`` is
logged in ``calls.jsonl`` as a cross-check, and the budget uses the larger of the two.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import threading
import time

from .otel import Receiver
from .usage import Usage

CLAUDE_BIN = os.environ.get("ARENA_CLAUDE_BIN", "claude")
TIMEOUT = 30 * 60

ISOLATION = {
    "disableAllHooks": True,
    "claudeMdExcludes": ["/**/CLAUDE.md", "/**/AGENTS.md", "/**/CLAUDE.local.md",
                         "**/CLAUDE.md", "**/AGENTS.md", "**/CLAUDE.local.md"],
}


class SessionError(RuntimeError):
    pass


class Flagged(SessionError):
    """The model's safeguards declined the message. Never retried or reworded: the work is dropped."""


class BudgetExceeded(RuntimeError):
    pass


class Unavailable(RuntimeError):
    """The account cannot take work right now (signed out, limited, overloaded): wait, don't fail."""

    def __init__(self, reason: str, wait: float):
        super().__init__(reason)
        self.reason, self.wait = reason, wait


FLAGGED = re.compile(r"safeguards flagged|usage policy|legal/aup", re.I)
SIGNED_OUT = re.compile(r"/login|not logged in|log ?in (again|to)|authenticat|\b401\b|oauth|sign-?in", re.I)
LIMITED = re.compile(r"\b429\b|rate.?limit|usage limit|hit your .{0,20}limit", re.I)
OVERLOADED = re.compile(r"\b5(00|02|03|04|29)\b|overloaded|connection error|ECONNRESET|ENOTFOUND|ETIMEDOUT|"
                        r"fetch failed|socket", re.I)


def _clean_env() -> dict:
    # A claude started from inside a Claude Code session must not think it is nested.
    return {k: v for k, v in os.environ.items() if k != "CLAUDECODE" and not k.startswith("CLAUDE_CODE_")}


class Sessions:
    def __init__(self, run_dir: str, receiver: Receiver, tags: dict, max_cost: float | None,
                 usage: Usage | None = None, log=print):
        self.dir = run_dir
        self.usage = usage or Usage(os.path.join(run_dir, "usage.jsonl"))
        self.log = log
        self._slots = threading.Condition()
        self._running = 0
        self._resume_at = 0.0       # no session starts before this (the account is unavailable)
        self._told: dict = {}       # reason -> when it was last logged
        self.receiver = receiver
        self.tags = tags
        self.max_cost = max_cost
        self.calls_path = os.path.join(run_dir, "calls.jsonl")
        os.makedirs(os.path.join(run_dir, "tasks"), exist_ok=True)
        self._lock = threading.Lock()
        self.cli_cost = 0.0
        if os.path.exists(self.calls_path):
            with open(self.calls_path, encoding="utf-8") as f:
                self.cli_cost = sum(json.loads(line).get("cost_usd", 0.0) for line in f if line.strip())

    def spent(self) -> float:
        return max(self.receiver.total(), self.cli_cost)

    def calls(self) -> int:
        if not os.path.exists(self.calls_path):
            return 0
        with open(self.calls_path, encoding="utf-8") as f:
            return sum(1 for _ in f)

    def run(self, *, skill: str, task_id: str, task: str, schema: dict, model: str, effort: str,
            role: str, retries: int = 2, web: bool = False) -> dict:
        """Run ``/skill`` on ``task`` (markdown written to tasks/<task_id>.md); return its JSON.

        ``web`` also gives the session WebSearch (the research role only).
        """
        return self.start(skill=skill, task_id=task_id, task=task, schema=schema, model=model,
                          effort=effort, role=role, retries=retries, web=web)[0]

    def start(self, *, skill: str, task_id: str, task: str, schema: dict, model: str, effort: str,
              role: str, retries: int = 2, persist: bool = False, web: bool = False) -> tuple[dict, str | None]:
        """Like :meth:`run`, also returning the session id; ``persist`` keeps it resumable."""
        rel = os.path.join("tasks", f"{task_id}.md")
        with open(os.path.join(self.dir, rel), "w", encoding="utf-8") as f:
            f.write(task)
        return self._retry(retries, lambda: self._once(skill, f"/{skill} {rel}", task_id, schema, model,
                                                       effort, role, persist=persist, web=web), task_id)

    def resume(self, *, session_id: str, message: str, task_id: str, schema: dict, model: str, effort: str,
               role: str, skill: str, retries: int = 1) -> tuple[dict, str | None]:
        """Continue a persisted session with ``message``; returns (JSON, session id)."""
        return self._retry(retries, lambda: self._once(skill, message, task_id, schema, model, effort, role,
                                                       persist=True, resume=session_id), task_id)

    def _limit(self) -> int:
        """How many sessions may run at once right now: the number in ``<run>/concurrency``, if it is there.

        It can be changed while the run goes on, up to the config's ``concurrency`` (the worker threads).
        """
        try:
            with open(os.path.join(self.dir, "concurrency"), encoding="utf-8") as f:
                return max(1, int(f.read()))
        except (OSError, ValueError):
            return 10 ** 6

    @contextlib.contextmanager
    def _slot(self):
        with self._slots:
            while self._running >= self._limit():
                self._slots.wait(5)
            self._running += 1
        try:
            yield
        finally:
            with self._slots:
                self._running -= 1
                self._slots.notify_all()

    def _retry(self, retries: int, fn, task_id: str):
        last, attempt = "", 0
        while attempt <= retries:
            while (left := self._resume_at - time.time()) > 0:
                time.sleep(min(left, 30))
            if self.max_cost is not None and self.spent() >= self.max_cost:
                raise BudgetExceeded(f"spent ${self.spent():.2f} of the ${self.max_cost:.2f} budget")
            if why := self.usage.exhausted():
                raise BudgetExceeded(why)
            try:
                with self._slot():
                    return fn()
            except Unavailable as e:        # everyone waits; this does not use up an attempt
                self._hold(e)
            except Flagged:
                raise
            except SessionError as e:
                last = str(e)
                attempt += 1
                if attempt <= retries:
                    time.sleep(10 * attempt)
        raise SessionError(f"{task_id}: gave up after {retries + 1} attempts: {last}")

    def _hold(self, e: Unavailable) -> None:
        with self._lock:
            self._resume_at = max(self._resume_at, time.time() + e.wait)
            if time.time() - self._told.get(e.reason, 0) > 1800:
                self._told[e.reason] = time.time()
                self.log(f"!! waiting: {e.reason}")

    def _once(self, skill: str, prompt: str, task_id: str, schema: dict, model: str, effort: str, role: str,
              persist: bool = False, resume: str | None = None, web: bool = False) -> tuple[dict, str | None]:
        tools = ["--tools", "Read,WebSearch", "--allowedTools", "WebSearch"] if web else ["--tools", "Read"]
        cmd = [CLAUDE_BIN, "-p", prompt, "--model", model, "--effort", effort,
               *tools, "--permission-mode", "dontAsk", "--strict-mcp-config",
               "--settings", json.dumps(ISOLATION),
               "--output-format", "stream-json", "--verbose", "--json-schema", json.dumps(schema)]
        if not persist:
            cmd.append("--no-session-persistence")
        if resume:
            cmd += ["--resume", resume]
        env = _clean_env()
        env.update(self.receiver.env(**self.tags, role=role, task=task_id))
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT, env=env, cwd=self.dir,
                                  stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as e:
            self._log(task_id, role, skill, model, effort, time.monotonic() - t0, 0.0, None, False, "timeout")
            raise SessionError(f"timed out after {TIMEOUT} s") from e
        init = result = limit = None
        for line in proc.stdout.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "system" and ev.get("subtype") == "init":
                init = ev
            elif ev.get("type") == "result":
                result = ev
            elif ev.get("type") == "rate_limit_event":
                limit = ev.get("rate_limit_info") or {}
                self.usage.record(limit)
        cost = float((result or {}).get("total_cost_usd") or 0.0)
        ok = bool(result and not result.get("is_error") and result.get("structured_output") is not None)
        if init and not resume and f"{skill}" not in (init.get("skills") or []):
            ok = False
            result = {**(result or {}), "subtype": f"skill {skill} not loaded"}
        if not ok:
            self._raise_if_unavailable(result, limit, proc)
        self._log(task_id, role, skill, model, effort, time.monotonic() - t0, cost,
                  (init or {}).get("session_id"), ok, (result or {}).get("subtype"))
        if result is None:
            raise SessionError(f"no result (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
        if not ok:
            if result.get("is_error") and FLAGGED.search(str(result.get("result"))):
                raise Flagged("declined by the model's safeguards")
            raise SessionError(f"{result.get('subtype')}: {str(result.get('result'))[:300]}")
        return result["structured_output"], (init or {}).get("session_id") or result.get("session_id")

    def _raise_if_unavailable(self, result: dict | None, limit: dict | None, proc) -> None:
        """Tell a sign-out, a limit or an outage apart from a session that did its job badly."""
        if limit and limit.get("status") == "rejected":
            wait = float(limit.get("resetsAt") or 0) - time.time()
            if limit.get("rateLimitType") != "five_hour" and wait > 6 * 3600:
                raise BudgetExceeded(f"the plan's {limit.get('rateLimitType')} limit is reached")
            raise Unavailable("plan limit reached, waiting for it to reset", min(max(wait, 60) + 30, 1800))
        if result is not None and not result.get("is_error"):
            return
        text = str((result or {}).get("result") or "") or (proc.stderr or proc.stdout or "")[-600:]
        if FLAGGED.search(text):
            return          # logged as a failed session, then raised as Flagged
        if SIGNED_OUT.search(text):
            raise Unavailable("Claude Code is signed out on this box; run `claude auth login`", 60)
        if LIMITED.search(text):
            raise Unavailable("rate limited", 120)
        if OVERLOADED.search(text):
            raise Unavailable("the API is unavailable or overloaded", 45)

    def _log(self, task_id, role, skill, model, effort, secs, cost, session_id, ok, subtype) -> None:
        with self._lock:
            self.cli_cost += cost
            with open(self.calls_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": task_id, "role": role,
                                    "skill": skill, "model": model, "effort": effort, "seconds": round(secs, 1),
                                    "cost_usd": round(cost, 5), "session_id": session_id, "ok": ok,
                                    "subtype": subtype}) + "\n")
