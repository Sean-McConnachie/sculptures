"""The plan's weekly usage, as every headless session reports it.

Each ``claude -p --output-format stream-json`` session emits a ``rate_limit_event`` with
the utilisation (0-1) of the account's weekly window.  A run may be told to stop at a
utilisation (``max_usage``) or after using that many points itself (``max_points``); the
reading covers the whole account, so other sessions' use counts towards ``max_usage`` too.

``usage.jsonl`` in the run directory keeps one line per change, so a resumed run knows
where it started.  It is private to the run: published results never include it.
"""
from __future__ import annotations

import json
import os
import threading
import time

WINDOW = "seven_day"


class Usage:
    def __init__(self, path: str, max_usage: float | None = None, max_points: float | None = None):
        self.path, self.max_usage, self.max_points = path, max_usage, max_points
        self._lock = threading.Lock()
        self.now: float | None = None       # latest utilisation of the weekly window
        self.base: float | None = None      # utilisation when this run (or this window) began
        self.carried = 0.0                  # points used in windows that have since reset
        self.resets_at: int | None = None
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    self._apply(r["util"], r["resets_at"])

    def _apply(self, util: float, resets_at: int) -> bool:
        if self.resets_at is None or resets_at > self.resets_at + 3600:   # first reading, or a new week
            self.carried = self.points
            self.now = self.base = util
            self.resets_at = resets_at
            return True
        if resets_at < self.resets_at - 3600 or util <= self.now:          # late or unchanged report
            return False
        self.now = util
        return True

    @property
    def points(self) -> float:
        return self.carried + ((self.now - self.base) if self.now is not None else 0.0)

    def record(self, info: dict) -> None:
        """Take one ``rate_limit_info`` from a session."""
        w = (info.get("unifiedWindows") or {}).get(WINDOW)
        if not w or w.get("utilization") is None:
            return
        with self._lock:
            if self._apply(float(w["utilization"]), int(w.get("resetsAt") or 0)):
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "util": self.now,
                                        "resets_at": self.resets_at}) + "\n")

    def exhausted(self) -> str | None:
        """Why the run must stop, or None."""
        if self.now is None:
            return None
        if self.max_usage is not None and self.now >= self.max_usage - 1e-9:
            return f"weekly plan usage is {self.now:.0%} (stop at {self.max_usage:.0%})"
        if self.max_points is not None and self.points >= self.max_points - 1e-9:
            return f"this run used {100 * self.points:.0f} points of the week (stop at {100 * self.max_points:.0f})"
        return None

    def __str__(self) -> str:
        return "usage unknown" if self.now is None else f"week {self.now:.0%}, +{100 * self.points:.0f} pts"
