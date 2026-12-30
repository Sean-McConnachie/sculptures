"""Elo ratings and Swiss-style pairing for the tournament.

As in Google's AI co-scientist, every entry starts at 1200 and pairwise
verdicts move ratings with the standard logistic Elo update (draws score 0.5:
the finals judge each pair in both orders, and a split verdict is a draw).  Pairing is Swiss:
each round, entries meet the nearest-rated opponent they have not met yet, so
ratings separate quickly with few matches.  ``focus`` entries (new arrivals
after an evolution step) are paired first so they get rated soonest.
"""
from __future__ import annotations

import random

INITIAL = 1200.0
K = 32.0


def expected(ra: float, rb: float) -> float:
    """Probability that A beats B."""
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def updated(ra: float, rb: float, score_a: float, k: float = K, k_b: float | None = None) -> tuple[float, float]:
    """New ratings after a match; ``score_a`` is 1 (A won), 0 (B won) or 0.5 (draw).

    ``k_b`` gives B its own K factor (new entries can move faster than settled ones).
    """
    ea = expected(ra, rb)
    return ra + k * (score_a - ea), rb + (k if k_b is None else k_b) * ((1.0 - score_a) - (1.0 - ea))


def pair_round(elo: dict[str, float], played: set[frozenset], rng: random.Random,
               focus: set[str] | None = None) -> list[tuple[str, str]]:
    """One Swiss round: disjoint pairs, nearest rating first, no rematches.

    An entry with no unplayed opponent left sits the round out.
    """
    focus = focus or set()
    # Highest rated first; focus entries ahead of everyone; random tie-break.
    order = sorted(elo, key=lambda e: (e not in focus, -elo[e], rng.random()))
    unpaired = list(order)
    pairs: list[tuple[str, str]] = []
    while unpaired:
        a = unpaired.pop(0)
        options = [b for b in unpaired if frozenset((a, b)) not in played]
        if not options:
            continue
        best = min(options, key=lambda b: (abs(elo[a] - elo[b]), rng.random()))
        unpaired.remove(best)
        pairs.append((a, best))
    return pairs


def round_robin(ids: list[str], played: set[frozenset]) -> list[tuple[str, str]]:
    """Every pair among ``ids`` that has not met yet."""
    return [(a, b) for i, a in enumerate(ids) for b in ids[i + 1:] if frozenset((a, b)) not in played]
