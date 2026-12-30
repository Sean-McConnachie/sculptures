"""Arena configs: one JSON per tournament variant in ``arena/configs/``.

Reuses the sculpture config machinery (:mod:`sculpture.config`): a pydantic
model with ``extra='forbid'`` (a typo is an error, not a silent default), and
the file's stem names the config, its run folders and its tab on the site.
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sculpture.config import DesignConfig, resolve_config  # noqa: E402

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")
DEFAULT_MODEL = "claude-opus-5-6"


class Criterion(BaseModel):
    model_config = {"extra": "forbid"}
    name: str
    weight: float = 1.0
    description: str


class ArenaConfig(DesignConfig):
    # How the config appears on the site
    label: str = "Vanilla"
    iteration: int = 1
    summary: str = "An open brief: any subject, any technique."

    # Tournament size
    ideas: int = 20             # generation-0 proposals
    rounds: int = 4             # Swiss rounds before evolution
    evolve: int = 6             # leaders that each breed one child (0 = no evolution)
    evo_rounds: int = 3         # Swiss rounds after evolution, children paired first
    finals: int = 6             # round robin among this many leaders, judged in both orders
    top: int = 3                # proposals brought to the owner

    resolution: int = 1024      # pixels a side of the finished pieces (a canvas is 1024 units wide)

    # Larger tournaments (the defaults reproduce iterations 1-3)
    domains: List[str] = Field(default_factory=list)  # web-researched before the brainstorm, one session each
    topics_per_domain: int = 6
    batch: int = 0              # ideas per brainstorm session, run in parallel (0 = all in one session)
    lenses: List[str] = Field(default_factory=list)   # ways in, dealt out over the brainstorm sessions
    avoid_shown: bool = False   # tell the artists which pieces earlier iterations already showed
    full_rounds: int = 0        # after this many rounds only the top `pool` play on (0 = everyone, always)
    pool: int = 0               # size of that active pool (new children always play)
    generations: int = 1        # how many times the leaders breed, each time followed by evo_rounds
    family_cap: int = 0         # at most this many of one family breed or reach the finals, and the
                                # top holds one per family and research field (0 = no limit)
    provisional_games: int = 0  # an entry's first games move its own rating by provisional_k
    provisional_k: float = 32.0
    meta_verdicts: int = 0      # the meta-review reads this many of the latest verdicts (0 = all)

    # Models and effort per role
    proposer_model: str = DEFAULT_MODEL
    judge_model: str = DEFAULT_MODEL
    proposer_effort: str = "high"
    reviewer_effort: str = "medium"
    judge_effort: str = "medium"
    debate_effort: str = "high"

    # Running
    concurrency: int = 4
    max_cost: float = 60.0      # USD at API rates (OpenTelemetry), stops the run
    max_usage: Optional[float] = None    # stop when the plan's weekly usage reaches this (0-1, whole account)
    max_points: Optional[float] = None   # stop when this run has used this much of the week (0-1)
    breed_until: Optional[float] = None  # start no new generation once weekly usage reaches this
    seed: int = 1

    # What the artists are asked for, and how the judge scores
    # Extra proposal fields for this tournament (name -> what to write), placed after the title
    extra_fields: Dict[str, str] = Field(default_factory=dict)
    focus: str = "Open brief: any subject, any approach. Surprise the judge."
    rubric: List[Criterion] = Field(default_factory=lambda: [
        Criterion(name="Visual impact", weight=1.5,
                  description="Would the finished image hold a demanding viewer's attention, at full "
                              "size and as a thumbnail? Does it reward looking longer?"),
        Criterion(name="Originality", weight=1.5,
                  description="A fresh image, not a generative-art cliché in disguise."),
        Criterion(name="Craft potential", weight=1.0,
                  description="Composition, colour and detail that are deliberate across the whole "
                              "canvas; nothing left to chance that matters."),
        Criterion(name="Coherence", weight=1.0,
                  description="Concept, visual and technique agree: the technique produces the image "
                              "described, and the image carries the concept without a caption."),
        Criterion(name="Feasibility", weight=1.0,
                  description="Buildable with numpy and Pillow inside the canvas budget, exactly as "
                              "written; the hard part is named and solved."),
    ])


def load(name_or_path: str) -> Tuple[ArenaConfig, str]:
    return resolve_config(ArenaConfig, CONFIG_DIR, name_or_path)


def available() -> List[str]:
    return sorted(os.path.splitext(f)[0] for f in os.listdir(CONFIG_DIR) if f.endswith(".json"))


def rubric_text(cfg: ArenaConfig) -> str:
    total = sum(c.weight for c in cfg.rubric) or 1.0
    return "\n".join(f"- **{c.name}** (weight {c.weight:g}, {100 * c.weight / total:.0f}%): {c.description}"
                     for c in cfg.rubric)
