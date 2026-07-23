"""Config-driven versioning for parametric designs.

The problem this solves: a sculpture is a *point in parameter space*, and that
point drifts as the design is tuned.  Instead of editing constants in a script
(and losing the old values), each design *version* is a named JSON file of
parameters; regenerating from it always yields the same geometry, and every
version keeps its own output folder and its own recorded parameters.

How it fits together:

* Each generation script declares a pydantic model of its parameters — a
  subclass of :class:`DesignConfig`.  The model's field defaults ARE the
  canonical design.
* A *config* is a JSON file under ``config/<script_key>/<name>.json`` validated
  against that model.  ``extra='forbid'`` means an unknown key (a typo, or a
  parameter renamed since the file was written) is a hard error rather than a
  silent no-op.
* The file's **stem names the output directory** — ``config/foo.json`` → outputs
  under ``.../foo/`` — and the *effective* config is written back beside the
  geometry as ``config.json``, so any output folder is self-describing and
  reproducible.
* Running with no ``--config`` uses the model defaults under the name
  ``"default"`` — changing nothing.

Depends on :mod:`pydantic` (v2).
"""
from __future__ import annotations

import json
import os
from typing import Optional, Tuple, Type, TypeVar

from pydantic import BaseModel

from .progress import get_logger

log = get_logger(__name__)

# Repo-root config/ directory (this file lives at sculpture/config.py).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_ROOT = os.path.join(_REPO_ROOT, "config")
DEFAULT_NAME = "default"
EFFECTIVE_CONFIG_FILE = "config.json"

T = TypeVar("T", bound="DesignConfig")


class DesignConfig(BaseModel):
    """Base class for a generation script's versioned parameter set.

    Subclass it in each generation script, giving every field a default equal to
    the current design.  Unknown keys in a config file are rejected so parameter
    drift is caught early.
    """

    model_config = {"extra": "forbid"}


def config_dir(script_key: str) -> str:
    """Path to ``config/<script_key>/`` (created on demand)."""
    d = os.path.join(CONFIG_ROOT, script_key)
    os.makedirs(d, exist_ok=True)
    return d


def config_name(path: str) -> str:
    """The design name = the config file's stem (``config/tall.json`` -> ``tall``)."""
    return os.path.splitext(os.path.basename(path))[0]


def load_config(model: Type[T], path: str) -> Tuple[T, str]:
    """Load and validate a config JSON; return ``(config, name)``."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cfg = model.model_validate(data)
    return cfg, config_name(path)


def resolve_config(
    model: Type[T],
    script_key: str,
    config_arg: Optional[str],
) -> Tuple[T, str]:
    """Resolve a ``--config`` argument to ``(config, name)``.

    ``config_arg`` may be a path to a JSON file or a bare name looked up under
    ``config/<script_key>/<name>.json``.  ``None`` -> the model defaults under the
    name ``"default"`` (nothing changed).
    """
    if config_arg is None:
        log.info("no --config: using %r defaults (name=%s)", model.__name__, DEFAULT_NAME)
        return model(), DEFAULT_NAME

    path = config_arg
    if not os.path.isfile(path):
        cand = os.path.join(config_dir(script_key), config_arg)
        if not cand.endswith(".json"):
            cand += ".json"
        path = cand
    if not os.path.isfile(path):
        raise FileNotFoundError(f"config not found: {config_arg!r} (looked at {path!r})")
    cfg, name = load_config(model, path)
    log.info("loaded config %s -> %s (name=%s)", config_arg, model.__name__, name)
    return cfg, name


def output_dir(base: str, name: str) -> str:
    """The output directory for design ``name``: ``<base>/<name>`` (created)."""
    d = os.path.join(base, name)
    os.makedirs(d, exist_ok=True)
    return d


def save_config(cfg: BaseModel, outdir: str, filename: str = EFFECTIVE_CONFIG_FILE) -> str:
    """Write the effective config beside the generated files (provenance)."""
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(cfg.model_dump_json(indent=2) + "\n")
    return path


def write_config_template(model: Type[T], script_key: str, name: str = DEFAULT_NAME) -> str:
    """Write ``config/<script_key>/<name>.json`` from the model defaults if absent.

    Gives each script a checked-in starting config to copy and tweak; never
    overwrites an existing file.
    """
    path = os.path.join(config_dir(script_key), f"{name}.json")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(model().model_dump_json(indent=2) + "\n")
        log.info("wrote config template %s", path)
    return path
