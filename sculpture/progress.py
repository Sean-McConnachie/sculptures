"""Progress bars + logging for the sculpture library.

Inspired by Rust's `indicatif`: every long-running library operation narrates
itself with a styled progress bar (spinner + bar + M/N + elapsed) and shares a
single rich-formatted logger.  ``tqdm`` was deliberately passed over as too bare.

Everything degrades gracefully:

* output that is not a TTY (pipes, CI logs) emits log lines but no animation;
* setting ``SCULPTURE_QUIET=1`` (or calling :func:`set_quiet`) silences the bars
  while leaving logging intact;
* if ``rich`` is not installed the core still imports and runs, falling back to
  the standard library ``logging`` and a plain iterator.

Typical use inside a library function::

    from .progress import get_logger, track

    log = get_logger(__name__)

    def build_mesh(layers):
        log.info("Extruding %d layers", len(layers))
        mesh = TriangleMesh()
        for layer in track(layers, "Extruding panels"):
            mesh.extend(extrude_layer(layer))
        return mesh
"""
from __future__ import annotations

import logging
import os
from typing import Iterable, Iterator, Optional, Sequence, TypeVar

T = TypeVar("T")

try:
    from rich.console import Console
    from rich.logging import RichHandler
    from rich.progress import (
        BarColumn,
        MofNCompleteColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeElapsedColumn,
    )

    _HAVE_RICH = True
except ImportError:  # pragma: no cover - fallback keeps the core importable
    _HAVE_RICH = False

# A single shared console (stderr, so it never pollutes piped STL/SVG on stdout).
_console = Console(stderr=True) if _HAVE_RICH else None


# --------------------------------------------------------------------------- #
# Quiet toggle
# --------------------------------------------------------------------------- #

def _env_quiet() -> bool:
    return os.environ.get("SCULPTURE_QUIET", "").strip().lower() not in (
        "", "0", "false", "no",
    )


_quiet = _env_quiet()


def set_quiet(quiet: bool) -> None:
    """Globally enable/disable progress bars (logging still emits)."""
    global _quiet
    _quiet = quiet


def _bars_enabled() -> bool:
    if not _HAVE_RICH or _quiet:
        return False
    # rich already no-ops animation off a TTY, but skipping the bar entirely
    # keeps non-interactive logs clean.
    return _console is not None and _console.is_terminal


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

_ROOT_NAME = "sculpture"
_logger_configured = False


def get_logger(name: str = _ROOT_NAME) -> logging.Logger:
    """Return a library logger, configuring the shared handler once.

    Level comes from ``SCULPTURE_LOG_LEVEL`` (default ``INFO``).  All library
    modules call ``get_logger(__name__)``; handlers live on the ``sculpture``
    root so configuration happens exactly once.
    """
    global _logger_configured
    if not _logger_configured:
        level_name = os.environ.get("SCULPTURE_LOG_LEVEL", "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)
        if _HAVE_RICH:
            handler: logging.Handler = RichHandler(
                console=_console,
                show_time=False,
                show_path=False,
                markup=True,
                rich_tracebacks=True,
            )
            handler.setFormatter(logging.Formatter("%(message)s"))
        else:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        root = logging.getLogger(_ROOT_NAME)
        root.handlers.clear()
        root.addHandler(handler)
        root.setLevel(level)
        root.propagate = False
        _logger_configured = True
    return logging.getLogger(name)


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #

def _make_progress() -> "Progress":
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=_console,
        transient=False,
    )


def track(
    sequence: Sequence[T] | Iterable[T],
    description: str,
    total: Optional[int] = None,
) -> Iterator[T]:
    """Iterate ``sequence`` while driving a single styled progress bar.

    Falls back to a plain iterator when rich is unavailable, output is not a
    TTY, or bars are silenced via :func:`set_quiet` / ``SCULPTURE_QUIET``.
    """
    if total is None:
        try:
            total = len(sequence)  # type: ignore[arg-type]
        except TypeError:
            total = None

    if not _bars_enabled():
        yield from sequence
        return

    with _make_progress() as progress:
        task = progress.add_task(description, total=total)
        for item in sequence:
            yield item
            progress.advance(task)
