"""The 2-D canvas medium: the brief artists get, and the sandbox their code runs in.

Every piece is a Python module defining ``render(width, height, seed)`` that
returns a 1024 x 1024 image (see :mod:`arena._sandbox`).  Same canvas for every
entry, so the judge always compares like with like.

Layers of protection, outermost first (none is a security boundary on its own):

1. a static check: imports from an allowlist only, no file/exec/introspection
   builtins, no dunder attributes;
2. ``unshare -rn``: a user + network namespace, so no network at all;
3. ``nice -n 10`` + CPU/memory/file-size rlimits + a wall-clock timeout
   (this box serves live sites);
4. an audit hook inside the child that refuses file writes, process spawning,
   sockets and native-library loading.
"""
from __future__ import annotations

import ast
import io
import os
import resource
import shutil
import subprocess
import sys
from dataclasses import dataclass

WIDTH = HEIGHT = 1024
CPU_SECONDS = 90  # rlimit; the brief asks for well under this
WALL_SECONDS = 150
MEMORY_BYTES = 3 * 1024**3

ALLOWED_MODULES = {
    "math", "cmath", "random", "colorsys", "itertools", "functools", "collections",
    "heapq", "bisect", "statistics", "dataclasses", "typing", "fractions", "decimal",
    "numpy", "PIL",
}
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit",
}
ALLOWED_DUNDERS = {"__init__", "__name__", "__call__", "__len__", "__iter__", "__next__",
                   "__getitem__", "__setitem__", "__post_init__", "__repr__", "__eq__",
                   "__lt__", "__hash__", "__array__"}
FORBIDDEN_ATTRS = {
    # numpy / PIL file and process I/O
    "save", "savez", "savez_compressed", "savetxt", "load", "loadtxt", "genfromtxt",
    "fromfile", "tofile", "memmap", "open", "show", "ctypeslib", "f2py", "testing",
    "system", "popen", "environ",
}

_SANDBOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_sandbox.py")

BRIEF = f"""\
THE CANVAS (identical for every entry)
- A single static image, exactly {WIDTH} x {HEIGHT} pixels, RGB. No animation, no
  interactivity, no external files, photos, fonts or network: everything is computed.
- The art is a Python 3.13 module that defines

      def render(width: int, height: int, seed: int):
          ...  # return a PIL.Image.Image of size (width, height), or a numpy array
               # (height, width, 3) as uint8 or as floats in 0..1

  It is called once as render({WIDTH}, {HEIGHT}, seed). Output must be deterministic for
  a given seed (seed numpy.random.default_rng(seed) / random.Random(seed)).
- Allowed imports ONLY: {", ".join(sorted(ALLOWED_MODULES))} (and their submodules,
  e.g. PIL.Image, PIL.ImageDraw, PIL.ImageFilter, numpy.fft). Nothing else.
- Forbidden: open/exec/eval/compile/getattr/globals and similar builtins, dunder attribute
  access (other than __init__ and the like), any file, process or network access, saving
  the image yourself. The harness saves what render() returns.
- Budget: one CPU core, must finish in under 60 seconds and 2 GB of memory. Prefer
  vectorised numpy over per-pixel Python loops (a 1024x1024 Python loop is too slow).
- Craft: draw at 2x-4x and downsample with Image.LANCZOS (or compute in float) for clean
  antialiased edges; use the whole canvas deliberately; no stray artifacts.
- Pillow 12 and numpy 2 are installed. ImageFont.load_default(size=N) is the only font."""


# What proposers and judges need to know about the canvas (no code contract).
PROPOSAL_BRIEF = f"""\
- One static image, exactly {WIDTH} x {HEIGHT} pixels, RGB, identical for every entry. No
  animation or interaction.
- Computed from nothing by one Python module using only numpy, Pillow and the standard
  library's maths modules: no photos, external files, downloaded data or fonts (Pillow's
  default font is the only one), no network, no machine-learning models.
- Budget: one CPU core, under 60 seconds and 2 GB of memory, deterministic for a seed. Heavy
  per-pixel Python loops are too slow; vectorised numpy, Pillow drawing at 2-4x supersampling,
  FFTs, cellular automata, particle systems of modest size, iterated maps and simulations on
  coarser grids are all fine."""


@dataclass
class RenderResult:
    ok: bool
    png: bytes = b""
    error: str = ""
    seconds: float = 0.0
    stats: dict | None = None


def check_source(source: str) -> list[str]:
    """Static checks; returns a list of problems (empty = OK)."""
    try:
        tree = ast.parse(source, "art.py")
    except SyntaxError as e:
        return [f"SyntaxError: {e.msg} (line {e.lineno})"]
    problems: list[str] = []
    has_render = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_MODULES:
                    problems.append(f"line {node.lineno}: import {a.name} is not allowed")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if node.level or mod not in ALLOWED_MODULES:
                problems.append(f"line {node.lineno}: from {node.module} import ... is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"line {node.lineno}: {node.id} is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS:
                problems.append(f"line {node.lineno}: attribute {node.attr} is not allowed")
            elif node.attr in FORBIDDEN_ATTRS:
                problems.append(f"line {node.lineno}: .{node.attr} is not allowed "
                                "(no file, process or display I/O; return the image instead)")
        elif isinstance(node, ast.FunctionDef) and node.name == "render" and node in tree.body:
            has_render = True
    if not has_render:
        problems.append("no top-level def render(width, height, seed)")
    return sorted(set(problems))


def _limits() -> None:
    os.setsid()
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_SECONDS, CPU_SECONDS + 5))
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_BYTES, MEMORY_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _have_netns() -> bool:
    if not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


_NETNS: bool | None = None


def render(art_path: str, seed: int = 1, width: int = WIDTH, height: int = HEIGHT) -> RenderResult:
    """Run ``art_path`` in the sandbox and return the PNG (or the error)."""
    import time

    global _NETNS
    with open(art_path, encoding="utf-8") as f:
        problems = check_source(f.read())
    if problems:
        return RenderResult(False, error="Static check failed:\n" + "\n".join(problems))
    if _NETNS is None:
        _NETNS = _have_netns()
        if not _NETNS:
            print("arena: warning: `unshare -rn` unavailable; art runs WITHOUT network isolation",
                  file=sys.stderr)
    cmd = [sys.executable, "-I", "-B", _SANDBOX, os.path.abspath(art_path), str(width), str(height), str(seed)]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "10", *cmd]
    if _NETNS:
        cmd = ["unshare", "-rn", *cmd]
    env = {"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8"}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=WALL_SECONDS, env=env,
                              cwd=os.path.dirname(os.path.abspath(art_path)), preexec_fn=_limits)
    except subprocess.TimeoutExpired:
        return RenderResult(False, error=f"Timed out after {WALL_SECONDS} s wall clock "
                            "(too slow: vectorise with numpy, lower supersampling).",
                            seconds=time.monotonic() - t0)
    secs = time.monotonic() - t0
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", "replace").strip()
        if proc.returncode in (-9, -24, 137, 152) and not err:
            err = f"Killed (CPU limit {CPU_SECONDS} s or memory limit {MEMORY_BYTES >> 30} GB)."
        tail = "\n".join(err.splitlines()[-25:])
        return RenderResult(False, error=f"render failed (exit {proc.returncode}):\n{tail}", seconds=secs)
    try:
        stats = image_stats(proc.stdout)
    except Exception as e:  # noqa: BLE001 - any decode failure is a render failure
        return RenderResult(False, error=f"output is not a valid PNG: {e}", seconds=secs)
    if stats["luma_std"] < 2.0:
        return RenderResult(False, error=f"the image is essentially blank (luminance std "
                            f"{stats['luma_std']:.2f}); check the drawing code.", seconds=secs, stats=stats)
    return RenderResult(True, png=proc.stdout, seconds=secs, stats=stats)


def image_stats(png: bytes) -> dict:
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(png))
    img.load()
    if img.size != (WIDTH, HEIGHT):
        raise ValueError(f"size {img.size} != {(WIDTH, HEIGHT)}")
    small = np.asarray(img.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float64)
    luma = small @ np.array([0.2126, 0.7152, 0.0722])
    q = (small // 16).astype(np.int64)
    colours = len(np.unique(q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]))
    return {"luma_mean": round(float(luma.mean()), 2), "luma_std": round(float(luma.std()), 2),
            "colours_4bit": colours}
