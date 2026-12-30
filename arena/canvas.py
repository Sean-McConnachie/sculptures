"""The 2-D canvas medium: the brief artists get, and the sandbox their code runs in.

Every piece is a Python module defining ``render(width, height, seed)`` that
returns a square image (see :mod:`arena._sandbox`).  Same canvas for every entry
of a tournament, so the judge always compares like with like.  A canvas is 1024
units wide; the config's ``resolution`` says how many pixels that is (1024 in
iterations 1-3, 4096 since iteration 4).

Layers of protection, outermost first (none is a security boundary on its own):

1. a static check: imports from an allowlist only, no file/exec/introspection
   builtins, no dunder attributes;
2. ``unshare -rn``: a user + network namespace, so no network at all;
3. one render at a time, ``nice -n 19``, a 1.5 GB no-swap memory scope, oom_score_adj 1000,
   CPU/address-space/file-size rlimits and a wall-clock timeout (this box serves live sites);
4. an audit hook inside the child that refuses file writes, process spawning,
   sockets and native-library loading.
"""
from __future__ import annotations

import ast
import io
import os
import resource
import time
import shutil
import subprocess
import sys
from dataclasses import dataclass

UNITS = 1024                      # canvas units: proposals give positions and sizes in these
WIDTH = HEIGHT = UNITS
# Box etiquette (/srv/dev/AGENTS.md rule 9 and the owner's exception for light art renders,
# 2026-12-02): renders do NOT take the shared heavy-job lock. Instead they run one at a time
# (our own lock), capped at 1.5 GB with no swap, at nice 19, with oom_score_adj 1000 so the
# kernel kills a render before anyone else's job.
# Renders above LIGHT_SIZE need more than that, so they take the general rule-9 route: the shared
# heavy-job lock and a 4 GB scope.
LIGHT_SIZE = 2048
RENDER_LOCK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "arena", ".render.lock")
LOCK_WAIT_SECONDS = 60 * 60
HEAVY_LOCK = "/srv/dev/.heavy.lock"      # shared with the other agents: never created or deleted here


@dataclass(frozen=True)
class Limits:
    cpu: int                # seconds, rlimit; the brief asks for well under this
    wall: int               # seconds, counted once the lock is held
    address_space: int      # bytes, rlimit; resident memory is capped by the scope
    memory: str
    swap: str
    label: str
    lock: str

    @property
    def scope(self) -> list[str]:
        return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={self.memory}",
                "-p", f"MemorySwapMax={self.swap}"]


LIGHT = Limits(90, 150, 3 * 1024**3, "1536M", "0", "1.5 GB", RENDER_LOCK)
HEAVY = Limits(600, 900, 8 * 1024**3, "4G", "1G", "4 GB", HEAVY_LOCK)


def limits_for(width: int, height: int) -> Limits:
    return LIGHT if max(width, height) <= LIGHT_SIZE else HEAVY


LOCK_TIMEOUT_EXIT = 75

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

def brief(res: int = UNITS) -> str:
    """The code contract for whoever builds a piece."""
    k = res // UNITS
    scale = "" if k == 1 else f"""\
- The layout is in canvas units: {UNITS} units across, so 1 unit = {k} pixels at full size (s = width / {UNITS}).
  Every size, radius, line width, blur and grid step scales with s; render() must give the same
  picture, only coarser, at {UNITS} x {UNITS} (visitors run it at that size in their browser, in
  under a minute). Seeded placement must not depend on the pixel count.
- Real detail at full size: compute shapes, lines, textures and grain at the final resolution. A
  simulation may run on a coarser grid, but re-derive its edges and fine structure at full
  resolution; a picture that is only a smaller one enlarged is not finished.
"""
    budget = "60 seconds and 1.5 GB" if k == 1 else "8 minutes and 3.5 GB"
    over = "2x-4x" if k == 1 else "1.5x-2x (in tiles or strips, to stay inside memory)"
    return f"""\
THE CANVAS (identical for every entry)
- A single static image, exactly {res} x {res} pixels, RGB. No animation, no
  interactivity, no external files, photos, fonts or network: everything is computed.
- The art is a Python 3.13 module that defines

      def render(width: int, height: int, seed: int):
          ...  # return a PIL.Image.Image of size (width, height), or a numpy array
               # (height, width, 3) as uint8 or as floats in 0..1

  It is called once as render({res}, {res}, seed). Output must be deterministic for
  a given seed (seed numpy.random.default_rng(seed) / random.Random(seed)).
- Allowed imports ONLY: {", ".join(sorted(ALLOWED_MODULES))} (and their submodules,
  e.g. PIL.Image, PIL.ImageDraw, PIL.ImageFilter, numpy.fft). Nothing else.
- Forbidden: open/exec/eval/compile/getattr/globals and similar builtins, dunder attribute
  access (other than __init__ and the like), any file, process or network access, saving
  the image yourself. The harness saves what render() returns.
{scale}- Budget: one CPU core, must finish in under {budget} of memory. Prefer
  vectorised numpy over per-pixel Python loops (a 1024x1024 Python loop is too slow).
- Craft: draw at {over} and downsample with Image.LANCZOS (or compute in float) for clean
  antialiased edges; use the whole canvas deliberately; no stray artifacts.
- Pillow 12 and numpy 2 are installed. ImageFont.load_default(size=N) is the only font."""


# What proposers and judges need to know about the canvas (no code contract).
def proposal_brief(res: int = UNITS) -> str:
    k = res // UNITS
    scale = "" if k == 1 else f"""\
- Positions and sizes are in canvas units: the canvas is {UNITS} units wide and high, and every "px"
  or coordinate in a proposal means these units. At full size 1 unit = {k} pixels.
- It is seen whole, as a thumbnail, and from very close: a visitor can zoom in to every pixel. So
  detail down to a quarter of a unit is visible and counts, and areas that are merely enlarged,
  soft or empty up close count against a piece.
"""
    budget = "60 seconds and 1.5 GB" if k == 1 else "8 minutes and 3.5 GB"
    over2 = "2-4x" if k == 1 else "up to 2x"
    return f"""\
- One static image, exactly {res} x {res} pixels, RGB, identical for every entry. No
  animation or interaction.
{scale}- Computed from nothing by one Python module using only numpy, Pillow and the standard
  library's maths modules: no photos, external files, downloaded data or fonts (Pillow's
  default font is the only one), no network, no machine-learning models.
- Budget: one CPU core, under {budget} of memory, deterministic for a seed. Heavy
  per-pixel Python loops are too slow; vectorised numpy, Pillow drawing at {over2} supersampling,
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


def _limits(lim: Limits) -> None:
    os.setsid()
    try:  # raising one's own OOM score needs no privileges: renders die first under pressure
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except OSError:
        pass
    resource.setrlimit(resource.RLIMIT_CPU, (lim.cpu, lim.cpu + 5))
    resource.setrlimit(resource.RLIMIT_AS, (lim.address_space, lim.address_space))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _user_env() -> dict:
    """What `systemd-run --user` needs to reach the user manager."""
    return {k: os.environ[k] for k in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS") if k in os.environ}


def _have_scope() -> bool:
    if not shutil.which("systemd-run"):
        return False
    try:
        return subprocess.run(["systemd-run", "--user", "--scope", "-q", "true"], capture_output=True, timeout=20,
                              env={"PATH": "/usr/bin:/bin", **_user_env()}).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _have_netns() -> bool:
    if not shutil.which("unshare"):
        return False
    try:
        return subprocess.run(["unshare", "-rn", "true"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


_NETNS: bool | None = None
_SCOPE: bool | None = None


def render(art_path: str, seed: int = 1, width: int = WIDTH, height: int = HEIGHT) -> RenderResult:
    """Run ``art_path`` in the sandbox and return the PNG (or the error)."""

    global _NETNS, _SCOPE
    lim = limits_for(width, height)
    with open(art_path, encoding="utf-8") as f:
        problems = check_source(f.read())
    if problems:
        return RenderResult(False, error="Static check failed:\n" + "\n".join(problems))
    if _NETNS is None:
        _NETNS = _have_netns()
        if not _NETNS:
            print("arena: warning: `unshare -rn` unavailable; art runs WITHOUT network isolation",
                  file=sys.stderr)
    if _SCOPE is None:
        _SCOPE = _have_scope()
    # Innermost first: sandbox <- unshare (no network) <- timeout (wall clock, counted only
    # once the lock is held) <- nice <- memory-capped scope <- the shared heavy-job lock.
    cmd = [sys.executable, "-I", "-B", _SANDBOX, os.path.abspath(art_path), str(width), str(height), str(seed)]
    if _NETNS:
        cmd = ["unshare", "-rn", *cmd]
    if shutil.which("timeout"):
        cmd = ["timeout", "-k", "5", str(lim.wall), *cmd]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "19", *cmd]
    if _SCOPE:
        cmd = [*lim.scope, *cmd]
    locked = bool(shutil.which("flock"))
    if locked:  # light: one render at a time, across all agents using this checkout; heavy: box-wide
        if lim.lock == RENDER_LOCK:
            os.makedirs(os.path.dirname(RENDER_LOCK), exist_ok=True)
            open(RENDER_LOCK, "a").close()
        elif not os.path.exists(lim.lock):
            return RenderResult(False, error=f"{lim.lock} is missing: ask before rendering at this size.")
        cmd = ["flock", "-w", str(LOCK_WAIT_SECONDS), "-E", str(LOCK_TIMEOUT_EXIT), lim.lock, *cmd]
    env = {"PATH": "/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "LANG": "C.UTF-8", **_user_env()}
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, env=env, cwd=os.path.dirname(os.path.abspath(art_path)),
                              timeout=(LOCK_WAIT_SECONDS if locked else 0) + lim.wall + 60,
                              preexec_fn=lambda: _limits(lim))
    except subprocess.TimeoutExpired:
        return RenderResult(False, error=f"Timed out after {lim.wall} s wall clock "
                            "(too slow: vectorise with numpy, lower supersampling).",
                            seconds=time.monotonic() - t0)
    err = proc.stderr.decode("utf-8", "replace").strip()
    secs = _sandbox_seconds(err, time.monotonic() - t0)
    _log_render(art_path, proc.returncode, secs, time.monotonic() - t0)
    if proc.returncode == LOCK_TIMEOUT_EXIT and locked:
        return RenderResult(False, error=f"Could not start: other jobs held {lim.lock} for {LOCK_WAIT_SECONDS} s.")
    if proc.returncode == 124:
        return RenderResult(False, error=f"Timed out after {lim.wall} s wall clock "
                            "(too slow: vectorise with numpy, lower supersampling).", seconds=secs)
    if proc.returncode != 0:
        if proc.returncode in (-9, -24, 137, 152) and not err:
            err = (f"Killed: over the CPU limit ({lim.cpu} s) or the memory limit ({lim.label}), "
                   "or the box ran short of memory and the kernel stopped this render first. "
                   "Reduce memory (process in chunks, use float32) and render again.")
        tail = "\n".join(line for line in err.splitlines()[-25:] if not line.startswith("arena-sandbox-seconds"))
        return RenderResult(False, error=f"render failed (exit {proc.returncode}):\n{tail}", seconds=secs)
    try:
        stats = image_stats(proc.stdout, (width, height))
    except Exception as e:  # noqa: BLE001 - any decode failure is a render failure
        return RenderResult(False, error=f"output is not a valid PNG: {e}", seconds=secs)
    if stats["luma_std"] < 2.0:
        return RenderResult(False, error=f"the image is essentially blank (luminance std "
                            f"{stats['luma_std']:.2f}); check the drawing code.", seconds=secs, stats=stats)
    return RenderResult(True, png=proc.stdout, seconds=secs, stats=stats)


def _log_render(art_path: str, code: int, secs: float, total: float) -> None:
    """Append one line per render (peak memory, run time, time waiting for the lock) to output/arena/renders.jsonl."""
    import json

    try:
        peak_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        log = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output", "arena", "renders.jsonl")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "art": os.path.relpath(art_path),
                                "exit": code, "run_s": round(secs, 1), "waited_s": round(total - secs, 1),
                                "peak_rss_mb": round(peak_mb)}) + "\n")
    except OSError:
        pass


def _sandbox_seconds(stderr: str, fallback: float) -> float:
    """The sandbox prints its own run time, which excludes waiting for the lock."""
    for line in reversed(stderr.splitlines()):
        if line.startswith("arena-sandbox-seconds "):
            try:
                return float(line.split()[1])
            except (IndexError, ValueError):
                break
    return fallback


def image_stats(png: bytes, size: tuple[int, int] = (WIDTH, HEIGHT)) -> dict:
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(png))
    img.load()
    if img.size != size:
        raise ValueError(f"size {img.size} != {size}")
    small = np.asarray(img.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float64)
    luma = small @ np.array([0.2126, 0.7152, 0.0722])
    q = (small // 16).astype(np.int64)
    colours = len(np.unique(q[..., 0] * 256 + q[..., 1] * 16 + q[..., 2]))
    return {"luma_mean": round(float(luma.mean()), 2), "luma_std": round(float(luma.std()), 2),
            "colours_4bit": colours}
