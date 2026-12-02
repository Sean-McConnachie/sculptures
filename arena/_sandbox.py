"""Render one piece of canvas art inside the sandbox.  Run by :mod:`arena.canvas`.

    python -I -B arena/_sandbox.py ART.py WIDTH HEIGHT SEED   (stdout: PNG bytes)

The parent process already runs this under ``unshare -rn`` (no network), ``nice``,
CPU/memory rlimits and a wall-clock timeout, after a static import check.  Here
we add an audit hook that refuses file writes, process spawning, sockets and
native-library loading before the art code runs.  None of this is a security
boundary against a determined attacker; it keeps model-written code from
touching anything but its own pixels.

The art module must define ``render(width, height, seed)`` returning a
``PIL.Image.Image`` or a numpy array (H x W, H x W x 3 or H x W x 4; uint8, or
float in 0..1).  The PNG goes to stdout, so the art code never needs a file.
"""
from __future__ import annotations

import io
import sys

_BLOCKED_PREFIXES = (
    "os.system", "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "os.forkpty",
    "os.kill", "os.killpg", "os.remove", "os.rmdir", "os.rename", "os.unlink",
    "os.chmod", "os.chown", "os.mkdir", "os.link", "os.symlink", "os.truncate",
    "os.putenv", "os.unsetenv", "os.chdir", "subprocess.", "socket.", "shutil.",
    "ctypes.", "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.", "pty.",
    "sqlite3.", "glob.", "tempfile.",
)
# os.open flags that mean "write" (O_WRONLY | O_RDWR | O_CREAT | O_APPEND | O_TRUNC)
_WRITE_FLAGS = 0o1 | 0o2 | 0o100 | 0o2000 | 0o1000


def _audit(event: str, args: tuple) -> None:
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        flags = args[2] if len(args) > 2 else 0
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & _WRITE_FLAGS
        ):
            raise PermissionError(f"art code may not write files ({args[0]!r})")
        return
    if event.startswith(_BLOCKED_PREFIXES):
        raise PermissionError(f"art code may not use {event}")


def _to_image(obj, width: int, height: int):
    import numpy as np
    from PIL import Image

    if isinstance(obj, Image.Image):
        img = obj
    elif isinstance(obj, np.ndarray):
        arr = obj
        if arr.dtype != np.uint8:
            arr = np.clip(np.nan_to_num(arr.astype(np.float64)), 0.0, 1.0)
            arr = (arr * 255.0 + 0.5).astype(np.uint8)
        if arr.ndim == 2:
            img = Image.fromarray(arr, "L")
        elif arr.ndim == 3 and arr.shape[2] in (3, 4):
            img = Image.fromarray(arr, "RGB" if arr.shape[2] == 3 else "RGBA")
        else:
            raise ValueError(f"render() returned an array of shape {arr.shape}; "
                             "expected (H, W), (H, W, 3) or (H, W, 4)")
    else:
        raise TypeError(f"render() returned {type(obj).__name__}; "
                        "expected a PIL.Image.Image or a numpy array")
    if img.size != (width, height):
        raise ValueError(f"render() returned {img.size[0]}x{img.size[1]}; "
                         f"the canvas is exactly {width}x{height}")
    if img.mode in ("RGBA", "LA", "P", "PA"):
        img = img.convert("RGBA")
        ground = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(ground, img)
    return img.convert("RGB")


def main() -> int:
    import time

    t0 = time.monotonic()
    src_path, width, height, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    with open(src_path, encoding="utf-8") as f:
        source = f.read()
    # Import the allowed libraries before the hook so their own setup is unaffected.
    import colorsys, math, random  # noqa: F401,E401
    import numpy  # noqa: F401
    from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps  # noqa: F401

    png_out = sys.stdout.buffer
    sys.stdout = sys.stderr  # the art's print() goes to the log, not into the PNG
    code = compile(source, "art.py", "exec")
    sys.addaudithook(_audit)
    namespace: dict = {"__name__": "art"}
    exec(code, namespace)
    render = namespace.get("render")
    if not callable(render):
        raise NameError("art.py must define render(width, height, seed)")
    img = _to_image(render(width, height, seed), width, height)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=False)
    png_out.write(buf.getvalue())
    png_out.flush()
    print(f"arena-sandbox-seconds {time.monotonic() - t0:.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
