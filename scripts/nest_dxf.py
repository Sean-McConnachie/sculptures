#!/usr/bin/env python3
"""Nest a directory of DXF cut outlines onto one rectangular sheet.

Thin CLI wrapper around :mod:`sculpture.nest` — see that module for the
library API.  Lengths accept unit suffixes (``1.2m`` == ``1200`` mm)::

    uv run python scripts/nest_dxf.py output/wave_parabola/default/layers --preview
"""
import os
import sys

# Make the `sculpture` package importable when run as a plain script.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sculpture.nest import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
