#!/usr/bin/env python3
"""Fetch the points-of-interest data set the place job names landmarks from.

The command line of ``src/services/library/points_fetch.py`` (read its docstring for what is fetched and checked):

    fetch_points.py --out DIR [--release 2026-11-18.0] [--countries FR,DE] [--base-url URL]
"""

from __future__ import annotations

import sys
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.services.library.points_fetch import main


if __name__ == '__main__':
    sys.exit(main())
