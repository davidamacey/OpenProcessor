#!/usr/bin/env python3
"""Fetch the GeoNames place data and load it into ``geo_places`` (what the installer runs).

Runs ``scripts/library/fetch_geonames.py`` into a temporary directory and loads it with
``src.services.library.places_load``: the same two steps by hand, in one command. The data is
GeoNames (https://www.geonames.org/), licence Creative Commons Attribution 4.0
(https://creativecommons.org/licenses/by/4.0/), credited in ``ATTRIBUTION.md``; the download is the
``cities500`` set, the admin code files, the country list and outlines and the alternate names of
https://download.geonames.org/export/dump/ (about 250 MB; the alternate names are 0.2 GB of it).

    python -m scripts.library.install_places           # loaded data set: only brings the curated names up to date
    python -m scripts.library.install_places --force   # fetch and load again (a newer GeoNames set)

Exit codes: 0 loaded or already loaded, 1 not loaded (the server could not be reached or the files
were not GeoNames; the message starts with ``places: not loaded``), 2 a bad option.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from sqlalchemy.exc import SQLAlchemyError

from scripts.datasets._common import FetchError
from scripts.library import fetch_geonames
from src.db.engine import run_with_engine
from src.services.library import places_load
from src.services.projects.script_binding import bind_script_actor


if TYPE_CHECKING:
    from collections.abc import Coroutine
    from typing import Any


def _with_engine[T](work: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(run_with_engine(work, 'op-places-install', one_shot=True))


def run(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--force', action='store_true', help='fetch and load a loaded data set again'
    )
    args = parser.parse_args(argv)
    bind_script_actor('install places')
    try:
        version = _with_engine(places_load.loaded_version())
        if version is not None and not args.force:
            changed = _with_engine(places_load.refresh_curated_aliases())
            note = f'; curated place names updated ({changed})' if changed else ''
            print(f'places: loaded ({version}){note}')
            return 0
        with tempfile.TemporaryDirectory(prefix='geonames-') as scratch:
            directory = Path(scratch) / 'geonames'
            fetch_geonames.main(['--out', str(directory)])
            done = _with_engine(places_load.load(directory))
    except (FetchError, places_load.PlaceDataError, SQLAlchemyError, OSError) as exc:
        print(f'places: not loaded: {exc}', file=sys.stderr)
        return 1
    print(f'places: loaded {json.dumps(done, sort_keys=True)}')
    return 0


if __name__ == '__main__':
    sys.exit(run())
