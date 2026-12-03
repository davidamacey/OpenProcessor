"""Fixtures of the sharing tests: the library world of the exclusion tests and the helper directories of the
database tier (``tests/library`` and ``tests/db`` hold seed modules that tests import by bare name)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest


for _directory in ('library', 'db'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _directory))


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """The eight-photo library of the exclusion tests (database tier)."""
    from _exclusion_worlds import make_world

    return make_world(pg)


@pytest.fixture
def super_conn(pg: Any):
    """A superuser connection past row security, for the rows a test arranges and the rows it checks."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn
