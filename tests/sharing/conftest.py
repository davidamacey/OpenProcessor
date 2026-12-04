"""Fixtures of the sharing tests: the library world of the exclusion tests and the helper directories of the
database tier (``tests/library`` and ``tests/db`` hold seed modules that tests import by bare name)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from src.services.sharing import guard


for _directory in ('library', 'db'):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / _directory))
sys.path.insert(0, str(Path(__file__).resolve().parent))


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """The eight-photo library of the exclusion tests (database tier)."""
    from _exclusion_worlds import make_world

    return make_world(pg)


@pytest.fixture
def served_real(monkeypatch: pytest.MonkeyPatch, bound_async_engine: Any) -> None:
    """The registry and the config store are the test's; the share rule is read for real."""
    from _share_registry import ConfigStore, Registry

    monkeypatch.setattr(guard, 'get_project_registry', Registry)
    monkeypatch.setattr('src.services.config_store.get_config_store', ConfigStore)


@pytest.fixture
def super_conn(pg: Any):
    """A superuser connection past row security, for the rows a test arranges and the rows it checks."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


@pytest.fixture
def shared(world: dict[str, Any], served_real: None, super_conn: Any) -> Any:
    from _share_world import make_share

    return make_share(world, super_conn)
