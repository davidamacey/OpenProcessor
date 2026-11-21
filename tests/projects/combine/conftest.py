from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from .record_world import RecordWorld
from .world import World


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    return World(tmp_path, monkeypatch)


@pytest.fixture
def record_world(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_env: Any, bound_async_engine: Any
) -> RecordWorld:
    """The projects of a db test on the migrated database (needs ``pg_env``: db tests only)."""
    return RecordWorld(tmp_path, monkeypatch, pg_env)
