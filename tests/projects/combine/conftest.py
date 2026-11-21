from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from .world import RecordWorld


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def record_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_registry: Any) -> RecordWorld:
    """The projects of a db test on the migrated database, empty at the start of each test (the
    projects and their slugs of an earlier test of the file are gone; db tests only)."""
    return RecordWorld(tmp_path, monkeypatch, pg_registry)
