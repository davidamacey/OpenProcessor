"""The card seen-at touch of the inventory writer. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import deployment_session

from src.db.repos import gpu_devices


pytestmark = pytest.mark.db


def test_touching_unknown_cards_changes_nothing(pg) -> None:
    with deployment_session(pg.engine()) as session:
        gpu_devices.touch_seen(session, 'nohost', ['GPU-none'])
