"""A fake of the settings repository for the processing routes (no database).

It keeps the one behaviour the routes lean on: a single settings revision that every write must present, and one
``put_settings`` call per write, logged. The real row, the lock and the plan are the ``db`` tier's.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from src.db.repos.config_base import RevisionConflictError
from src.db.repos.settings import SettingsRow


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.UUID(int=7)


class FakeSettings:
    """One settings row of the bound project, and a log of what was written."""

    def __init__(self) -> None:
        self.row: SettingsRow | None = None
        self.writes: list[dict[str, Any]] = []
        self.purge_running = False

    def seed(self, **columns: Any) -> None:
        base: dict[str, Any] = {
            'defaults': {},
            'ingest_policy': None,
            'vlm_policy': None,
            'vlm_scope_reps': None,
            'search': None,
            'location_policy': 'store',
            'training_set': None,
            'library': {},
            'processing': None,
            'revision': 1,
        }
        self.row = self._make({**base, **columns})

    @staticmethod
    def _make(columns: dict[str, Any]) -> SettingsRow:
        return SettingsRow(
            project_id=PROJECT, updated_at=dt.datetime.now(dt.UTC), updated_by='test', **columns
        )

    async def get_settings(self, _session: Any, _project: Any, *, for_update: bool = False):
        return self.row

    async def put_settings(
        self,
        _session: Any,
        _project: Any,
        *,
        expected_revision: int,
        changes: dict[str, Any],
        by=None,
    ) -> SettingsRow:
        current = 0 if self.row is None else self.row.revision
        if expected_revision != current:
            raise RevisionConflictError(current)
        self.writes.append(dict(changes))
        columns = {} if self.row is None else {
            f: getattr(self.row, f)
            for f in (
                'defaults', 'ingest_policy', 'vlm_policy', 'vlm_scope_reps', 'search',
                'location_policy', 'training_set', 'library', 'processing', 'video_processing',
            )
        }  # fmt: skip
        if self.row is None:
            columns = {
                'defaults': {}, 'ingest_policy': None, 'vlm_policy': None, 'vlm_scope_reps': None,
                'search': None, 'location_policy': 'store', 'training_set': None, 'library': {},
                'processing': None,
            }  # fmt: skip
        self.row = self._make({**columns, **changes, 'revision': current + 1})
        return self.row

    async def faces_purge_running(self, _session: Any, _project: Any) -> bool:
        return self.purge_running


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield
