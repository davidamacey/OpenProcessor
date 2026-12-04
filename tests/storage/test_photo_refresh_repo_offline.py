"""The folder files page with no database: what the statement says and what a call sends.

``tests/db/test_photo_refresh_plans.py`` reads its plan (pending the wave run).
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import photo_refresh as repo


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

PROJECT = uuid.UUID('00000000-0000-0000-0000-0000000000aa')
NOW = dt.datetime(2026, 12, 4, tzinfo=dt.UTC)


class _Session:
    """Records each statement and its parameters; answers ``rows`` to a read."""

    def __init__(self, rows: list[Any] | None = None) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []
        self.rows = rows or []

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> Any:
        self.calls.append((statement, params or {}))
        return list(self.rows)


def _db(session: _Session) -> AsyncSession:
    return cast('AsyncSession', session)


@pytest.mark.asyncio
async def test_the_folder_files_page_is_a_keyset_after_the_last_key() -> None:
    row = SimpleNamespace(
        source_id=uuid.UUID(int=1), file_key='/a\x1f1:2', image_id='ab' * 16, updated_at=NOW
    )
    session = _Session([row])
    after = (uuid.UUID(int=0), '')

    page = await repo.folder_files_page(_db(session), PROJECT, after, 500)

    assert page == [repo.IngestedFile(uuid.UUID(int=1), '/a\x1f1:2', 'ab' * 16, NOW)]
    params = session.calls[0][1]
    assert (params['after_source'], params['after_file'], params['n']) == (after[0], '', 500)
    text = str(repo.FOLDER_FILES_SQL)
    assert 'OFFSET' not in text
    assert (
        'f.source_id >= :after_source AND (f.source_id > :after_source OR f.file_key > :after_file)'
        in text
    )
    assert 'ORDER BY f.source_id, f.file_key LIMIT :n' in text
