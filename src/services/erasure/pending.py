"""The one write of the erasure file steps that is not a file: clearing finished entries from a job row."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import erasure as repo
from src.db.repos.erasure import JobRow
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable


async def clear_in(project_id: uuid.UUID, row: JobRow, done: Iterable[str], removed: int) -> JobRow:
    async with async_session_factory()() as session, project_tx(session, project_id):
        pending, counts = await repo.clear_pending(session, project_id, row.id, list(done), removed)
    return JobRow(row.id, row.project_id, row.state, counts, pending)
