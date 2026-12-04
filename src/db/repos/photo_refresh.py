"""The statements of a photo refresh and its backfill (``docs/design/changed_file_same_photo_plan.md`` sections 4 to 8).

Every function takes a session already inside ``project_tx`` and never commits. Each statement is a module constant so
the plan test reads the very text the code sends (``tests/db/test_photo_refresh_plans.py``); the index each one uses:

* ``FOLDER_FILES_SQL``: the ``done`` files of the project's folder sources in the queue's primary-key order,
  ``pk_ingest_source_files``; the project's sources by ``uq_ingest_sources_project_id_name``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.sql.elements import TextClause


@dataclass(frozen=True)
class IngestedFile:
    """One ``done`` row of a folder source's ingest queue: the file's key (path, then the version) and the photo
    it made, as the 32 hex digits of the wire id."""

    source_id: uuid.UUID
    file_key: str
    image_id: str
    updated_at: dt.datetime


FOLDER_FILES_SQL: TextClause = text(
    'SELECT f.source_id, f.file_key, f.image_id, f.updated_at FROM ingest_sources s '
    'JOIN ingest_source_files f ON f.source_id = s.id '
    "WHERE s.project_id = :project AND s.kind = 'folder' AND f.status = 'done' "
    'AND f.image_id IS NOT NULL AND f.source_id >= :after_source '
    'AND (f.source_id > :after_source OR f.file_key > :after_file) '
    'ORDER BY f.source_id, f.file_key LIMIT :n'
)


async def folder_files_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    after: tuple[uuid.UUID, str],
    limit: int,
) -> list[IngestedFile]:
    """The next ``done`` files of the project's folder sources after ``after`` (``(source_id, file_key)``, the
    primary key of ``ingest_source_files``), in key order: a keyset page, never ``OFFSET`` (written as
    ``a >= :a AND (a > :a OR b > :b)``: the first condition is the index's range, the row comparison is not an index
    condition under row-level security)."""
    rows = await session.execute(
        FOLDER_FILES_SQL,
        {'project': project_id, 'after_source': after[0], 'after_file': after[1], 'n': limit},
    )
    return [IngestedFile(r.source_id, r.file_key, r.image_id, r.updated_at) for r in rows]
