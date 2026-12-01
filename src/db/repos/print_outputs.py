"""``print_outputs``: the files a print document's exports make, as the export, the sweep and the routes read and
write them.

Every function takes a session already inside a project transaction (``project_tx`` or a job's own session) and
never commits. The statements are module constants named after the statement of ``INTERFACE.md`` section 4 they
serve; ``tests/db/test_prints_plans.py`` reads each plan as the application role.

* P5 ``NEWEST_OUTPUT_SQL``: ``ix_print_outputs_document``.
* P6 ``OUTPUT_FILES_SQL``: ``ix_print_outputs_file``, a keyset walk of the done outputs that still have a file.
* ``DOCUMENT_FILES_SQL``: ``ix_print_outputs_document``, the files of one document before it is deleted.
* ``SWEEP_FACTS_SQL``: the primary key of ``print_documents`` for the documents of one page of the sweep's walk,
  and for each the newest done output through ``ix_print_outputs_document``. One statement for the whole page,
  never one per output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class OutputRow:
    """One output of a document."""

    output_key: int
    output_id: str
    media: str
    status: str
    layout_revision: int
    output_key_store: str | None
    size_bytes: int | None
    page_count: int | None
    report: dict[str, Any] | None
    job_id: uuid.UUID | None
    created_at: dt.datetime
    file_deleted_at: dt.datetime | None


@dataclass(frozen=True)
class OutputFile:
    """A done output that still has its file: the sweep's walk."""

    output_key: int
    print_key: int
    layout_revision: int
    output_key_store: str


@dataclass(frozen=True)
class SweepFacts:
    """A document as the sweep judges its outputs: how many photos it was made of, and which output is
    its newest done one (``None`` while it has none)."""

    n_photos: int
    newest_done: int | None


SWEEP_FACTS_SQL = text(
    'SELECT d.print_key, d.n_photos, ('
    'SELECT max(o.output_key) FROM print_outputs o '
    "WHERE o.print_key = d.print_key AND o.status = 'done') AS newest_done "
    'FROM print_documents d '
    'WHERE d.project_id = :project AND d.print_key = ANY(CAST(:keys AS bigint[]))'
)


async def sweep_facts(
    session: AsyncSession, project: uuid.UUID, print_keys: Sequence[int]
) -> dict[int, SweepFacts]:
    """``print_key -> facts`` of the documents (a key with no document is absent)."""
    if not print_keys:
        return {}
    rows = await session.execute(
        SWEEP_FACTS_SQL, {'project': project, 'keys': sorted(set(print_keys))}
    )
    return {r.print_key: SweepFacts(r.n_photos, r.newest_done) for r in rows}


NEWEST_OUTPUT_SQL = text(
    'SELECT output_key, output_id, media, status, layout_revision, output_key_store, size_bytes, '
    'page_count, report, job_id, created_at, file_deleted_at FROM print_outputs '
    'WHERE project_id = :project AND print_key = :key ORDER BY output_key DESC LIMIT 1'
)
"""P5, the newest output of a document: ``ix_print_outputs_document``."""

OUTPUT_FILES_SQL = text(
    'SELECT output_key, print_key, layout_revision, output_key_store FROM print_outputs '
    "WHERE project_id = :project AND status = 'done' AND file_deleted_at IS NULL "
    'AND output_key > :after ORDER BY output_key LIMIT :limit'
)
"""P6, the done outputs that still have a file, a keyset walk: the partial index ``ix_print_outputs_file``."""

DOCUMENT_FILES_SQL = text(
    'SELECT output_key_store FROM print_outputs WHERE print_key = :key AND file_deleted_at IS NULL '
    'AND output_key_store IS NOT NULL'
)
"""The files of one document's outputs, read before the document is deleted: ``ix_print_outputs_document``."""


_INSERT_OUTPUT_SQL = text(
    'INSERT INTO print_outputs (project_id, print_key, layout_revision, media, status, job_id) '
    "VALUES (:project, :key, :revision, :media, 'queued', :job_id) RETURNING output_key, output_id"
)
_RUNNING_OUTPUT_SQL = text(
    "UPDATE print_outputs SET status = 'running' WHERE output_key = :key "
    "AND status IN ('queued', 'running') RETURNING output_key"
)
_DONE_OUTPUT_SQL = text(
    "UPDATE print_outputs SET status = 'done', output_key_store = :store, size_bytes = :size, "
    "page_count = :pages, report = CAST(:report AS jsonb) WHERE output_key = :key AND status = 'running' "
    'RETURNING output_key'
)
_FAILED_OUTPUT_SQL = text(
    "UPDATE print_outputs SET status = 'failed', report = CAST(:report AS jsonb) "
    "WHERE output_key = :key AND status IN ('queued', 'running')"
)
_SWEPT_OUTPUT_SQL = text(
    'UPDATE print_outputs SET file_deleted_at = now() WHERE output_key = ANY(CAST(:keys AS bigint[])) '
    "AND status = 'done' AND file_deleted_at IS NULL RETURNING output_key"
)


async def newest_output(
    session: AsyncSession, project: uuid.UUID, print_key: int
) -> OutputRow | None:
    """P5: the newest output of the document, or ``None`` before the first export."""
    row = (
        await session.execute(NEWEST_OUTPUT_SQL, {'project': project, 'key': print_key})
    ).one_or_none()
    if row is None:
        return None
    return OutputRow(
        row.output_key, str(row.output_id), row.media, row.status, row.layout_revision,
        row.output_key_store, row.size_bytes, row.page_count, row.report, row.job_id,
        row.created_at, row.file_deleted_at,
    )  # fmt: skip


async def output_files_of(session: AsyncSession, print_key: int) -> list[str]:
    """The store keys of the files the document's outputs still have."""
    rows = await session.execute(DOCUMENT_FILES_SQL, {'key': print_key})
    return [r.output_key_store for r in rows]


async def insert_output(
    session: AsyncSession,
    project: uuid.UUID,
    print_key: int,
    *,
    layout_revision: int,
    media: str,
    job_id: uuid.UUID,
) -> tuple[int, str]:
    """An output waiting for its export job: ``(output_key, output_id)``."""
    row = (
        await session.execute(
            _INSERT_OUTPUT_SQL,
            {
                'project': project,
                'key': print_key,
                'revision': layout_revision,
                'media': media,
                'job_id': job_id,
            },
        )
    ).one()
    return row.output_key, str(row.output_id)


async def mark_output_running(session: AsyncSession, output_key: int) -> bool:
    """``queued`` or ``running`` becomes ``running``; ``False`` when the output ended or is gone."""
    return (await session.execute(_RUNNING_OUTPUT_SQL, {'key': output_key})).first() is not None


async def mark_output_done(
    session: AsyncSession,
    output_key: int,
    *,
    store_key: str,
    size_bytes: int,
    page_count: int,
    report: str,
) -> bool:
    """The file is stored: ``running`` becomes ``done``; ``False`` when the row is gone or ended."""
    done = await session.execute(
        _DONE_OUTPUT_SQL,
        {
            'key': output_key,
            'store': store_key,
            'size': size_bytes,
            'pages': page_count,
            'report': report,
        },
    )
    return done.first() is not None


async def mark_output_failed(session: AsyncSession, output_key: int, *, report: str) -> None:
    """An export that did not finish: ``queued`` or ``running`` becomes ``failed`` with its ``report``."""
    await session.execute(_FAILED_OUTPUT_SQL, {'key': output_key, 'report': report})


async def output_files_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[OutputFile]:
    """P6: the done outputs with a file after ``after`` in key order, the sweep's keyset walk."""
    rows = await session.execute(
        OUTPUT_FILES_SQL, {'project': project, 'after': after, 'limit': limit}
    )
    return [
        OutputFile(r.output_key, r.print_key, r.layout_revision, r.output_key_store) for r in rows
    ]


async def mark_outputs_swept(session: AsyncSession, output_keys: Sequence[int]) -> list[int]:
    """Outputs whose file was deleted: ``file_deleted_at`` is set. The keys it changed."""
    if not output_keys:
        return []
    rows = await session.execute(_SWEPT_OUTPUT_SQL, {'keys': sorted(set(output_keys))})
    return [r.output_key for r in rows]
