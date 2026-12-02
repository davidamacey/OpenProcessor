"""The points-of-interest data set's statements: load it whole, read what is loaded.

``geo_points`` is shared reference data (no project, no row-level security), replaced whole by each data
release. :func:`replace_all` deletes the old rows and copies the new ones in the caller's one transaction, so
a reader sees the old set until the new one commits and a failed or cancelled load leaves the old set in place
(``COPY`` is the fast path of https://www.postgresql.org/docs/18/sql-copy.html; psycopg's ``cursor.copy``
streams rows to it, https://www.psycopg.org/psycopg3/docs/basic/copy.html). The nearest-point read of the
place job is :data:`src.db.repos.library_places.NEAREST_POINT`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, UUID, bindparam, text


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

COPY_POINTS = (
    'COPY geo_points (point_id, gers_id, name, kind, lat, lon, dataset_version) FROM STDIN'  # nosec B608  constants only
)
_DELETE_ALL = text('DELETE FROM geo_points')
_VERSION = text('SELECT dataset_version FROM geo_points ORDER BY point_id LIMIT 1')
"""By the primary key, not ``LIMIT 1`` over the heap: a reinstall leaves the old rows dead until autovacuum, and a
sequential walk reads them all (about 350 MB) on every status call, job start and seed."""
_WHICH = text('SELECT gers_id FROM geo_points WHERE gers_id = ANY(:ids)').bindparams(
    bindparam('ids', type_=ARRAY(UUID(as_uuid=True)))
)
ESTIMATE = text(
    "SELECT greatest(reltuples, 0)::bigint AS n FROM pg_class WHERE oid = 'geo_points'::regclass"
)
LAST_INSTALL = text(
    'SELECT id, status, params, progress, error_message FROM jobs '
    "WHERE project_id IS NULL AND kind = 'library_points' ORDER BY created_at DESC LIMIT 1"
)


@dataclass(frozen=True)
class InstallJob:
    job_id: uuid.UUID
    status: str
    params: dict[str, Any]
    progress: dict[str, Any]
    error: str | None


async def loaded_version(session: AsyncSession) -> str | None:
    """The version of the loaded set, ``None`` while ``geo_points`` is empty."""
    return (await session.execute(_VERSION)).scalar_one_or_none()


async def loaded_ids(session: AsyncSession, ids: Sequence[uuid.UUID]) -> set[uuid.UUID]:
    """Which of the stable ``ids`` the loaded set holds (``uq_geo_points_gers_id``, one statement)."""
    if not ids:
        return set()
    rows = await session.execute(_WHICH, {'ids': sorted(set(ids))})
    return {r.gers_id for r in rows}


async def estimated_rows(session: AsyncSession) -> int:
    """The planner's row count of ``geo_points`` (a count of 4 million rows is not made for a status page). It
    is the statistics of the last autovacuum analyse, so a freshly loaded set reads about 0 until that ran; the
    application role may not ``ANALYZE`` a table it does not own."""
    return int((await session.execute(ESTIMATE)).scalar_one() or 0)


async def last_install(session: AsyncSession) -> InstallJob | None:
    """The newest install job of the deployment (the kind is deployment-wide: no project)."""
    row = (await session.execute(LAST_INSTALL)).first()
    if row is None:
        return None
    return InstallJob(
        row.id, row.status, dict(row.params or {}), dict(row.progress or {}), row.error_message
    )


async def replace_all(
    session: AsyncSession, rows: AsyncIterable[tuple[int, str, str, str, float, float, str]]
) -> int:
    """Replace every row of ``geo_points`` by ``rows`` (ordinal, stable id, name, kind, lat, lon, version) in the caller's
    transaction; the rows copied. ``rows`` is read lazily and off the event loop, so the file is never held
    in memory."""
    await session.execute(_DELETE_ALL)
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    copied = 0
    async with (
        raw.driver_connection.cursor() as cursor,  # type: ignore[union-attr]
        cursor.copy(COPY_POINTS) as copy,
    ):
        async for row in rows:
            await copy.write_row(row)
            copied += 1
    return copied
