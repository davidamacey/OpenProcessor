"""``renders`` and ``render_members`` as the render job and the render sweep read and write them.

Every function takes a session already inside a project transaction and never commits. The index
each statement uses is named above it; ``tests/db/test_library_advanced_plans.py`` reads the plans.
A render is stale when it has fewer member rows than ``n_photos`` (an erased photo cascades its row
away) or a member photo is no longer eligible; that rule is ``services/library/render/stale.py``.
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
class RenderToDo:
    """A render as the job starts it: the timeline and preset frozen when it was requested."""

    render_key: int
    memory_entity_key: int
    timeline: dict[str, Any]
    preset: str
    status: str


@dataclass(frozen=True)
class RenderFile:
    """A done render that still has its file."""

    render_key: int
    n_photos: int
    output_key: str


# Unique index uq_renders_render_id (project_id, render_id).
_LOAD = text(
    'SELECT render_key, memory_entity_key, timeline, preset, status FROM renders '
    'WHERE project_id = :project AND render_id = :render_id'
)
# The primary key.
_RUNNING = text(
    "UPDATE renders SET status = 'running' WHERE render_key = :key "
    "AND status IN ('queued', 'running') RETURNING render_key"
)
# The primary key of render_members (render_key leads).
_DROP_MEMBERS = text('DELETE FROM render_members WHERE render_key = :key')
_ADD_MEMBERS = text(
    'INSERT INTO render_members (render_key, photo_key, project_id) '
    'SELECT :key, k, :project FROM unnest(CAST(:photos AS bigint[])) AS t(k)'
)
# The primary key of renders.
_COUNT = text('UPDATE renders SET n_photos = :n WHERE render_key = :key')
_DONE = text(
    "UPDATE renders SET status = 'done', output_key = :output_key, duration_s = :duration_s, "
    "size_bytes = :size_bytes WHERE render_key = :key AND status = 'running' RETURNING render_key"
)
_FAILED = text(
    "UPDATE renders SET status = 'failed' WHERE render_key = :key "
    "AND status IN ('queued', 'running')"
)
# Partial index ix_renders_file (project_id, render_key) WHERE status = 'done' AND file_deleted_at IS NULL.
_FILES = text(
    "SELECT render_key, n_photos, output_key FROM renders WHERE project_id = :project AND status = 'done' "
    'AND file_deleted_at IS NULL AND render_key > :after ORDER BY render_key LIMIT :n'
)
# The primary key of render_members.
_MEMBERS = text('SELECT render_key, photo_key FROM render_members WHERE render_key = ANY(:keys)')
# The primary key of renders; the status test keeps a sweep from undoing a render another process made.
_SWEPT = text(
    "UPDATE renders SET status = 'stale', stale_at = now(), file_deleted_at = now() "
    "WHERE render_key = ANY(:keys) AND status = 'done' AND file_deleted_at IS NULL "
    'RETURNING render_key'
)


@dataclass(frozen=True)
class RenderView:
    """A render as ``GET {L}/renders/{render_id}`` serves it; ``encoder`` is the one the job reported."""

    render_key: int
    status: str
    n_photos: int
    output_key: str | None
    file_deleted_at: dt.datetime | None
    duration_s: float | None
    size_bytes: int | None
    created_at: dt.datetime
    encoder: str | None


@dataclass(frozen=True)
class MemoryRender:
    """A render found by its memory: its wire id, shape and job (``None`` once the job row is gone)."""

    render_id: uuid.UUID
    preset: str
    job_id: uuid.UUID | None
    view: RenderView


# An insert: no index is read. job_id names the job row inserted in the same transaction.
_INSERT = text(
    'INSERT INTO renders (project_id, render_id, memory_entity_key, timeline, preset, '
    'music_track_key, n_photos, status, job_id) VALUES (:project, :render_id, :memory, '
    "CAST(:timeline AS jsonb), :preset, :track, :n_photos, 'queued', :job_id)"
)
# Unique index uq_renders_render_id (project_id, render_id), then the primary key of jobs.
_VIEW = text(
    'SELECT r.render_key, r.status, r.n_photos, r.output_key, r.file_deleted_at, r.duration_s, '
    "r.size_bytes, r.created_at, j.progress #>> '{counters,encoder}' AS encoder FROM renders r "
    'LEFT JOIN jobs j ON j.id = r.job_id WHERE r.project_id = :project AND r.render_id = :render_id'
)
# Index ix_renders_memory (memory_entity_key, render_key DESC), then the primary key of jobs.
_OF_MEMORY = text(
    'SELECT r.render_id, r.preset, r.job_id, r.render_key, r.status, r.n_photos, r.output_key, '
    "r.file_deleted_at, r.duration_s, r.size_bytes, r.created_at, j.progress #>> '{counters,encoder}' AS encoder "
    'FROM renders r LEFT JOIN jobs j ON j.id = r.job_id WHERE r.project_id = :project '
    'AND r.memory_entity_key = :memory ORDER BY r.render_key DESC LIMIT :n'
)


async def insert_queued(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    render_id: uuid.UUID,
    memory_entity_key: int,
    timeline: str,
    preset: str,
    music_track_key: int | None,
    n_photos: int,
    job_id: uuid.UUID,
) -> None:
    """The row of a render that waits for its job; ``timeline`` is the JSON text frozen at the request."""
    await session.execute(
        _INSERT,
        {
            'project': project,
            'render_id': render_id,
            'memory': memory_entity_key,
            'timeline': timeline,
            'preset': preset,
            'track': music_track_key,
            'n_photos': n_photos,
            'job_id': job_id,
        },
    )


async def view(
    session: AsyncSession, project: uuid.UUID, render_id: uuid.UUID
) -> RenderView | None:
    """The render of the wire id with the encoder its job reported, or ``None`` for another library's."""
    row = (await session.execute(_VIEW, {'project': project, 'render_id': render_id})).one_or_none()
    return None if row is None else RenderView(**dict(row._mapping))


async def of_memory(
    session: AsyncSession, project: uuid.UUID, memory_entity_key: int, limit: int
) -> list[MemoryRender]:
    """The renders of a memory, newest first, at most ``limit``."""
    rows = await session.execute(
        _OF_MEMORY, {'project': project, 'memory': memory_entity_key, 'n': limit}
    )
    found = []
    for row in rows:
        fields = dict(row._mapping)
        render_id, preset, job_id = (fields.pop(k) for k in ('render_id', 'preset', 'job_id'))
        found.append(MemoryRender(render_id, preset, job_id, RenderView(**fields)))
    return found


async def load(
    session: AsyncSession, project: uuid.UUID, render_id: uuid.UUID
) -> RenderToDo | None:
    """The render of the wire id, or ``None`` when the library has none."""
    row = (await session.execute(_LOAD, {'project': project, 'render_id': render_id})).one_or_none()
    if row is None:
        return None
    return RenderToDo(row.render_key, row.memory_entity_key, row.timeline, row.preset, row.status)


async def mark_running(session: AsyncSession, render_key: int) -> bool:
    """``queued`` or ``running`` becomes ``running``; ``False`` when the render ended or is gone."""
    return (await session.execute(_RUNNING, {'key': render_key})).first() is not None


async def replace_members(
    session: AsyncSession, project: uuid.UUID, render_key: int, photo_keys: Sequence[int]
) -> None:
    """The photos the render holds, as one set: its member rows and ``n_photos``. A job that starts
    again writes the same set again."""
    distinct = sorted(set(photo_keys))
    await session.execute(_DROP_MEMBERS, {'key': render_key})
    await session.execute(_ADD_MEMBERS, {'key': render_key, 'project': project, 'photos': distinct})
    await session.execute(_COUNT, {'key': render_key, 'n': len(distinct)})


async def mark_done(
    session: AsyncSession, render_key: int, *, output_key: str, duration_s: float, size_bytes: int
) -> bool:
    """The file is stored: ``running`` becomes ``done``; ``False`` when the row is gone or ended."""
    done = await session.execute(
        _DONE,
        {
            'key': render_key,
            'output_key': output_key,
            'duration_s': duration_s,
            'size_bytes': size_bytes,
        },
    )
    return done.first() is not None


async def mark_failed(session: AsyncSession, render_key: int) -> None:
    """A render that did not finish: ``queued`` or ``running`` becomes ``failed``."""
    await session.execute(_FAILED, {'key': render_key})


async def files_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[RenderFile]:
    """The done renders with a file after ``after``, in key order: the sweep's keyset walk."""
    rows = await session.execute(_FILES, {'project': project, 'after': after, 'n': limit})
    return [RenderFile(r.render_key, r.n_photos, r.output_key) for r in rows]


async def member_keys(session: AsyncSession, render_keys: Sequence[int]) -> dict[int, list[int]]:
    """``render_key -> photo keys`` of the renders (one statement; a render with none is absent)."""
    found: dict[int, list[int]] = {}
    for r in await session.execute(_MEMBERS, {'keys': list(render_keys)}):
        found.setdefault(r.render_key, []).append(r.photo_key)
    return found


async def mark_swept(session: AsyncSession, render_keys: Sequence[int]) -> list[int]:
    """Stale renders whose file was deleted: ``status`` ``stale`` with ``stale_at`` and
    ``file_deleted_at``. The keys it changed."""
    rows = await session.execute(_SWEPT, {'keys': list(render_keys)})
    return [r.render_key for r in rows]
