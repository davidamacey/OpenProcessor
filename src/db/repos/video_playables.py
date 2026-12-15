"""``video_playables``: one row per prepared copy of a photo's video (a remux, a transcode, a preview) or of a Live
still's clip, keyed by ``photo_key`` (D-F2-1).

Every function takes a session already inside a project transaction (the cache eviction a
deployment transaction) and never commits. A job writes its row by ``playable_key``, an identity
value never reused, so a late job of a replaced attempt matches no row and writes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import text

from src.db.repos.playable_sources import JOB_SOURCE_SQL
from src.domain import job_states
from src.domain.video_codec import VideoFacts, facts_of_row


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PlayableRowState = Literal['preparing', 'ready', 'failed']
"""The values the table's CHECK on ``state`` allows."""

#: A ``preparing`` row whose job is in one of these states will never finish (``interrupted`` is
#: not terminal, but the lifecycle replaces it rather than wait for a resume).
DEAD_JOB_STATUSES = tuple(
    sorted((job_states.TERMINAL - {job_states.COMPLETED}) | {job_states.INTERRUPTED})
)


@dataclass(frozen=True)
class PlayableRow:
    """One row with what the lifecycle decides on: its job's status and its ages by the database clock."""

    playable_key: int
    state: PlayableRowState
    job_id: uuid.UUID | None
    job_status: str | None
    ready_s: float | None
    bytes: int
    failure: str | None
    dead: bool
    since_update_s: float
    attempts: int
    facts_digest: str | None


@dataclass(frozen=True)
class FolderRow:
    """A row with what names its folder, for the cache's removals."""

    playable_key: int
    project_key: int
    image_id: uuid.UUID
    mode: str
    bytes: int
    last_played_at: dt.datetime


@dataclass(frozen=True)
class JobPlayable:
    """The row a job prepares and the video it prepares it from."""

    playable_key: int
    photo_key: int
    image_id: uuid.UUID
    path: str
    source_state: str
    facts: VideoFacts


# The video or the clip is named by the job's params; the job id only proves this is still the row that job was made for
# (``playable_sources.JOB_SOURCE_SQL``).
_PROGRESS = text(
    'UPDATE video_playables SET ready_s = :ready_s, bytes = :bytes, updated_at = now() '
    "WHERE playable_key = :key AND state = 'preparing' RETURNING playable_key"
)
_READY = text(
    "UPDATE video_playables SET state = 'ready', ready_s = :ready_s, bytes = :bytes, "
    "failure = NULL, updated_at = now() WHERE playable_key = :key AND state = 'preparing' "
    'RETURNING playable_key'
)
_FAILED = text(
    "UPDATE video_playables SET state = 'failed', failure = :reason, ready_s = NULL, bytes = 0, "
    "updated_at = now() WHERE playable_key = :key AND state = 'preparing' RETURNING playable_key"
)


async def get_for_job(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID, mode: str, job_id: uuid.UUID
) -> JobPlayable | None:
    """The row ``job_id`` was started for with its video, or ``None`` when the row was replaced."""
    row = (
        await session.execute(
            JOB_SOURCE_SQL,
            {'project': project, 'image_id': image_id, 'mode': mode, 'job_id': job_id},
        )
    ).one_or_none()
    if row is None:
        return None
    facts = facts_of_row(row._mapping)
    return JobPlayable(
        row.playable_key, row.photo_key, row.image_id, row.path, row.source_state, facts
    )


async def set_progress(
    session: AsyncSession, playable_key: int, ready_s: float, size_bytes: int
) -> bool:
    """Record how much is playable and how many bytes the folder holds; ``False``: no preparing row."""
    result = await session.execute(
        _PROGRESS, {'key': playable_key, 'ready_s': ready_s, 'bytes': size_bytes}
    )
    return result.first() is not None


async def set_ready(
    session: AsyncSession, playable_key: int, ready_s: float, size_bytes: int
) -> bool:
    """The copy is complete; ``False``: the row is gone or no longer preparing."""
    result = await session.execute(
        _READY, {'key': playable_key, 'ready_s': ready_s, 'bytes': size_bytes}
    )
    return result.first() is not None


async def set_failed(session: AsyncSession, playable_key: int, reason: str) -> bool:
    """The attempt failed for ``reason`` (a ``PLAYABLE_FAILURES`` word); its bytes are released."""
    result = await session.execute(_FAILED, {'key': playable_key, 'reason': reason})
    return result.first() is not None


# A row is dead when it prepares and its job can no longer finish: the job ended any way but
# completed (or was interrupted), is gone, or was never recorded within the grace after the insert.
_DEAD = (
    "(p.state = 'preparing' AND CASE WHEN p.job_id IS NULL "
    'THEN p.created_at < now() - make_interval(secs => CAST(:grace AS double precision)) '
    'ELSE j.id IS NULL OR j.status = ANY(:dead) END)'
)
_VIEW_COLUMNS = (
    'p.playable_key, p.state, p.job_id, j.status AS job_status, p.ready_s, p.bytes, '
    f'p.failure, {_DEAD} AS dead, extract(epoch FROM now() - p.updated_at) AS since_update_s, '
    'p.attempts, p.facts_digest'
)
_VIEW = text(
    f'SELECT {_VIEW_COLUMNS} '  # nosec B608  the fixed _DEAD fragment, values bound
    'FROM video_playables p LEFT JOIN jobs j ON j.id = p.job_id '
    'WHERE p.project_id = :project AND p.photo_key = :photo_key AND p.mode = :mode'
)
# The photo by its image id (uq_photos_image_id) with its row of one mode, if any (uq_video_playables_photo_mode):
# the play routes' one statement. It answers for a video (``library_videos`` by uq_library_videos_photo) and for a
# Live still with a stored clip (``motion_clips`` by its primary key), and for no other photo. A photo with no row
# still answers, with NULL playable columns. A trashed or locked photo is not found (its state's ``trashed_at``,
# ``locked``: chapter 13's locked folder).
_VIEW_BY_PHOTO = text(
    f'SELECT ph.photo_key, {_VIEW_COLUMNS} '  # nosec B608  the fixed _DEAD fragment, values bound
    'FROM photos ph JOIN photo_state s ON s.photo_key = ph.photo_key '
    'LEFT JOIN video_playables p ON p.photo_key = ph.photo_key AND p.project_id = :project '
    'AND p.mode = :mode LEFT JOIN jobs j ON j.id = p.job_id '
    'WHERE ph.project_id = :project AND ph.image_id = :image_id AND s.trashed_at IS NULL '
    'AND NOT s.locked AND (EXISTS (SELECT 1 FROM library_videos v WHERE v.photo_key = ph.photo_key) '
    'OR EXISTS (SELECT 1 FROM motion_clips mc WHERE mc.photo_key = ph.photo_key))'
)
_INSERT = text(
    'INSERT INTO video_playables (project_id, photo_key, mode, state, attempts, facts_digest) '
    "VALUES (:project, :photo_key, :mode, 'preparing', :attempts, :digest) "
    'ON CONFLICT (photo_key, mode) DO NOTHING RETURNING playable_key'
)
_FIND = text(
    'SELECT playable_key FROM video_playables '
    'WHERE project_id = :project AND photo_key = :photo_key AND mode = :mode'
)
_DELETE_ONE = text(
    "DELETE FROM video_playables WHERE playable_key = :key AND project_id = :project AND state <> 'ready' "
    'RETURNING playable_key, attempts, facts_digest'
)
_SET_JOB = text(
    'UPDATE video_playables SET job_id = :job_id WHERE playable_key = :key AND job_id IS NULL '
    'RETURNING playable_key'
)
_TOUCH = text(
    'UPDATE video_playables SET last_played_at = now() '
    'WHERE project_id = :project AND photo_key = :photo_key AND mode = :mode RETURNING playable_key'
)
_TOTAL = text('SELECT COALESCE(sum(bytes), 0) FROM video_playables')
_FOLDER_ROW = (
    'SELECT p.playable_key, pr.lock_key AS project_key, ph.image_id, p.mode, p.bytes, p.last_played_at '
    'FROM video_playables p JOIN photos ph ON ph.photo_key = p.photo_key '
    'JOIN projects pr ON pr.id = p.project_id '
)
# The unplayed-for-an-hour rows, least recently played first, from ix_video_playables_lru; the
# lock keeps a viewer's touch from landing between the read and the removal.
_LRU_FIRST = text(
    _FOLDER_ROW + "WHERE p.state = 'ready' AND p.last_played_at < :cutoff "
    'ORDER BY p.last_played_at, p.playable_key LIMIT :limit FOR UPDATE OF p SKIP LOCKED'
)
_LRU_NEXT = text(
    _FOLDER_ROW + "WHERE p.state = 'ready' AND p.last_played_at < :cutoff "
    'AND (p.last_played_at, p.playable_key) > (:after_at, :after_key) '
    'ORDER BY p.last_played_at, p.playable_key LIMIT :limit FOR UPDATE OF p SKIP LOCKED'
)
_DEAD_ROWS = text(
    _FOLDER_ROW + 'LEFT JOIN jobs j ON j.id = p.job_id '
    f'WHERE {_DEAD} ORDER BY p.playable_key LIMIT :limit'
)
# The library projects, and the ids among a list of image ids that are no video and no Live still with a stored
# clip in one project (the unique index (project_id, image_id) through the project's unique lock key; a clip by
# the primary key of ``motion_clips``): the cache removes the folders of the latter.
_PROJECT_KEYS = text('SELECT lock_key FROM projects ORDER BY lock_key')
_WITHOUT_ROW = text(
    'SELECT u.id FROM unnest(CAST(:image_ids AS uuid[])) AS u(id) '
    'WHERE NOT EXISTS (SELECT 1 FROM photos ph JOIN projects pr ON pr.id = ph.project_id '
    "WHERE pr.lock_key = :project_key AND ph.image_id = u.id AND (ph.media_kind = 'video' "
    'OR EXISTS (SELECT 1 FROM motion_clips mc WHERE mc.photo_key = ph.photo_key))) '
    'ORDER BY u.id'
)
_DELETE_BY_KEY = text(
    'DELETE FROM video_playables WHERE playable_key = :key RETURNING playable_key'
)


def _row(row: Any) -> PlayableRow:
    return PlayableRow(
        row.playable_key,
        row.state,
        row.job_id,
        row.job_status,
        row.ready_s,
        row.bytes,
        row.failure,
        row.dead,
        float(row.since_update_s),
        row.attempts,
        row.facts_digest,
    )


async def view(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    mode: str,
    *,
    grace_s: float,
) -> PlayableRow | None:
    """The row of ``(project, photo, mode)`` with its job joined, or ``None`` when there is none."""
    row = (
        await session.execute(
            _VIEW,
            {
                'project': project,
                'photo_key': photo_key,
                'mode': mode,
                'grace': grace_s,
                'dead': list(DEAD_JOB_STATUSES),
            },
        )
    ).one_or_none()
    return None if row is None else _row(row)


async def view_by_image_id(
    session: AsyncSession,
    project: uuid.UUID,
    image_id: uuid.UUID,
    mode: str,
    *,
    grace_s: float,
) -> tuple[int, PlayableRow | None] | None:
    """``(photo_key, row)`` of a live video or Live still and its row of ``mode`` (``None`` when it has none), in
    one statement; ``None`` when the library holds no such video or clip (or it is in the trash)."""
    row = (
        await session.execute(
            _VIEW_BY_PHOTO,
            {
                'project': project,
                'image_id': image_id,
                'mode': mode,
                'grace': grace_s,
                'dead': list(DEAD_JOB_STATUSES),
            },
        )
    ).one_or_none()
    if row is None:
        return None
    return row.photo_key, None if row.playable_key is None else _row(row)


async def insert_or_get(
    session: AsyncSession,
    project: uuid.UUID,
    photo_key: int,
    mode: str,
    digest: str,
    attempts: int = 1,
) -> tuple[int | None, bool]:
    """``(playable_key, created)``: the row this call made (attempt ``attempts`` at the facts of ``digest``), or
    the winner's when it lost the race.

    The key is ``None`` only when the winner's row was removed again before it could be read.
    """
    params = {'project': project, 'photo_key': photo_key, 'mode': mode}
    insert = {**params, 'attempts': attempts, 'digest': digest}
    made = (await session.execute(_INSERT, insert)).scalar_one_or_none()
    if made is not None:
        return made, True
    return (await session.execute(_FIND, params)).scalar_one_or_none(), False


async def supersede(
    session: AsyncSession,
    project: uuid.UUID,
    old_key: int,
    photo_key: int,
    mode: str,
    digest: str,
) -> tuple[int | None, bool]:
    """Delete the dead or failed row ``old_key`` and insert the next attempt: ``(key, created)``.

    The next attempt counts one more than the old row when the facts (``digest``) are the same, else it is the first.

    A row someone else already replaced (or that became ``ready``) is left alone: ``(None, False)``.
    """
    gone = (await session.execute(_DELETE_ONE, {'key': old_key, 'project': project})).one_or_none()
    if gone is None:
        return None, False
    attempts = gone.attempts + 1 if gone.facts_digest == digest else 1
    return await insert_or_get(session, project, photo_key, mode, digest, attempts)


async def set_job(session: AsyncSession, playable_key: int, job_id: uuid.UUID) -> bool:
    """Record the job the row waits for, inside that job's own transaction."""
    result = await session.execute(_SET_JOB, {'key': playable_key, 'job_id': job_id})
    return result.first() is not None


async def mark_played(session: AsyncSession, project: uuid.UUID, photo_key: int, mode: str) -> bool:
    """Record that the version was played now (``last_played_at`` only); ``False``: no such row."""
    result = await session.execute(
        _TOUCH, {'project': project, 'photo_key': photo_key, 'mode': mode}
    )
    return result.first() is not None


async def total_bytes(session: AsyncSession) -> int:
    """Bytes of every row of every project, preparing and ready alike (a deployment transaction)."""
    return int((await session.execute(_TOTAL)).scalar_one())


async def lru_page(
    session: AsyncSession,
    cutoff: dt.datetime,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[FolderRow]:
    """``limit`` ``ready`` rows not played since ``cutoff``, least recently played first, locked.

    ``after`` is the last row of the previous page (keyset). A row another transaction holds is skipped.
    """
    params: dict[str, Any] = {'cutoff': cutoff, 'limit': limit}
    if after is None:
        result = await session.execute(_LRU_FIRST, params)
    else:
        params.update(after_at=after[0], after_key=after[1])
        result = await session.execute(_LRU_NEXT, params)
    return [FolderRow(*row) for row in result]


async def dead_rows(session: AsyncSession, grace_s: float, limit: int) -> list[FolderRow]:
    """Up to ``limit`` preparing rows whose job cannot finish, across projects."""
    result = await session.execute(
        _DEAD_ROWS, {'grace': grace_s, 'dead': list(DEAD_JOB_STATUSES), 'limit': limit}
    )
    return [FolderRow(*row) for row in result]


async def delete(session: AsyncSession, playable_key: int) -> bool:
    """Remove the row (its folder is already gone); ``False``: it was removed already."""
    return (await session.execute(_DELETE_BY_KEY, {'key': playable_key})).first() is not None


async def project_keys(session: AsyncSession) -> list[int]:
    """The store key (``lock_key``) of every project; a deployment-wide read of a small table."""
    return [row.lock_key for row in await session.execute(_PROJECT_KEYS)]


async def videos_without_row(
    session: AsyncSession, project_key: int, image_ids: Sequence[uuid.UUID]
) -> list[uuid.UUID]:
    """The ids among ``image_ids`` that no video or Live clip of the project has (one statement), ascending."""
    if not image_ids:
        return []
    result = await session.execute(
        _WITHOUT_ROW, {'project_key': project_key, 'image_ids': sorted(set(image_ids))}
    )
    return [row.id for row in result]
