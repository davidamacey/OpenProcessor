"""What the video dispatcher reads: the videos waiting to be analysed (fresh ones newest first, then the backlog
by capture time), the jobs of the kind already live, and the counts and rate the jobs page shows.

Every statement names its index (plan tests V21 to V24 and V44, ``tests/db/test_video_plans.py``): the fresh list walks
``ix_analysis_ledger_open`` backwards and reads each photo and its state by primary key; the backlog list walks
``ix_photo_state_videos`` and reads each ledger row by primary key. A list is a keyset page (``photo_key`` or
``(taken_local, photo_key)`` after the last row), never ``OFFSET``. A ledger row is ``pending`` until the video is
analysed; a refused video is ``failed`` and is never listed, and one waiting for its analysis copy is not either
while the copy's job is live (``reason = 'analysis_copy'``: that job starts the analysis when the copy is ready, or
starts it marked failed so the video is refused). A waiting row whose copy has no live job any more (the job was
lost, never started the analysis, or the row is a stale one) is listed again, so no video waits for a copy that
cannot come: the analysis asks the engine again and either reads the copy, makes a new one or refuses the video.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.domain.video_analysis import MAX_DURATION_S, MAX_FRAME_SIDE_PX


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

WAITING_FOR_COPY: Final = 'analysis_copy'
FRESH_WITHIN: Final = dt.timedelta(hours=24)


@dataclass(frozen=True)
class Waiting:
    """One video waiting for analysis."""

    photo_key: int
    image_id: uuid.UUID
    created_at: dt.datetime
    taken_local: dt.datetime | None = None


NOT_WAITING_FOR_A_LIVE_COPY = (
    "(l.reason IS DISTINCT FROM 'analysis_copy' OR NOT EXISTS (SELECT 1 FROM video_playables y "
    'JOIN jobs j ON j.id = y.job_id WHERE y.photo_key = l.photo_key '
    "AND y.mode = 'analysis' AND y.state = 'preparing' AND j.status IN ('queued', 'running', 'paused')))"
)
"""The ledger row (``l``) is not held back by a copy that is being made: its reason is not the wait, or the
wait has no live copy job behind it (the playable row by ``uq_video_playables_photo_mode``, its job by primary key)."""
FRESH_SQL = text(
    'SELECT l.photo_key, p.image_id, p.created_at FROM analysis_ledger l '  # nosec B608  constant fragment
    'JOIN photos p ON p.photo_key = l.photo_key '
    'JOIN photo_state ps ON ps.photo_key = l.photo_key AND ps.trashed_at IS NULL '
    "WHERE l.project_id = :project AND l.kind = 'video_analysis' AND l.state = 'pending' "
    f'AND {NOT_WAITING_FOR_A_LIVE_COPY} AND l.photo_key < :before '
    'ORDER BY l.photo_key DESC LIMIT :n'
)
_PENDING_VIDEO = (
    'JOIN LATERAL (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = ps.photo_key '  # nosec B608  constant fragment
    "AND l.kind = 'video_analysis' AND l.state = 'pending' "
    f'AND {NOT_WAITING_FOR_A_LIVE_COPY} LIMIT 1) pending ON true '
)
"""The video is waiting: its ledger row (the primary key is ``(photo_key, kind)``, so one row; the LIMIT 1 says
so to the planner, which does not flatten a lateral subquery that has one). Without it the planner prices the
join by the share of the ledger that is pending, which the statistics get wrong (the kinds and states of the
ledger go together), and reads every pending row of the kind to sort them; with it the backlog is the videos
in capture order, each probed in the ledger, and the page stops at its limit."""
BACKLOG_SQL = text(
    'SELECT ps.photo_key, p.image_id, p.created_at, ps.taken_local FROM photo_state ps '  # nosec B608  constant fragments
    f'{_PENDING_VIDEO}JOIN photos p ON p.photo_key = ps.photo_key '
    "WHERE ps.project_id = :project AND ps.media_kind = 'video' AND ps.trashed_at IS NULL "
    'AND (ps.taken_local < :after_taken '
    'OR (ps.taken_local = :after_taken AND ps.photo_key < :after_key)) '
    'ORDER BY ps.taken_local DESC, ps.photo_key DESC LIMIT :n'
)
UNDATED_SQL = text(
    'SELECT ps.photo_key, p.image_id, p.created_at FROM photo_state ps '  # nosec B608  constant fragments
    f'{_PENDING_VIDEO}JOIN photos p ON p.photo_key = ps.photo_key '
    "WHERE ps.project_id = :project AND ps.media_kind = 'video' AND ps.trashed_at IS NULL "
    'AND ps.taken_local IS NULL AND ps.photo_key < :after_key '
    'ORDER BY ps.photo_key DESC LIMIT :n'
)
REFUSABLE_DONE_SQL = text(
    'SELECT l.photo_key FROM analysis_ledger l JOIN library_videos v ON v.photo_key = l.photo_key '
    'JOIN photos p ON p.photo_key = l.photo_key '
    "WHERE l.project_id = :project AND l.kind = 'video_analysis' AND l.state = 'done' "
    'AND l.photo_key > :after AND (COALESCE(v.duration_s, 0) <= 0 OR v.duration_s > :max_duration '
    'OR greatest(p.width, p.height) > :max_side) ORDER BY l.photo_key LIMIT :n'
)
"""The analysed videos whose registered facts the analysis refuses today (``refusal_from_facts``: no duration, too
long, a frame too large), by key after ``:after``; an upgrade that adds a refusal finds the videos it would have
refused."""
LIVE_SQL = text(
    "SELECT params ->> 'image_id' AS image_id FROM jobs WHERE project_id = :project "
    "AND kind = 'library_video_analyse' AND status IN ('queued', 'running') "
    'ORDER BY created_at DESC LIMIT :n'
)
COUNTS_SQL = text(
    "SELECT (SELECT count(*) FROM photo_state WHERE project_id = :project AND media_kind = 'video' "
    'AND trashed_at IS NULL) AS total, '
    "(SELECT count(*) FROM analysis_ledger WHERE project_id = :project AND kind = 'video_analysis' "
    "AND state = 'pending') AS pending"
)
RATE_SQL = text(
    "SELECT count(*) AS finished, COALESCE(sum((result ->> 'media_s')::float8), 0) AS media_s "
    "FROM jobs WHERE project_id = :project AND kind = 'library_video_analyse' "
    "AND created_at > now() - interval '1 hour' AND status = 'completed'"
)

PAGE: Final = 50
LIVE_LIMIT: Final = 1_000
NEVER: Final = dt.datetime.fromisoformat('9999-12-31T00:00:00')
"""A taken time after every real one: the start of the backlog walk."""


async def fresh_page(session: AsyncSession, project: uuid.UUID, before: int) -> list[Waiting]:
    """The next newest registered pending videos below ``before`` (``photo_key``), newest first."""
    rows = await session.execute(FRESH_SQL, {'project': project, 'before': before, 'n': PAGE})
    return [Waiting(r.photo_key, r.image_id, r.created_at) for r in rows]


async def refusable_done(
    session: AsyncSession, project: uuid.UUID, after: int, n: int
) -> list[int]:
    """Up to ``n`` keys of analysed videos the analysis would refuse by their facts, after ``after``."""
    rows = await session.execute(
        REFUSABLE_DONE_SQL,
        {
            'project': project,
            'after': after,
            'n': n,
            'max_duration': MAX_DURATION_S,
            'max_side': MAX_FRAME_SIDE_PX,
        },
    )
    return [r.photo_key for r in rows]


async def backlog_page(
    session: AsyncSession, project: uuid.UUID, after_taken: dt.datetime, after_key: int
) -> list[Waiting]:
    """The next pending videos by capture time, newest first, after ``(after_taken, after_key)``."""
    rows = await session.execute(
        BACKLOG_SQL,
        {'project': project, 'after_taken': after_taken, 'after_key': after_key, 'n': PAGE},
    )
    return [Waiting(r.photo_key, r.image_id, r.created_at, r.taken_local) for r in rows]


async def undated_page(session: AsyncSession, project: uuid.UUID, after_key: int) -> list[Waiting]:
    """The pending videos with no capture time, after ``after_key``, newest key first (they follow every dated one)."""
    rows = await session.execute(
        UNDATED_SQL, {'project': project, 'after_key': after_key, 'n': PAGE}
    )
    return [Waiting(r.photo_key, r.image_id, r.created_at) for r in rows]


async def live_images(session: AsyncSession, project: uuid.UUID) -> set[str]:
    """The image ids (text) of the analysis jobs queued or running in the project."""
    rows = await session.execute(LIVE_SQL, {'project': project, 'n': LIVE_LIMIT})
    return {r.image_id for r in rows}


@dataclass(frozen=True)
class Counts:
    total: int
    pending: int


async def counts(session: AsyncSession, project: uuid.UUID) -> Counts:
    """The videos of the library and how many still wait for analysis."""
    row = (await session.execute(COUNTS_SQL, {'project': project})).one()
    return Counts(int(row.total), int(row.pending))


@dataclass(frozen=True)
class Rate:
    finished: int
    media_s: float


async def rate(session: AsyncSession, project: uuid.UUID) -> Rate:
    """The analysis jobs that finished in the last hour and the media seconds they covered."""
    row = (await session.execute(RATE_SQL, {'project': project})).one()
    return Rate(int(row.finished), float(row.media_s))


ANALYSIS_SQL = text(
    'SELECT v.analysed_at, v.analysed_to_s, v.duration_s, l.state, l.reason, '
    'v.poster_t_s '
    'FROM photos ph JOIN library_videos v ON v.photo_key = ph.photo_key '
    "LEFT JOIN analysis_ledger l ON l.photo_key = ph.photo_key AND l.kind = 'video_analysis' "
    'WHERE ph.project_id = :project AND ph.image_id = :image_id'
)


@dataclass(frozen=True)
class AnalysisRow:
    """Where one video's analysis stands: its ledger row and its resume point."""

    analysed_at: dt.datetime | None
    analysed_to_s: float | None
    duration_s: float | None
    state: str | None
    reason: str | None
    poster_t_s: float | None


async def analysis_row(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> AnalysisRow | None:
    """The analysis facts of the video ``image_id`` names (``uq_photos_image_id``, the unique ``photo_key`` of
    ``library_videos`` and the ledger's primary key), or ``None`` when the library holds no such video."""
    row = (
        await session.execute(ANALYSIS_SQL, {'project': project, 'image_id': image_id})
    ).one_or_none()
    return None if row is None else AnalysisRow(*row)


VIDEOS_AMONG_SQL = text(
    "SELECT photo_key, image_id FROM photos WHERE project_id = :project AND media_kind = 'video' "
    'AND photo_key = ANY(:keys) ORDER BY photo_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class VideoRef:
    photo_key: int
    image_id: uuid.UUID


OUTDATED_SQL = text(
    'SELECT ph.photo_key, ph.image_id FROM library_videos v '
    'JOIN photos ph ON ph.photo_key = v.photo_key '
    'JOIN photo_state s ON s.photo_key = v.photo_key AND s.trashed_at IS NULL '
    'WHERE v.project_id = :project AND v.photo_key > :after AND v.analysed_at IS NOT NULL '
    'AND NOT v.reanalyse_from_zero AND v.analysis_version IS DISTINCT FROM :version '
    'AND NOT EXISTS (SELECT 1 FROM analysis_ledger l WHERE l.photo_key = v.photo_key '
    "AND l.kind = 'video_reanalysis' AND l.state = 'skipped' AND l.reason = 'would_drop_outputs') "
    'ORDER BY v.photo_key LIMIT :n'
)


async def outdated_videos(
    session: AsyncSession, project: uuid.UUID, version: str, after: int, limit: int
) -> list[VideoRef]:
    """Up to ``limit`` analysed videos not in the trash, after ``after`` (``photo_key``), whose analysis was made
    by a method other than ``version``: the project's videos by their unique ``photo_key`` with the version
    filter on each row, each photo, state and ledger row by primary key. A video already flagged for a new
    analysis and one an earlier night skipped because opening it would drop stored outputs are not listed, so
    neither costs a scan again."""
    rows = await session.execute(
        OUTDATED_SQL, {'project': project, 'version': version, 'after': after, 'n': limit}
    )
    return [VideoRef(r.photo_key, r.image_id) for r in rows]


async def videos_among(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[VideoRef]:
    """The videos among ``photo_keys`` (a selection's photos), by primary key."""
    if not photo_keys:
        return []
    rows = await session.execute(
        VIDEOS_AMONG_SQL, {'project': project, 'keys': sorted(set(photo_keys))}
    )
    return [VideoRef(r.photo_key, r.image_id) for r in rows]
