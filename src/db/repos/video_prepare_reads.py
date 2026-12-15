"""The videos the app is about to show, for the prepare-ahead job (chapter 14, lane L-TP).

Every function takes a session inside ``project_tx``. A video in the locked folder or the trash is never listed
(``NOT s.locked``, ``s.trashed_at IS NULL``: chapter 13). Each row carries the stream facts the codec rules read,
the modes that have a row (ready, preparing or failed) and whether the storyboard was made by the current method, so the job decides in memory what is
missing and no statement runs per video. Statements and the index each uses (plan tests:
``tests/db/test_video_prepare_plans.py``):

* ``todays_pick``: the primary key of ``featured_log`` ``(project_id, featured_on, photo_key)``, then each photo by
  its primary key;
* ``best_highlights``: ``ix_video_highlights_score`` ``(project_id, score DESC, photo_key DESC)``, read from the best
  and stopped at the limit, each highlight's video looked up by key in a lateral subquery;
* ``todays_live_clips``: the primary key of ``featured_log`` ``(project_id, featured_on, photo_key)``, then each photo by
  its primary key, its ``motion_clips`` row by its primary key and its state by ``pk_photo_state`` (``media_kind =
  'photo'``: a Live still, never a video);
* ``outdated_storyboard``: the analysed videos with no storyboard or one of another method's version, for the nightly check (not a source of the job): the
  project's videos by their unique ``photo_key`` (``uq_library_videos_photo``) after the last page, each photo and
  state by its primary key;
* ``storyboard_attempts``: the storyboard attempts of a source's videos by their idempotency keys, ``uq_jobs_idempotency``
  ``(project_id, kind, idempotency_key)``, one statement for all of them;
* the modes made, per photo: ``uq_video_playables_photo_mode`` ``(photo_key, mode)`` by its first column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from sqlalchemy import text

from src.domain.prepare_retry import Attempt
from src.domain.video_analysis import STORYBOARD_VERSION
from src.domain.video_codec import FACT_COLUMNS, VideoFacts, facts_of_row


if TYPE_CHECKING:
    import datetime as dt
    import uuid

    from sqlalchemy import Row
    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class FailedMode:
    """A prepared version whose last attempt failed: how many attempts there were at its facts, the digest of those
    facts, the failure word and the seconds since it failed (the database clock when the list was read)."""

    attempts: int
    digest: str | None
    failure: str | None
    since_s: float


@dataclass(frozen=True)
class Candidate:
    """A video, or a Live still's clip, to prepare for, with what is already made. A clip has no storyboard and no
    preview: ``storyboard_current`` is true so nothing is queued, and the pass makes only its universal version."""

    photo_key: int
    image_id: uuid.UUID
    facts: VideoFacts
    made: frozenset[str]
    storyboard_current: bool
    kind: Literal['video', 'motion']
    failed: dict[str, FailedMode] = field(default_factory=dict)


_MADE = (
    "(SELECT COALESCE(jsonb_agg(jsonb_build_object('mode', p.mode, 'state', p.state, 'attempts', p.attempts, "
    "'digest', p.facts_digest, 'failure', p.failure, "
    "'since_s', extract(epoch FROM now() - p.updated_at))), '[]'::jsonb) FROM video_playables p "
    'WHERE p.project_id = :project AND p.photo_key = ph.photo_key) AS made '
)
_COLUMNS = (
    f'ph.photo_key, ph.image_id, {", ".join(f"v.{name}" for name in FACT_COLUMNS)}, '
    "COALESCE(v.storyboard->>'version' = :version, false) AS storyboard_current, "
    f'{_MADE}'
)
_LIVE = 's.project_id = :project AND s.trashed_at IS NULL AND NOT s.locked'
TODAYS_PICK_SQL = text(
    f'SELECT {_COLUMNS}'  # nosec B608  constant fragments; values are bound
    'FROM featured_log f JOIN photo_state s ON s.photo_key = f.photo_key '
    'JOIN photos ph ON ph.photo_key = f.photo_key JOIN library_videos v ON v.photo_key = f.photo_key '
    f"WHERE f.project_id = :project AND f.featured_on = :day AND s.media_kind = 'video' AND {_LIVE} "
    'ORDER BY f.photo_key LIMIT :n'
)
TODAYS_LIVE_SQL = text(
    f'SELECT ph.photo_key, ph.image_id, {", ".join(f"mc.{name}" for name in FACT_COLUMNS)}, '  # nosec B608  fixed names
    f'false AS storyboard_current, {_MADE}'
    'FROM featured_log f JOIN photo_state s ON s.photo_key = f.photo_key '
    'JOIN photos ph ON ph.photo_key = f.photo_key JOIN motion_clips mc ON mc.photo_key = f.photo_key '
    f"WHERE f.project_id = :project AND f.featured_on = :day AND s.media_kind = 'photo' AND {_LIVE} "
    'ORDER BY f.photo_key LIMIT :n'
)
# A lateral subquery with its own LIMIT is never pulled up into the join, so the planner reads the highlights in the
# order of their index and runs the per-video lookups for each, stopping at :n. As a plain four-table join the
# redundant ``photo_key`` equalities lead it to estimate a handful of rows, and it then reads every highlight of the
# project and sorts them (https://www.postgresql.org/docs/18/queries-table-expressions.html#QUERIES-LATERAL).
BEST_HIGHLIGHTS_SQL = text(
    'SELECT x.* FROM video_highlights h CROSS JOIN LATERAL ('
    f'SELECT {_COLUMNS}'  # nosec B608  constant fragments; values are bound
    'FROM photo_state s JOIN photos ph ON ph.photo_key = s.photo_key '
    'JOIN library_videos v ON v.photo_key = s.photo_key '
    f'WHERE s.photo_key = h.photo_key AND {_LIVE} LIMIT 1) x '
    'WHERE h.project_id = :project ORDER BY h.score DESC, h.photo_key DESC LIMIT :n'
)


def _candidate(row: Row[Any], kind: Literal['video', 'motion'] = 'video') -> Candidate:
    r = row._mapping
    made = r['made']
    failed = {
        m['mode']: FailedMode(m['attempts'], m['digest'], m['failure'], float(m['since_s']))
        for m in made
        if m['state'] == 'failed'
    }
    return Candidate(
        r['photo_key'],
        r['image_id'],
        facts_of_row(r),
        frozenset(m['mode'] for m in made),
        r['storyboard_current'],
        kind,
        failed,
    )


async def todays_pick(
    session: AsyncSession, project: uuid.UUID, day: dt.date, limit: int
) -> list[Candidate]:
    """The videos among the photos featured on ``day``, by photo key."""
    rows = await session.execute(
        TODAYS_PICK_SQL, {'project': project, 'day': day, 'n': limit, 'version': STORYBOARD_VERSION}
    )
    return [_candidate(r) for r in rows]


async def todays_live_clips(
    session: AsyncSession, project: uuid.UUID, day: dt.date, limit: int
) -> list[Candidate]:
    """The Live stills among the photos featured on ``day`` that have a stored clip, by photo key."""
    rows = await session.execute(TODAYS_LIVE_SQL, {'project': project, 'day': day, 'n': limit})
    return [_candidate(r, 'motion') for r in rows]


async def best_highlights(session: AsyncSession, project: uuid.UUID, limit: int) -> list[Candidate]:
    """The videos whose highlight scored best, best first."""
    rows = await session.execute(
        BEST_HIGHLIGHTS_SQL, {'project': project, 'n': limit, 'version': STORYBOARD_VERSION}
    )
    return [_candidate(r) for r in rows]


OUTDATED_STORYBOARD_SQL = text(
    f'SELECT {_COLUMNS}'  # nosec B608  constant fragments; values are bound
    'FROM library_videos v JOIN photos ph ON ph.photo_key = v.photo_key '
    'JOIN photo_state s ON s.photo_key = v.photo_key '
    'WHERE v.project_id = :project AND v.photo_key > :after AND v.analysed_at IS NOT NULL '
    "AND v.storyboard->>'version' IS DISTINCT FROM :version "
    f'AND {_LIVE} ORDER BY v.photo_key LIMIT :n'
)


async def outdated_storyboard(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[Candidate]:
    """Up to ``limit`` analysed videos, not locked and not in the trash, after ``after`` (``photo_key``), that have
    no storyboard or one made under another ``STORYBOARD_VERSION``. A video waiting for its analysis has no ``analysed_at``: its analysis starts the storyboard."""
    rows = await session.execute(
        OUTDATED_STORYBOARD_SQL,
        {'project': project, 'after': after, 'n': limit, 'version': STORYBOARD_VERSION},
    )
    return [_candidate(r) for r in rows]


STORYBOARD_ATTEMPTS_SQL = text(
    'SELECT idempotency_key, EXTRACT(EPOCH FROM finished_at) AS finished_s, error_code FROM jobs '
    'WHERE project_id = :project AND kind = :kind AND idempotency_key = ANY(CAST(:keys AS text[]))'
)


async def storyboard_attempts(
    session: AsyncSession, project: uuid.UUID, kind: str, keys: list[str]
) -> dict[str, Attempt]:
    """The storyboard jobs among ``keys`` (their idempotency keys), by key: when each finished and how it failed."""
    rows = await session.execute(
        STORYBOARD_ATTEMPTS_SQL, {'project': project, 'kind': kind, 'keys': keys}
    )
    return {
        r.idempotency_key: Attempt(
            None if r.finished_s is None else float(r.finished_s), r.error_code
        )
        for r in rows
    }
