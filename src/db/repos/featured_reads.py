"""Reads and the one write of the featured photos (lane L-C3c): the candidates a day's picks come from, the
photos shown in the last 90 days, the picks of a day, and the write of a day's picks.

Every function takes a session inside ``project_tx`` and, for the candidate read, the eligibility
conjuncts of :mod:`src.services.library.memories.eligibility` (``where`` over ``photo_state s`` with
their bound ``params``), so no statement here decides eligibility itself.

Statements and the index each uses (the plan tests are ``tests/db/test_featured_plans.py``):

* ``candidate_photos``: ``ix_photo_state_taken (project_id, taken_local DESC NULLS LAST, photo_key DESC)``,
  read from the newest photo before the cutoff and stopped at ``limit`` rows.
* ``recent_photos`` and ``photos_of_day``: the primary key of ``featured_log``
  ``(project_id, featured_on, photo_key)``, a range of days and one day.
* ``add_picks``: the same primary key, as the arbiter of ``ON CONFLICT DO NOTHING``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.repos.library_memory_reads import and_conjuncts
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def candidate_photos(
    session: AsyncSession,
    project: uuid.UUID,
    before: dt.datetime,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[int]:
    """The eligible photos taken before ``before`` (local time), newest first, at most ``limit``."""
    sql = (
        'SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f'WHERE s.project_id = :project AND s.taken_local < :before{and_conjuncts(where)} '
        'ORDER BY s.taken_local DESC NULLS LAST, s.photo_key DESC LIMIT :limit'
    )
    rows = await session.execute(
        text(sql), {**params, 'project': project, 'before': before, 'limit': limit}
    )
    return [int(k) for k in rows.scalars()]


async def recent_photos(
    session: AsyncSession, project: uuid.UUID, since: dt.date, today: dt.date
) -> set[int]:
    """The photos featured on the days from ``since`` up to, not including, ``today``."""
    rows = await session.execute(
        text(
            'SELECT photo_key FROM featured_log WHERE project_id = :project '
            'AND featured_on >= :since AND featured_on < :today'
        ),
        {'project': project, 'since': since, 'today': today},
    )
    return {int(k) for k in rows.scalars()}


async def photos_of_day(session: AsyncSession, project: uuid.UUID, day: dt.date) -> list[int]:
    """The photos featured on ``day``, by key."""
    rows = await session.execute(
        text(
            'SELECT photo_key FROM featured_log WHERE project_id = :project '
            'AND featured_on = :day ORDER BY photo_key'
        ),
        {'project': project, 'day': day},
    )
    return [int(k) for k in rows.scalars()]


async def add_picks(
    session: AsyncSession, project: uuid.UUID, day: dt.date, photo_keys: Sequence[int]
) -> int:
    """Record ``photo_keys`` as featured on ``day`` (a pick already recorded is left alone); the rows
    added. The caller holds the photos' locks."""
    if not photo_keys:
        return 0
    result = await session.execute(
        text(
            'INSERT INTO featured_log (project_id, featured_on, photo_key) '
            'SELECT :project, :day, k FROM unnest(CAST(:keys AS bigint[])) AS k '
            'ON CONFLICT (project_id, featured_on, photo_key) DO NOTHING'
        ),
        {'project': project, 'day': day, 'keys': sorted(set(photo_keys))},
    )
    return rows_affected(result)
