"""When the product last showed a photo and when the person last opened it (lane L-X).

``photo_exposure`` holds two times and two counters per photo, written by three writers (the featured
picks, the surfacing of a memory, the viewer's beacon) and read by the rediscover pool. It stays on the
host and goes with the photo (a cascade).

Statements and the index each uses (the plan tests are ``tests/db/test_exposure_plans.py``):

* X1, ``mark_shown`` and ``mark_opened``: one ``INSERT ... ON CONFLICT (photo_key) DO UPDATE`` for a
  deduplicated batch, arbitrated by the primary key ``photo_exposure_pkey``
  (PostgreSQL 18, INSERT, "ON CONFLICT Clause": a key twice in one statement is an error, so the keys
  are deduplicated first).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_BATCH: Final = 500
"""Keys in one upsert."""

_UPSERT: Final = (
    'INSERT INTO photo_exposure (photo_key, project_id, {at}, {count}) '
    'SELECT k, :project, :now, 1 FROM unnest(CAST(:keys AS bigint[])) AS k '
    'ON CONFLICT (photo_key) DO UPDATE SET {count} = photo_exposure.{count} + 1, '
    '{at} = GREATEST(photo_exposure.{at}, EXCLUDED.{at})'
)


async def _mark(
    session: AsyncSession,
    project: uuid.UUID,
    photo_keys: Sequence[int],
    now: dt.datetime,
    *,
    at: str,
    count: str,
) -> int:
    keys = sorted(set(photo_keys))
    if not keys:
        return 0
    if len(keys) > MAX_BATCH:
        msg = f'{len(keys)} photos in one exposure write; at most {MAX_BATCH}'
        raise ValueError(msg)
    result = await session.execute(
        text(_UPSERT.format(at=at, count=count)),
        {'project': project, 'now': now, 'keys': keys},
    )
    return int(getattr(result, 'rowcount', 0) or 0)


async def mark_shown(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], now: dt.datetime
) -> int:
    """The product showed these photos: a first row, or one more in ``shown_count`` and the later of the
    stored and the new ``last_shown_at``. A key twice counts once. The caller holds the photos' locks
    (a photo erased meanwhile would fail the foreign key). Rows written."""
    return await _mark(session, project, photo_keys, now, at='last_shown_at', count='shown_count')


async def mark_opened(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int], now: dt.datetime
) -> int:
    """The person opened these photos: the same upsert over ``last_opened_at`` and ``opened_count``."""
    return await _mark(session, project, photo_keys, now, at='last_opened_at', count='opened_count')
