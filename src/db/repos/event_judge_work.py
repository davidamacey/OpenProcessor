"""The work list of group-mode judging: the events whose photos changed since they were last judged.

Group mode (:mod:`src.services.library.meanings.group`) judges an event from the mean of its photos, so an
event whose membership changed (made, grown, shrunk or merged by the events job) must be judged again
even when every one of its photos is already matched. The events job opens one row of the analysis ledger,
kind :data:`KIND`, on a member photo of each event it changed (:func:`open_work`); the meanings build reads
the open rows (:func:`waiting`, ``ix_analysis_ledger_open``), judges the events that hold those photos and
closes the rows it read (:func:`close_seen`).

A row is closed only if it is the version that was read: the events job moves ``updated_at`` on every
write, so a membership change that lands while the build judges leaves its row open for the next run.
Every function takes a session inside ``project_tx`` and never commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, DateTime, bindparam, text

from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

KIND: Final = 'event_meanings'
"""The ledger kind: a photo whose events wait to be judged for group-mode meanings."""
REASON: Final = 'event_changed'

_KEYS = ARRAY(BigInteger())

# One row per photo and kind (pk_analysis_ledger); the write always moves updated_at, which is the
# version close_seen compares.
# upsert kept as written: resets state to pending and moves updated_at on every write
_OPEN = text(
    """INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason, updated_at)
SELECT k, :project, :kind, :analyser, 'pending', :reason, clock_timestamp()
FROM unnest(CAST(:keys AS bigint[])) AS t(k)
ON CONFLICT (photo_key, kind) DO UPDATE SET analyser_id = excluded.analyser_id, state = 'pending',
    reason = excluded.reason, updated_at = excluded.updated_at"""
).bindparams(bindparam('keys', type_=_KEYS))
# ix_analysis_ledger_open: project, kind, photo_key where state <> 'done'
_WAITING = text(
    """SELECT photo_key, updated_at FROM analysis_ledger
WHERE project_id = :project AND kind = :kind AND state <> 'done' AND photo_key > :after
ORDER BY photo_key LIMIT :n"""
)
_CLOSE = text(
    """UPDATE analysis_ledger l SET state = 'done', reason = NULL, updated_at = clock_timestamp()
FROM unnest(CAST(:keys AS bigint[]), CAST(:seen AS timestamptz[])) AS s(k, seen)
WHERE l.photo_key = s.k AND l.kind = :kind AND l.project_id = :project AND l.state <> 'done'
  AND l.updated_at = s.seen"""
).bindparams(
    bindparam('keys', type_=_KEYS), bindparam('seen', type_=ARRAY(DateTime(timezone=True)))
)


@dataclass(frozen=True)
class Waiting:
    """An open row: the photo and the version of the row that was read."""

    photo_key: int
    updated_at: dt.datetime


async def open_work(
    session: AsyncSession, project: uuid.UUID, *, analyser_id: int, photo_keys: Sequence[int]
) -> int:
    """Open (or reopen) the row of each photo; the caller holds the photos. Returns the rows written."""
    keys = sorted(set(photo_keys))
    if not keys:
        return 0
    result = await session.execute(
        _OPEN,
        {'project': project, 'kind': KIND, 'analyser': analyser_id, 'reason': REASON, 'keys': keys},
    )
    return rows_affected(result)


async def waiting(
    session: AsyncSession, project: uuid.UUID, *, after_photo_key: int, limit: int
) -> list[Waiting]:
    """The next page of open rows, by photo key."""
    rows = await session.execute(
        _WAITING, {'project': project, 'kind': KIND, 'after': after_photo_key, 'n': limit}
    )
    return [Waiting(r.photo_key, r.updated_at) for r in rows]


async def close_seen(session: AsyncSession, project: uuid.UUID, seen: Sequence[Waiting]) -> int:
    """Close the rows that are still the version read; a row the events job reopened meanwhile stays
    open. Returns the rows closed."""
    if not seen:
        return 0
    result = await session.execute(
        _CLOSE,
        {
            'project': project,
            'kind': KIND,
            'keys': [w.photo_key for w in seen],
            'seen': [w.updated_at for w in seen],
        },
    )
    return rows_affected(result)


__all__ = ['KIND', 'REASON', 'Waiting', 'close_seen', 'open_work', 'waiting']
