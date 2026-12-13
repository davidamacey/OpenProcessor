"""The ``near_dup_pending`` queue: mark members stale, claim them for one job, drain or expire them.

Split from ``near_dup.py`` by concern (the queue vs the run, edge and group tables). Every function
takes a session already inside the scope that owns the rows and never commits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.near_dup import NearDupPending
from src.db.params import chunked_rows
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

# Ids per delete: a lookup size for an expanding ``IN`` list (one parameter per id, far under the
# 65,535 limit of ``src.db.params``), not a size derived from the limit.
CHUNK = 4000


async def enqueue_pending(
    session: AsyncSession,
    project_id: uuid.UUID,
    level: str,
    member_ids: Iterable[int],
    reason: str,
) -> int:
    """Mark members stale; returns how many distinct members were written.

    A member that is already pending keeps its single row: the newest reason wins, the row is
    re-aged and released from any job that claimed it, so a change that lands while a rescore
    runs is never lost when that rescore drains its claim.
    """
    ids = sorted(set(member_ids))
    rows = [
        {'project_id': project_id, 'level': level, 'member_id': member, 'reason': reason}
        for member in ids
    ]
    for chunk in chunked_rows(rows):
        # upsert kept as written: enqueued_at moves and the claim is released on every write
        insert = pg_insert(NearDupPending).values(chunk)
        await session.execute(
            insert.on_conflict_do_update(
                constraint='uq_near_dup_pending_member',
                set_={
                    'reason': insert.excluded.reason,
                    'enqueued_at': func.now(),
                    'claimed_by_job_id': None,
                },
            )
        )
    return len(ids)


@dataclass(frozen=True)
class ClaimedMember:
    member_id: int
    reason: str


async def claim_pending(
    session: AsyncSession, project_id: uuid.UUID, level: str, job_id: uuid.UUID, limit: int
) -> list[ClaimedMember]:
    """Claim the oldest pending rows of one (project, level) for ``job_id`` with ``SKIP LOCKED``.

    Only one ``near_dup`` job per (project, level) is active (the exclusive group), so a row a
    dead predecessor claimed is safe to take over: every pending row of the level is claimable.
    """
    oldest = (
        select(NearDupPending.id)
        .where(NearDupPending.project_id == project_id, NearDupPending.level == level)
        .order_by(NearDupPending.enqueued_at, NearDupPending.id)
        .limit(limit)
        .with_for_update(skip_locked=True)
    )
    rows = await session.execute(
        update(NearDupPending)
        .where(NearDupPending.id.in_(oldest))
        .values(claimed_by_job_id=job_id)
        .returning(NearDupPending.member_id, NearDupPending.reason)
    )
    return [ClaimedMember(r.member_id, r.reason) for r in rows]


async def drain_claimed(session: AsyncSession, job_id: uuid.UUID, member_ids: Iterable[int]) -> int:
    """Delete the rows ``job_id`` still holds for ``member_ids``; a row re-enqueued meanwhile was
    released from the claim by :func:`enqueue_pending` and stays."""
    ids = list(member_ids)
    done = 0
    for start in range(0, len(ids), CHUNK):
        result = await session.execute(
            delete(NearDupPending).where(
                NearDupPending.claimed_by_job_id == job_id,
                NearDupPending.member_id.in_(ids[start : start + CHUNK]),
            )
        )
        done += rows_affected(result)
    return done


async def expire_claimed(
    session: AsyncSession, job_id: uuid.UUID, member_ids: Iterable[int], max_age: dt.timedelta
) -> list[int]:
    """Delete the rows ``job_id`` holds for ``member_ids`` that were enqueued more than
    ``max_age`` ago; returns their member ids (a re-enqueue re-ages a row, so only a member
    that stayed unresolved the whole time expires)."""
    ids = list(member_ids)
    expired: list[int] = []
    for start in range(0, len(ids), CHUNK):
        rows = await session.execute(
            delete(NearDupPending)
            .where(
                NearDupPending.claimed_by_job_id == job_id,
                NearDupPending.member_id.in_(ids[start : start + CHUNK]),
                NearDupPending.enqueued_at < func.now() - max_age,
            )
            .returning(NearDupPending.member_id)
        )
        expired.extend(r.member_id for r in rows)
    return sorted(expired)
