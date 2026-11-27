"""What the learned ranking reads: the memories a person saved or dismissed, with the terms of their score and
the time of the decision.

Every function takes a session inside ``project_tx``. Nothing here writes, and nothing reads an exclusion rule
or a photo: the features are the terms the build stored with each memory (``memory_details.score_terms``).

Statements and the index each uses (the plan test is ``tests/db/test_memories8_plans.py``):

* ``DECISIONS_SQL``, ``decision_page``: ``ix_entity_state_list (project_id, kind, member_count DESC, entity_key)``
  walks the library's memories in keyset pages (``member_count`` bounds the range, the key breaks ties); the
  primary key of ``memory_details`` carries the terms; the newest live ``memory_state_set`` claim of each
  decided memory is one probe of ``ix_claims_entity_fields (subject_entity_key, claim_id)`` per row of the page.
* ``COUNT_SQL``, ``count_decisions``: the same walk of ``ix_entity_state_list``, stopped at the most a fit reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.config.advisory_locks import LIBRARY_RANKING_FIT


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE: Final = 500
"""Decided memories read per page."""
FIRST_COUNT: Final = 2**31 - 1
"""The ``member_count`` bound of the first page: no bound."""

_LOCK: Final = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_RANKING_FIT}, hashtext(CAST(:project AS text)))'  # nosec B608  an int constant
)
DECISIONS_SQL: Final = text(
    'SELECT es.entity_key, es.member_count, es.state, d.kind, d.score_terms, c.claim_id, c.at '
    'FROM entity_state es JOIN memory_details d ON d.entity_key = es.entity_key '
    'JOIN LATERAL (SELECT w.claim_id, w.at FROM claims w WHERE w.subject_entity_key = es.entity_key '
    "AND w.subject_kind = 'entity' AND w.kind NOT IN ('member_added', 'member_removed') "
    "AND w.kind = 'memory_state_set' "
    'AND NOT EXISTS (SELECT 1 FROM claims x WHERE x.withdraws_claim_id = w.claim_id) '
    'ORDER BY w.claim_id DESC LIMIT 1) c ON true '
    "WHERE es.project_id = :project AND es.kind = 'memory' AND es.state IN ('saved', 'dismissed') "
    'AND d.score_terms IS NOT NULL AND es.member_count <= :after_count '
    'AND (es.member_count < :after_count OR es.entity_key > :after_key) '
    'ORDER BY es.member_count DESC, es.entity_key LIMIT :limit'
)
COUNT_SQL: Final = text(
    'SELECT count(*) FROM (SELECT 1 FROM entity_state es JOIN memory_details d '
    'ON d.entity_key = es.entity_key '
    "WHERE es.project_id = :project AND es.kind = 'memory' AND es.state IN ('saved', 'dismissed') "
    'AND d.score_terms IS NOT NULL LIMIT :limit) AS decided'
)


@dataclass(frozen=True)
class DecisionRow:
    """A saved or dismissed memory: its kind, the terms of its score, the person's choice and when it was made."""

    entity_key: int
    member_count: int
    saved: bool
    kind: str
    terms: Mapping[str, float]
    claim_id: int
    decided_at: dt.datetime


async def lock_fit(session: AsyncSession, project: uuid.UUID) -> None:
    """Take the ranking's advisory lock for the library until the transaction ends, so a fit and a change of the
    ranking's state never write the document at once (the second waits and reads the first's result)."""
    await session.execute(_LOCK, {'project': project})


async def decision_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[int, int] | None = None,
    limit: int = PAGE,
) -> list[DecisionRow]:
    """The next ``limit`` decided memories with terms, after ``(member_count, entity_key)`` of the last row of
    the page before (``None`` for the first page)."""
    count, key = after or (FIRST_COUNT, -1)
    rows: Any = await session.execute(
        DECISIONS_SQL,
        {'project': project, 'after_count': count, 'after_key': key, 'limit': limit},
    )
    return [
        DecisionRow(
            r.entity_key,
            r.member_count,
            r.state == 'saved',
            r.kind,
            r.score_terms,
            r.claim_id,
            r.at,
        )
        for r in rows
    ]


async def count_decisions(session: AsyncSession, project: uuid.UUID, limit: int) -> int:
    """How many memories with terms the person saved or dismissed, counted up to ``limit``."""
    found = await session.execute(COUNT_SQL, {'project': project, 'limit': limit})
    return int(found.scalar_one())
