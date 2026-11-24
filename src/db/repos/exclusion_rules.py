"""The guards of a library's exclusion-rule writes: the project's rule lock and the reads it guards.

A rule write (create, enable, undo of a delete) and a switch of the location policy take
:func:`lock_rules` first in their transaction, then read what they check (the number of rules, an
enabled place rule, the policy), so two concurrent writers cannot both pass a check the other one
breaks. The lock is a transaction-level advisory lock, released at commit or rollback (PostgreSQL 18,
13.3.5 "Advisory Locks" and 9.28.10 "Advisory Lock Functions",
https://www.postgresql.org/docs/18/explicit-locking.html). Every function takes a session inside
``project_tx``; the reads are bounded by the 200 rules of a library (``uq_exclusion_rules_rule_id``,
led by ``project_id``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import text

from src.config.advisory_locks import LIBRARY_EXCLUSION_RULES
from src.db.queries.library_filter.exclusions import LIVE_DECISION_PHOTOS_SQL


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

_LOCK = text(
    f'SELECT pg_advisory_xact_lock({LIBRARY_EXCLUSION_RULES}, hashtext(CAST(:project AS text)))'  # nosec B608  an int constant
)
_PLACE_RULE_ENABLED = text(
    'SELECT EXISTS (SELECT 1 FROM exclusion_rules WHERE project_id = :project AND enabled '
    "AND subject_kind = 'place')"
)


async def lock_rules(session: AsyncSession, project: uuid.UUID) -> None:
    """Hold the library's rule lock to the end of the transaction."""
    await session.execute(_LOCK, {'project': project})


async def live_decision_photos(
    session: AsyncSession, project: uuid.UUID, rule_id: uuid.UUID | str
) -> list[int]:
    """The photos a live forced or released claim names the rule on, in key order."""
    found = await session.execute(
        text(LIVE_DECISION_PHOTOS_SQL), {'project': project, 'rule_id': str(rule_id)}
    )
    return [int(k) for k in found.scalars()]


async def place_rule_enabled(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether an enabled exclusion rule of the library names a place."""
    return bool((await session.execute(_PLACE_RULE_ENABLED, {'project': project})).scalar_one())


__all__ = ['live_decision_photos', 'lock_rules', 'place_rule_enabled']
