"""The persons a ``block`` or ``hide`` rule keeps out of the graph (``knowledge_graph_plan.md`` section 11).

An excluded person is not a presence node: no ``present_at``, no ``with``, no ``member``, never a group seed. The
rules are read as they stand now (the library scope the memories' eligibility reads), so a rule added a second ago
counts. A rule that cannot be read raises and the build stops before any stage writes (fail closed).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.queries.library_filter.exclusions import rules_of
from src.db.session import project_tx
from src.domain.library_visibility import CREATED_LEVELS, PERSON_RULE
from src.services.library import query


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope


def persons_of(scope: LibraryScope) -> frozenset[int]:
    """The ``entity_key`` of every person under an enabled person rule of level ``block`` or ``hide`` in ``scope``
    (the live end of the person's merge chain)."""
    return frozenset(
        rule.person_key
        for rule in rules_of(scope)
        if rule.subject_kind == PERSON_RULE
        and rule.level in CREATED_LEVELS
        and rule.person_key is not None
    )


async def excluded_persons_in(session: AsyncSession, project: uuid.UUID) -> frozenset[int]:
    """:func:`excluded_persons` for a session already inside ``project_tx``."""
    return persons_of(await query.library_scope(session, project, positions=False))


async def excluded_persons(session: AsyncSession, project: uuid.UUID) -> frozenset[int]:
    """The ``entity_key`` of every person under an enabled person rule of level ``block`` or ``hide`` (the live end
    of the person's merge chain); ``session`` is not inside ``project_tx``."""
    async with project_tx(session, project):
        return await excluded_persons_in(session, project)
