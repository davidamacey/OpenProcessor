"""The reads of the library's view: whether it holds a locked, hidden or trashed photo, the rules'
revisions and the fingerprint of what the view leaves out (the digest of a stored result)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.exclusions import PERSON_MERGES_SQL, VIEW_REVISIONS_SQL
from src.db.queries.totals import rows_in_budget


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_ANY_LOCKED = text('SELECT EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND locked)')
_ANY_UNLISTED = text(
    'SELECT EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND hidden) '
    'OR EXISTS (SELECT 1 FROM photo_state WHERE project_id = :p AND trashed_at IS NOT NULL)'
)
_VIEW_REVISIONS = text(VIEW_REVISIONS_SQL)
_PERSON_MERGES = text(PERSON_MERGES_SQL)


def _statement(sql: str) -> Any:
    return text(sql)


async def any_locked(session: AsyncSession, project: uuid.UUID) -> Any:
    """Whether the library holds a locked photo."""
    return (await session.execute(_ANY_LOCKED, {'p': project})).scalar_one()


async def any_unlisted(session: AsyncSession, project: uuid.UUID) -> Any:
    """Whether the library holds a hidden photo or one in the trash."""
    return (await session.execute(_ANY_UNLISTED, {'p': project})).scalar_one()


async def view_revisions(
    session: AsyncSession, project: uuid.UUID, levels: Sequence[str]
) -> list[Any]:
    """The id, revision and last change of each enabled rule of the view levels ``levels``."""
    found = await session.execute(_VIEW_REVISIONS, {'project': project, 'levels': list(levels)})
    return list(found.all())


async def person_merges(session: AsyncSession, project: uuid.UUID) -> Any:
    """The fingerprint of the library's person merges."""
    return (await session.execute(_PERSON_MERGES, {'project': project})).scalar_one()


async def left_out_fingerprint(
    session: AsyncSession, sql: str, params: Mapping[str, Any], budget_ms: int
) -> list[Any] | None:
    """The rows of the fingerprint statement ``sql`` read inside ``budget_ms``, or ``None`` when it
    ran over."""
    return await rows_in_budget(session, _statement(sql), params, budget_ms)
