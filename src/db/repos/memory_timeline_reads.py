"""Reads of a memory for its slideshow timeline: the memory, the person's stored timeline, its members.

Every function takes a session already inside ``project_tx``. A memory is an ``entities`` row of kind
``memory`` (``uq_entities_entity_id``); the person's edit is its ``memory_timelines`` row (primary key
``entity_key``, written only by the fold of the ``memory_timeline_set`` claims); its photos are the
``membership_state`` rows of the entity (primary key ``(entity_key, subject_kind, subject_key)``, which
folds the generator's edges with the person's additions and removals), in the generator's order from
``memory_member_details`` and ``memory_chapters`` (primary keys leading with ``entity_key``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.visibility import visibility_clause


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MEMORY_SQL = text(
    'SELECT e.entity_key, s.name, d.subtitle FROM entities e '
    'LEFT JOIN entity_state s ON s.entity_key = e.entity_key '
    'LEFT JOIN memory_details d ON d.entity_key = e.entity_key '
    "WHERE e.project_id = :project AND e.entity_id = :memory_id AND e.kind = 'memory'"
)
STORED_SQL = text(
    'SELECT timeline, revision FROM memory_timelines WHERE entity_key = :entity AND project_id = :project'
)
REVISION_SQL = text(
    'SELECT revision FROM memory_timelines WHERE entity_key = :entity AND project_id = :project'
)
MEMBERS_SQL = text(
    'SELECT m.subject_key AS photo_key, p.image_id, d.chapter_idx, c.title AS chapter_title, '
    'd.caption FROM membership_state m '
    'JOIN photos p ON p.photo_key = m.subject_key '
    'LEFT JOIN memory_member_details d ON d.entity_key = m.entity_key AND d.photo_key = m.subject_key '
    'LEFT JOIN memory_chapters c ON c.entity_key = d.entity_key AND c.idx = d.chapter_idx '
    "WHERE m.entity_key = :entity AND m.project_id = :project AND m.subject_kind = 'photo' "
    'ORDER BY d.chapter_idx NULLS LAST, d.position NULLS LAST, m.subject_key LIMIT :limit'
)


# A photo a person removed from view (the trash, or the library's hidden flag) is in neither list the
# library filter calls "default" and "archived"; an archived photo is still shown to a created output.
SHOWN_SQL = text(
    'SELECT s.photo_key FROM photo_state s WHERE s.photo_key = ANY(CAST(:keys AS bigint[])) '  # nosec B608  constant fragments; values are bound
    f'AND s.project_id = :project AND (({visibility_clause("default")}) '
    f'OR ({visibility_clause("archived")}))'
)


@dataclass(frozen=True)
class MemoryRow:
    entity_key: int
    name: str | None
    subtitle: str | None


@dataclass(frozen=True)
class StoredTimeline:
    timeline: dict[str, Any]
    revision: int


@dataclass(frozen=True)
class MemberRow:
    """One photo of a memory; the chapter columns are empty for a photo a person added."""

    photo_key: int
    image_id: uuid.UUID
    chapter_idx: int | None
    chapter_title: str | None
    caption: str | None


async def memory_row(
    session: AsyncSession, project: uuid.UUID, memory_id: uuid.UUID
) -> MemoryRow | None:
    """The memory with this wire id, its title (``entity_state.name``) and subtitle."""
    row = (
        await session.execute(MEMORY_SQL, {'project': project, 'memory_id': memory_id})
    ).one_or_none()
    return None if row is None else MemoryRow(row.entity_key, row.name, row.subtitle)


async def stored_timeline(
    session: AsyncSession, project: uuid.UUID, entity_key: int
) -> StoredTimeline | None:
    """The person's stored timeline of the memory with its revision, or ``None`` before any edit
    (and after every edit was undone)."""
    row = (
        await session.execute(STORED_SQL, {'entity': entity_key, 'project': project})
    ).one_or_none()
    return None if row is None else StoredTimeline(row.timeline, row.revision)


async def timeline_revision(session: AsyncSession, project: uuid.UUID, entity_key: int) -> int:
    """The revision of the stored timeline (the count of its claims and their withdraws); 0 with none."""
    found = (
        await session.execute(REVISION_SQL, {'entity': entity_key, 'project': project})
    ).scalar_one_or_none()
    return 0 if found is None else int(found)


async def shown_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> list[int]:
    """The keys of ``photo_keys`` that are neither trashed nor hidden, in the given order (one
    primary-key read of ``photo_state``)."""
    if not photo_keys:
        return []
    found = await session.execute(SHOWN_SQL, {'keys': sorted(set(photo_keys)), 'project': project})
    shown = {int(k) for k in found.scalars()}
    return [k for k in photo_keys if k in shown]


async def member_rows(
    session: AsyncSession, project: uuid.UUID, entity_key: int, limit: int
) -> list[MemberRow]:
    """The first ``limit`` photos of the memory in the generator's order (by chapter, then place in
    it), the photos a person added last."""
    rows = await session.execute(
        MEMBERS_SQL, {'entity': entity_key, 'project': project, 'limit': limit}
    )
    return [
        MemberRow(r.photo_key, r.image_id, r.chapter_idx, r.chapter_title, r.caption) for r in rows
    ]
