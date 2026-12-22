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

from src.db.repos.library_memory_reads import NOT_ABOUT_EXCLUDED


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Collection

    from sqlalchemy.ext.asyncio import AsyncSession

MEMORY_SQL = text(
    'SELECT e.entity_key, s.name, d.subtitle, d.mood, d.kind, d.title_source, d.period_start, e.machine_name '  # nosec B608  constant fragments; values are bound
    'FROM entities e '
    'LEFT JOIN entity_state s ON s.entity_key = e.entity_key '
    'LEFT JOIN memory_details d ON d.entity_key = e.entity_key '
    "WHERE e.project_id = :project AND e.entity_id = :memory_id AND e.kind = 'memory' "
    f'{NOT_ABOUT_EXCLUDED}'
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


@dataclass(frozen=True)
class MemoryRow:
    entity_key: int
    name: str | None
    subtitle: str | None
    mood: str | None
    kind: str | None
    title_source: str | None
    period_start: dt.date | None
    machine_name: str | None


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
    session: AsyncSession, project: uuid.UUID, memory_id: uuid.UUID, excluded: Collection[int]
) -> MemoryRow | None:
    """The memory with this wire id, its title (``entity_state.name``), subtitle, mood and what says which title
    it is; ``None`` for a memory about one of the ``excluded`` persons or about a group with one among its members
    (:data:`NOT_ABOUT_EXCLUDED`)."""
    row = (
        await session.execute(
            MEMORY_SQL,
            {'project': project, 'memory_id': memory_id, 'excluded_persons': sorted(set(excluded))},
        )
    ).one_or_none()
    return None if row is None else MemoryRow(**dict(row._mapping))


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
