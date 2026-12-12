"""What a phone reads in a photo and the titles it drafts for a memory (chapter 17 INTERFACE sections 4 and 7).

Statements and the index each uses (plans in ``tests/db/test_phone2_plans.py``, as the application role):

* H1 :data:`HINTS_OF_PHOTOS`: the hints of a page of photos, ``pk_phone_hints``. The names of the phones that
  sent them are read by :data:`DEVICE_NAMES` from the primary key of ``phone_devices``.
* H2 :data:`UPSERT_HINTS`: a batch of hints in one statement (``jsonb_to_recordset``), the primary key as the
  conflict arbiter. A batch holds each ``(photo, kind)`` once: ``ON CONFLICT DO UPDATE`` cannot change a row twice.
* H3 :data:`MEMORIES_WANTING_DRAFTS`: the ready memories that want a draft, keyset on ``memory_details``'
  primary key, with the draft's primary key and the memory's ``entity_state`` primary key.
* H4 :data:`DRAFT_OF_MEMORY`: the draft of a memory, ``pk_memory_title_drafts``.
* :data:`STORE_DRAFTS`: a batch of drafts kept only for memories whose revision is still the one the phone read
  (``uq_entities_entity_id``, the primary key of ``entity_state`` and of ``memory_details``).
* H5 :data:`DELETE_KINDS_CHUNK`: up to a limit of the project's hints of some kinds, ``ix_phone_hints_project_id``
  (the purge of faces and of text). H6 :data:`DELETE_KINDS_OF_PHOTOS`: the hints of some kinds of a page of
  photos, ``pk_phone_hints`` (the purge of plate text). H7 :data:`PROJECTS_HOLDING_KINDS`: the projects that
  hold a hint of some kinds, ``ix_phone_hints_project_id`` per project.
* :data:`SET_DRAFT_STATE`: ``used`` or ``dismissed`` for an offered draft, ``pk_memory_title_drafts``.

PostgreSQL 18 ``INSERT ... ON CONFLICT``: https://www.postgresql.org/docs/18/sql-insert.html#SQL-ON-CONFLICT
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

HINTS_OF_PHOTOS: Final = (
    'SELECT photo_key, kind, device_key, model, payload, at FROM phone_hints '
    'WHERE photo_key = ANY(CAST(:photos AS bigint[])) ORDER BY photo_key, kind'
)
DEVICE_NAMES: Final = (
    'SELECT device_key, name FROM phone_devices WHERE device_key = ANY(CAST(:keys AS bigint[]))'
)
UPSERT_HINTS: Final = (
    'INSERT INTO phone_hints (photo_key, kind, project_id, device_key, model, payload, at) '
    'SELECT r.photo_key, r.kind, :project, :device, r.model, r.payload, now() '
    'FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(photo_key bigint, kind text, model text, payload jsonb) '
    'ON CONFLICT (photo_key, kind) DO UPDATE SET device_key = EXCLUDED.device_key, '
    'model = EXCLUDED.model, payload = EXCLUDED.payload, at = EXCLUDED.at'
)
DELETE_KINDS_CHUNK: Final = (
    'DELETE FROM phone_hints WHERE (photo_key, kind) IN ('
    'SELECT photo_key, kind FROM phone_hints WHERE project_id = :project '
    'AND kind = ANY(CAST(:kinds AS text[])) LIMIT :limit)'
)
DELETE_KINDS_OF_PHOTOS: Final = (
    'DELETE FROM phone_hints WHERE photo_key = ANY(CAST(:photos AS bigint[])) '
    'AND kind = ANY(CAST(:kinds AS text[]))'
)
PROJECTS_HOLDING_KINDS: Final = (
    'SELECT p.id AS project_id FROM projects p WHERE EXISTS (SELECT 1 FROM phone_hints h '
    'WHERE h.project_id = p.id AND h.kind = ANY(CAST(:kinds AS text[])))'
)
MEMORIES_WANTING_DRAFTS: Final = (
    'SELECT d.entity_key, e.entity_id, d.kind, d.period_start, d.period_end, es.revision, d.event_entity_key '
    'FROM memory_details d JOIN entities e ON e.entity_key = d.entity_key '
    'JOIN entity_state es ON es.entity_key = d.entity_key '
    'LEFT JOIN memory_title_drafts t ON t.memory_entity_key = d.entity_key '
    "WHERE d.project_id = :project AND d.stage = 'ready' AND d.entity_key > :after "
    "AND (t.memory_entity_key IS NULL OR (t.state = 'offered' AND t.facts_revision < es.revision)) "
    'ORDER BY d.entity_key LIMIT :limit'
)
DRAFT_OF_MEMORY: Final = (
    'SELECT memory_entity_key, draft, facts_revision, state, device_key, at FROM memory_title_drafts '
    'WHERE memory_entity_key = :memory'
)
STORE_DRAFTS: Final = (
    'WITH kept AS (INSERT INTO memory_title_drafts (memory_entity_key, project_id, device_key, draft, facts_revision, state, at) '
    "SELECT e.entity_key, :project, :device, r.draft, r.revision, 'offered', now() "
    'FROM jsonb_to_recordset(CAST(:rows AS jsonb)) AS r(memory_id uuid, draft text, revision bigint) '
    "JOIN entities e ON e.project_id = :project AND e.entity_id = r.memory_id AND e.kind = 'memory' "
    "JOIN memory_details d ON d.entity_key = e.entity_key AND d.stage = 'ready' "
    'JOIN entity_state es ON es.entity_key = e.entity_key AND es.revision = r.revision '
    'ON CONFLICT (memory_entity_key) DO UPDATE SET device_key = EXCLUDED.device_key, '
    'draft = EXCLUDED.draft, facts_revision = EXCLUDED.facts_revision, state = EXCLUDED.state, '
    'at = EXCLUDED.at '
    "WHERE memory_title_drafts.state = 'offered' "
    'OR memory_title_drafts.facts_revision < EXCLUDED.facts_revision '
    'RETURNING memory_entity_key) '
    'SELECT e.entity_id FROM kept k JOIN entities e ON e.entity_key = k.memory_entity_key'
)
SET_DRAFT_STATE: Final = (
    'UPDATE memory_title_drafts SET state = :state '
    "WHERE memory_entity_key = :memory AND state = 'offered' RETURNING memory_entity_key"
)


@dataclass(frozen=True)
class Hint:
    photo_key: int
    kind: str
    device_key: int | None
    model: str
    payload: Any
    at: dt.datetime


@dataclass(frozen=True)
class WantingMemory:
    entity_key: int
    entity_id: uuid.UUID
    kind: str
    period_start: dt.date
    period_end: dt.date
    revision: int
    event_key: int | None


@dataclass(frozen=True)
class Draft:
    memory_entity_key: int
    draft: str
    facts_revision: int
    state: str
    device_key: int | None
    at: dt.datetime


async def hints_of(session: AsyncSession, photo_keys: Sequence[int]) -> list[Hint]:
    """The hints of the photos, by photo then kind (H1); empty for no keys."""
    if not photo_keys:
        return []
    rows = await session.execute(text(HINTS_OF_PHOTOS), {'photos': sorted(set(photo_keys))})
    return [Hint(r.photo_key, r.kind, r.device_key, r.model, r.payload, r.at) for r in rows]


async def device_names(session: AsyncSession, keys: Sequence[int]) -> dict[int, str]:
    """The names of the phones among ``keys``; a phone that was forgotten has none."""
    if not keys:
        return {}
    rows = await session.execute(text(DEVICE_NAMES), {'keys': sorted(set(keys))})
    return {int(r.device_key): r.name for r in rows}


async def upsert_hints(
    session: AsyncSession,
    project: uuid.UUID,
    device_key: int,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Keep ``rows`` (``photo_key``, ``kind``, ``model``, ``payload``; each pair once) in one statement (H2)."""
    if rows:
        await session.execute(
            text(UPSERT_HINTS),
            {'project': project, 'device': device_key, 'rows': json.dumps(list(rows))},
        )


async def delete_kinds(
    session: AsyncSession, project: uuid.UUID, kinds: Collection[str], limit: int
) -> int:
    """Delete up to ``limit`` of the project's hints of ``kinds`` (H5); how many went."""
    done = await session.execute(
        text(DELETE_KINDS_CHUNK), {'project': project, 'kinds': sorted(kinds), 'limit': limit}
    )
    return int(done.rowcount)  # type: ignore[attr-defined]  # a DELETE's CursorResult


async def delete_kinds_of_photos(
    session: AsyncSession, photo_keys: Sequence[int], kinds: Collection[str]
) -> int:
    """Delete the hints of ``kinds`` of the photos (H6); how many went."""
    if not photo_keys:
        return 0
    done = await session.execute(
        text(DELETE_KINDS_OF_PHOTOS), {'photos': sorted(set(photo_keys)), 'kinds': sorted(kinds)}
    )
    return int(done.rowcount)  # type: ignore[attr-defined]  # a DELETE's CursorResult


async def projects_holding(session: AsyncSession, kinds: Collection[str]) -> list[uuid.UUID]:
    """The projects that hold a hint of ``kinds`` (H7); the session sees every project."""
    rows = await session.execute(text(PROJECTS_HOLDING_KINDS), {'kinds': sorted(kinds)})
    return [r.project_id for r in rows]


async def memories_wanting_drafts(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[WantingMemory]:
    """Up to ``limit`` ready memories after the key ``after`` that have no draft, or an offered draft of an
    older revision (H3). A used or dismissed draft is not asked for again."""
    rows = await session.execute(
        text(MEMORIES_WANTING_DRAFTS), {'project': project, 'after': after, 'limit': limit}
    )
    return [
        WantingMemory(
            r.entity_key,
            r.entity_id,
            r.kind,
            r.period_start,
            r.period_end,
            r.revision,
            r.event_entity_key,
        )
        for r in rows
    ]


async def draft_of(session: AsyncSession, memory_key: int) -> Draft | None:
    """The draft of a memory (H4)."""
    row = (await session.execute(text(DRAFT_OF_MEMORY), {'memory': memory_key})).one_or_none()
    if row is None:
        return None
    return Draft(
        row.memory_entity_key, row.draft, row.facts_revision, row.state, row.device_key, row.at
    )


async def store_drafts(
    session: AsyncSession,
    project: uuid.UUID,
    device_key: int,
    rows: Sequence[Mapping[str, Any]],
) -> set[uuid.UUID]:
    """Keep the drafts of ``rows`` (``memory_id``, ``draft``, ``revision``) whose memory is ready and still at
    that revision; the ids of the memories whose draft was kept."""
    if not rows:
        return set()
    found = await session.execute(
        text(STORE_DRAFTS),
        {'project': project, 'device': device_key, 'rows': json.dumps(list(rows))},
    )
    return set(found.scalars())


async def set_draft_state(session: AsyncSession, memory_key: int, state: str) -> bool:
    """Set an offered draft to ``used`` or ``dismissed``; whether a draft was offered."""
    found = await session.execute(text(SET_DRAFT_STATE), {'memory': memory_key, 'state': state})
    return found.first() is not None
