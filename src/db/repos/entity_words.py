"""Reads of the words of the collections: the note and revision of an event, trip or memory, and the
typed-word search over their titles, descriptions and notes (statement N1).

Every function takes a session inside ``project_tx`` and never writes: a note is a claim
(:mod:`src.services.library.notes`) folded into ``entity_state.note``.

Statements and the index each uses (plan tests: ``tests/db/test_entity_words_plans.py``):

* ``note_target``: ``uq_entities_entity_id`` (project, wire id), then the primary key of ``entity_state``.
* ``notes_of``: the primary key of ``entity_state``, by a set of keys.
* ``accepted_description``: ``ix_calendar_matches_event_entity_key``, then the primary key of ``calendar_events``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())


@dataclass(frozen=True)
class NoteTarget:
    """An entity a note could go on: its key, its kind and the revision a change is checked against."""

    entity_key: int
    kind: str
    revision: int


@dataclass(frozen=True)
class NoteState:
    note: str | None
    revision: int


async def note_target(
    session: AsyncSession, project: uuid.UUID, entity_id: uuid.UUID
) -> NoteTarget | None:
    """The entity with this wire id, of any kind (the caller decides whether it takes a note);
    ``None`` when the library holds none."""
    row = (
        await session.execute(
            text(
                'SELECT es.entity_key, es.kind, es.revision FROM entities e '
                'JOIN entity_state es ON es.entity_key = e.entity_key '
                'WHERE e.project_id = :project AND e.entity_id = :id'
            ),
            {'project': project, 'id': entity_id},
        )
    ).first()
    return None if row is None else NoteTarget(row.entity_key, row.kind, row.revision)


async def notes_of(session: AsyncSession, entity_keys: Sequence[int]) -> dict[int, NoteState]:
    """The note and the revision of each entity, in one read by key; an unknown key is absent."""
    if not entity_keys:
        return {}
    rows = await session.execute(
        text(
            'SELECT entity_key, note, revision FROM entity_state WHERE entity_key = ANY(:keys)'
        ).bindparams(bindparam('keys', type_=_KEYS)),
        {'keys': sorted(set(entity_keys))},
    )
    return {r.entity_key: NoteState(r.note, r.revision) for r in rows}


async def accepted_description(
    session: AsyncSession, entity_key: int
) -> tuple[str | None, str] | None:
    """``(description, visibility)`` of the entry of the event's accepted calendar match, the best one
    when several are accepted; ``None`` when no match is accepted. Read by
    ``ix_calendar_matches_event_entity_key`` and the primary key of ``calendar_events``."""
    row = (
        await session.execute(
            text(
                'SELECT c.description, c.visibility FROM calendar_matches m '
                'JOIN calendar_events c ON c.calendar_event_key = m.calendar_event_key '
                "WHERE m.event_entity_key = :key AND m.state = 'accepted' "
                'ORDER BY m.score DESC, m.match_key LIMIT 1'
            ),
            {'key': entity_key},
        )
    ).first()
    return None if row is None else (row.description, row.visibility)
