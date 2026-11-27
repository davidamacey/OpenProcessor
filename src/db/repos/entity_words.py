"""Reads of the words of the collections: the note and revision of an event, trip or memory, and the
typed-word search over their titles, descriptions and notes (statement N1).

Every function takes a session inside ``project_tx`` and never writes: a note is a claim
(:mod:`src.services.library.notes`) folded into ``entity_state.note``.

Statements and the index each uses (plan tests: ``tests/db/test_entity_words_plans.py``):

* ``note_target``: ``uq_entities_entity_id`` (project, wire id), then the primary key of ``entity_state``.
* ``notes_of``: the primary key of ``entity_state``, by a set of keys.
* ``find_collections`` (N1): ``ix_entity_state_words``, a bitmap scan of the expression index, then the
  primary key of ``entities``.
* ``accepted_description``: ``ix_calendar_matches_event_entity_key``, then the primary key of ``calendar_events``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.models.gallery import COLLECTION_WORDS, COLLECTION_WORDS_WHERE
from src.db.search_config import SEARCH_CONFIG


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


COLLECTION_LIMIT = 10
"""The collections one search names: a line above the photos, not a second list."""

# the headline of the line a match came from: the note, else the description; ``StartSel`` and
# ``StopSel`` are empty because the person's own text is served as it was written
_HEADLINE = '\'MaxFragments=1, MaxWords=24, MinWords=8, StartSel="", StopSel=""\''

# The inner select is the statement over ``entity_state`` alone, so the column names in
# ``COLLECTION_WORDS`` are unambiguous and the planner reads the expression index ``ix_entity_state_words``
# (its predicate ``COLLECTION_WORDS_WHERE`` is part of this WHERE); the project is filtered after the
# bitmap scan. A dismissed memory, a hidden or merged entity is never found. ``ts_headline`` runs on the
# at most ``COLLECTION_LIMIT`` rows the inner select keeps, as the PostgreSQL manual advises
# (https://www.postgresql.org/docs/18/textsearch-controls.html#TEXTSEARCH-HEADLINE).
FIND_COLLECTIONS = text(
    'SELECT f.entity_key, e.entity_id, f.kind, f.name, '  # nosec B608  constant fragments; values are bound
    f"CASE WHEN to_tsvector('{SEARCH_CONFIG}', coalesce(f.note, '')) @@ f.q "
    f"THEN ts_headline('{SEARCH_CONFIG}', f.note, f.q, {_HEADLINE}) "
    f"WHEN to_tsvector('{SEARCH_CONFIG}', coalesce(f.description, '')) @@ f.q "
    f"THEN ts_headline('{SEARCH_CONFIG}', f.description, f.q, {_HEADLINE}) END AS snippet "
    'FROM (SELECT entity_key, kind, name, description, note, updated_at, '
    f"websearch_to_tsquery('{SEARCH_CONFIG}', CAST(:words AS text)) AS q "
    'FROM entity_state '
    f'WHERE project_id = :project AND {COLLECTION_WORDS_WHERE} '
    "AND NOT hidden AND merged_into IS NULL AND (kind <> 'memory' OR state <> 'dismissed') "
    f"AND {COLLECTION_WORDS} @@ websearch_to_tsquery('{SEARCH_CONFIG}', CAST(:words AS text)) "
    'ORDER BY updated_at DESC, entity_key DESC LIMIT :limit) f '
    'JOIN entities e ON e.entity_key = f.entity_key '
    'ORDER BY f.updated_at DESC, f.entity_key DESC'
)


@dataclass(frozen=True)
class CollectionRow:
    """A collection whose words match: ``snippet`` is the matching line of its note or description,
    ``None`` when only the title matched."""

    entity_key: int
    entity_id: uuid.UUID
    kind: str
    name: str | None
    snippet: str | None


async def find_collections(
    session: AsyncSession, project: uuid.UUID, words: str, *, limit: int = COLLECTION_LIMIT
) -> list[CollectionRow]:
    """Statement N1: the events, trips, albums and memories of the project whose title, description or
    note match the typed ``words`` (``websearch_to_tsquery``, the configuration of the photo word
    search), newest change first, at most ``limit``. Not yet checked for what the person may see."""
    rows = await session.execute(
        FIND_COLLECTIONS, {'project': project, 'words': words, 'limit': limit}
    )
    return [CollectionRow(r.entity_key, r.entity_id, r.kind, r.name, r.snippet) for r in rows]
