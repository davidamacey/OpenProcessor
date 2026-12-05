"""The set reads of the memories knowledge graph's stages and triggers (``knowledge_graph_plan.md`` section 9).

Every function takes a session already inside ``project_tx``. Reads are by set or by keyset, never one statement per
row. The statement and the index each uses:

* G1 :func:`presence_chunk`: the next events of the project by ``event_details`` primary key, their shown photos by the
  primary key of ``membership_state`` and ``photo_state``, the faces of those photos by ``ix_faces_photo_key``, and
  the primary keys of ``face_state`` and ``entity_state``: one statement per chunk, no per-row subplan.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.db.queries.library_filter.visibility import visibility_clause
from src.db.repos.library_memory_person_reads import OWNING
from src.domain.graph_people import PresenceRow


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

MAX_EVENTS: Final = 5_000
"""The most events one presence chunk may read (a chunk of the build is 2,000)."""

# G1: per event of the chunk, one row per shown photo that holds an owning face of a live, visible person, with the
# persons in it and the event's shown-photo count; an event with no such photo comes back as one row without a photo.
# ``visibility_clause('default')`` is a constant over ``photo_state s`` (no trashed, hidden, archived or locked photo).
PRESENCE_SQL = text(
    'WITH ev AS (SELECT d.entity_key, d.start_local, d.end_local FROM event_details d '  # nosec B608  constant fragments; values are bound
    'JOIN entities en ON en.entity_key = d.entity_key '
    "WHERE d.project_id = :p AND d.entity_key > :after AND en.kind = 'event' "
    'ORDER BY d.entity_key LIMIT :n), '
    'shown AS (SELECT ev.entity_key AS event_key, m.subject_key AS photo_key, '
    'count(*) OVER (PARTITION BY ev.entity_key) AS n_shown '
    'FROM ev JOIN membership_state m ON m.entity_key = ev.entity_key AND m.project_id = :p '
    "AND m.subject_kind = 'photo' "
    'JOIN photo_state s ON s.photo_key = m.subject_key AND s.project_id = :p '
    f'WHERE {visibility_clause("default")}), '
    'who AS (SELECT sh.event_key, sh.photo_key, sh.n_shown, '
    'array_agg(DISTINCT fs.person_entity_key) AS persons '
    'FROM shown sh JOIN faces f ON f.photo_key = sh.photo_key AND f.project_id = :p '
    'JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = ANY(:owning) '
    'JOIN entity_state es ON es.entity_key = fs.person_entity_key '
    "AND es.kind = 'person' AND es.merged_into IS NULL AND NOT es.hidden "
    'GROUP BY sh.event_key, sh.photo_key, sh.n_shown) '
    'SELECT ev.entity_key AS event_key, ev.start_local, ev.end_local, w.n_shown, w.photo_key, '
    'w.persons FROM ev LEFT JOIN who w ON w.event_key = ev.entity_key '
    'ORDER BY ev.entity_key, w.photo_key'
)


async def presence_chunk(
    session: AsyncSession, project: uuid.UUID, after_key: int, limit: int
) -> list[PresenceRow]:
    """The presence rows of the next ``limit`` events after ``after_key`` (keyset on the event key), in event order.
    Continue from the last event key of a page that holds ``limit`` events; fewer is the end.

    Raises:
        ValueError: ``limit`` is not 1 to :data:`MAX_EVENTS`.
    """
    if not 1 <= limit <= MAX_EVENTS:
        msg = f'limit must be 1 to {MAX_EVENTS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(
        PRESENCE_SQL, {'p': project, 'after': after_key, 'n': limit, 'owning': list(OWNING)}
    )
    return [
        PresenceRow(
            int(r.event_key),
            r.start_local,
            r.end_local,
            None if r.n_shown is None else int(r.n_shown),
            None if r.photo_key is None else int(r.photo_key),
            tuple(int(p) for p in r.persons or ()),
        )
        for r in rows
    ]
