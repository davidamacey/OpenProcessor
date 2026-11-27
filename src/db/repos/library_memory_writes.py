"""Writes and bookkeeping reads of the memories build: the stored memories of a kind, what the person
already keeps, and the generator's rows (details, chapters, member details).

Every function takes a session inside ``project_tx``. The generator writes one memory per transaction:
the caller holds the memory's entity (rank 4) and then its photos (rank 5) first. A person's edits are
claims folded by :func:`src.db.repos.gallery_state.store_entity_states`; nothing here touches them.

Statements and the index each uses (the plan tests are ``tests/db/test_memory_plans.py``):

* ``stored_page``: ``ix_memory_details_period (project_id, period_start DESC, entity_key DESC)``, keyset;
  the primary keys of ``entity_state`` and ``entities`` for the state and the creation time.
* ``kind_history``, ``kept_photo_sets``: each reads the project's memories (all of
  them, or all of a kind: the build's bookkeeping), so the plan test names no index for them, only that
  no large table is scanned. ``memory_details`` is read by its project (``ix_memory_details_period``
  leads with ``project_id``); in ``kind_history`` and ``kept_photo_sets`` ``entity_state`` is bounded by
  ``project_id`` and ``kind = 'memory'`` in the join (``ix_entity_state_list``), never read whole; ``entities`` and ``memory_member_details`` by their
  primary keys.
* ``earlier_sets`` (statement C1, the twin test): ``ix_memory_details_period`` bounds the period range by
  ``period_start``; the primary keys of ``entity_state`` and ``memory_member_details`` (it leads with
  ``entity_key``). The plan test is in ``tests/db/test_memories8_plans.py``.
* ``mark_seen``, ``mark_ready``, ``set_new_photo_count``: the primary key of ``memory_details``.
* ``edge_photos``, ``delete_edges_except``: the primary key of ``entity_edges`` (leads with ``entity_key``).
* ``write_details``: the primary key of ``memory_details`` (upsert). ``replace_chapters`` and
  ``replace_members``: the primary keys of ``memory_chapters`` and ``memory_member_details`` (both lead
  with ``entity_key``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import delete, insert, text

from src.db.models.library_advanced import MemberDetail, MemoryChapter, MemoryDetail
from src.db.repos.upserts import any_of, upsert_distinct


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class StoredMemory:
    entity_key: int
    kind: str
    subject: str | None
    period_start: dt.date
    period_end: dt.date
    state: str
    seen_at: dt.datetime | None
    stage: str = 'ready'
    ready_at: dt.datetime | None = None
    built_at: dt.datetime | None = None


@dataclass(frozen=True)
class KindHistory:
    """How a kind did with the person: how many were dismissed and when one was last seen."""

    n_dismissed: int
    last_seen: dt.datetime | None


async def stored_page(
    session: AsyncSession,
    project: uuid.UUID,
    kind: str,
    after: tuple[dt.date, int] | None,
    limit: int,
) -> list[StoredMemory]:
    """A page of the memories of ``kind``, newest period first, after a keyset position."""
    rows = await session.execute(
        text(
            "SELECT d.entity_key, d.kind, d.reasons->>'subject' AS subject, d.period_start, "
            'd.period_end, s.state, d.seen_at, d.stage, d.ready_at, d.built_at FROM memory_details d '
            'JOIN entity_state s ON s.entity_key = d.entity_key '
            'WHERE d.project_id = :project AND d.kind = :kind '
            'AND (CAST(:after_start AS date) IS NULL '
            'OR (d.period_start, d.entity_key) < (CAST(:after_start AS date), :after_key)) '
            'ORDER BY d.period_start DESC, d.entity_key DESC LIMIT :limit'
        ),
        {
            'project': project,
            'kind': kind,
            'after_start': None if after is None else after[0],
            'after_key': 0 if after is None else after[1],
            'limit': limit,
        },
    )
    return [StoredMemory(**dict(r._mapping)) for r in rows]


async def kind_history(session: AsyncSession, project: uuid.UUID, kind: str) -> KindHistory:
    """The dismissed count and the latest ``seen_at`` of the memories of ``kind``."""
    row = (
        await session.execute(
            text(
                "SELECT count(*) FILTER (WHERE s.state = 'dismissed') AS n_dismissed, "
                'max(d.seen_at) AS last_seen FROM memory_details d '
                'JOIN entity_state s ON s.entity_key = d.entity_key '
                "AND s.project_id = :project AND s.kind = 'memory' "
                'WHERE d.project_id = :project AND d.kind = :kind'
            ),
            {'project': project, 'kind': kind},
        )
    ).one()
    return KindHistory(int(row.n_dismissed), row.last_seen)


async def kept_photo_sets(
    session: AsyncSession, project: uuid.UUID, seen_since: dt.datetime
) -> list[frozenset[int]]:
    """The photos of every memory the person saved or saw since ``seen_since``, one set each: a new
    memory that shares most of its photos with one of them is not offered."""
    rows = await session.execute(
        text(
            'SELECT m.entity_key, m.photo_key FROM memory_details d '
            'JOIN entity_state s ON s.entity_key = d.entity_key '
            "AND s.project_id = :project AND s.kind = 'memory' "
            'JOIN memory_member_details m ON m.entity_key = d.entity_key '
            "WHERE d.project_id = :project AND (s.state = 'saved' OR d.seen_at >= :since)"
        ),
        {'project': project, 'since': seen_since},
    )
    sets: dict[int, set[int]] = {}
    for r in rows:
        sets.setdefault(r.entity_key, set()).add(r.photo_key)
    return [frozenset(photos) for photos in sets.values()]


@dataclass(frozen=True)
class EarlierSet:
    """The photos of a stored, not dismissed memory of an earlier kind of the catalogue order."""

    entity_key: int
    period_start: dt.date
    period_end: dt.date
    photos: frozenset[int]


# Statement C1 (lane L-M1b): the photos of the stored, not dismissed memories of the earlier kinds whose period
# touches a range. ``ix_memory_details_period`` bounds the range by ``period_start``; ``entity_state`` and
# ``memory_member_details`` by their primary keys. Never ``membership_state``.
EARLIER_SETS_SQL = text(
    'SELECT d.entity_key, d.period_start, d.period_end, m.photo_key FROM memory_details d '
    'JOIN entity_state s ON s.entity_key = d.entity_key '
    'JOIN memory_member_details m ON m.entity_key = d.entity_key '
    'WHERE d.project_id = :project AND d.kind = ANY(CAST(:kinds AS text[])) '
    "AND d.period_start <= :hi AND d.period_end >= :lo AND s.state <> 'dismissed'"
)


async def earlier_sets(
    session: AsyncSession, project: uuid.UUID, kinds: Sequence[str], lo: dt.date, hi: dt.date
) -> list[EarlierSet]:
    """The photo sets the twin test of a slice compares with (statement C1), read once per slice."""
    if not kinds:
        return []
    rows = await session.execute(
        EARLIER_SETS_SQL, {'project': project, 'kinds': list(kinds), 'lo': lo, 'hi': hi}
    )
    found: dict[int, tuple[dt.date, dt.date, set[int]]] = {}
    for r in rows:
        found.setdefault(r.entity_key, (r.period_start, r.period_end, set()))[2].add(r.photo_key)
    return [EarlierSet(k, a, b, frozenset(p)) for k, (a, b, p) in found.items()]


async def mark_seen(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int], now: dt.datetime
) -> int:
    """Set ``seen_at`` on the memories not seen yet; the rows changed."""
    if not entity_keys:
        return 0
    result = await session.execute(
        text(
            'UPDATE memory_details SET seen_at = :now WHERE project_id = :project '
            'AND entity_key = ANY(CAST(:keys AS bigint[])) AND seen_at IS NULL'
        ),
        {'now': now, 'project': project, 'keys': sorted(set(entity_keys))},
    )
    return int(getattr(result, 'rowcount', 0) or 0)


async def set_new_photo_count(
    session: AsyncSession, project: uuid.UUID, entity_key: int, n: int
) -> bool:
    """Set ``n_new_photos`` of a saved memory (the only column the nightly build writes of it); ``False``
    when it already held ``n``. The primary key of ``memory_details``."""
    result = await session.execute(
        text(
            'UPDATE memory_details SET n_new_photos = :n WHERE project_id = :project '
            'AND entity_key = :key AND n_new_photos IS DISTINCT FROM :n'
        ),
        {'n': n, 'project': project, 'key': entity_key},
    )
    return bool(getattr(result, 'rowcount', 0))


async def mark_ready(
    session: AsyncSession, project: uuid.UUID, entity_key: int, now: dt.datetime
) -> bool:
    """Make the memory ready now (a person's "Finish now", or a saved draft whose quiet days have
    passed): ``stage`` ``ready`` and ``ready_at`` set once. ``False`` when it already was (the stored
    ``ready_at`` is kept). The primary key of ``memory_details``."""
    result = await session.execute(
        text(
            "UPDATE memory_details SET stage = 'ready', ready_at = :now WHERE project_id = :project "
            'AND entity_key = :key AND ready_at IS NULL'
        ),
        {'now': now, 'project': project, 'key': entity_key},
    )
    return bool(getattr(result, 'rowcount', 0))


async def edge_photos(session: AsyncSession, entity_key: int) -> list[tuple[int, int]]:
    """``(photo_key, analyser_id)`` of the machine edges of a memory (the primary key of
    ``entity_edges`` leads with ``entity_key``)."""
    rows = await session.execute(
        text(
            'SELECT subject_key, analyser_id FROM entity_edges '
            "WHERE entity_key = :entity AND subject_kind = 'photo'"
        ),
        {'entity': entity_key},
    )
    return [(int(r.subject_key), int(r.analyser_id)) for r in rows]


async def delete_edges_except(
    session: AsyncSession, entity_key: int, analyser_id: int, keep: Sequence[int] | set[int]
) -> int:
    """Delete every edge of the memory but those of ``analyser_id`` to a photo in ``keep``: edges of an
    older generator version go with it, so a new version never strands the old photos."""
    result = await session.execute(
        text(
            "DELETE FROM entity_edges WHERE entity_key = :entity AND subject_kind = 'photo' "
            'AND NOT (analyser_id = :analyser AND subject_key = ANY(CAST(:keep AS bigint[])))'
        ),
        {'entity': entity_key, 'analyser': analyser_id, 'keep': sorted(keep)},
    )
    return int(getattr(result, 'rowcount', 0) or 0)


async def write_details(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Upsert ``memory_details`` rows (the generator's columns; ``seen_at`` is never written here); the
    rows changed."""
    return await upsert_distinct(
        session, MemoryDetail, [{'project_id': project, **r} for r in rows], key=('entity_key',)
    )


async def replace_chapters(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Make the chapters of the memories exactly ``rows`` (``entity_key``, ``idx``, ``title``,
    ``caption``)."""
    await session.execute(
        delete(MemoryChapter).where(any_of(MemoryChapter.entity_key, entity_keys))
    )
    if rows:
        await session.execute(insert(MemoryChapter), [{'project_id': project, **r} for r in rows])


async def replace_members(
    session: AsyncSession,
    project: uuid.UUID,
    entity_keys: Sequence[int],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Make the member details of the memories exactly ``rows`` (``entity_key``, ``photo_key``,
    ``chapter_idx``, ``position``, ``role``, ``caption``, ``reasons``)."""
    await session.execute(delete(MemberDetail).where(any_of(MemberDetail.entity_key, entity_keys)))
    if rows:
        await session.execute(insert(MemberDetail), [{'project_id': project, **r} for r in rows])
