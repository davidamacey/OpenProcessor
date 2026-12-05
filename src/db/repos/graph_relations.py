"""The one writer of ``entity_relations`` and the set reads of its stored rows (the memories knowledge graph).

Every stage of the graph build writes through :func:`write_diff` and never writes the table another way:
the wanted rows go in as set upserts (``INSERT ... ON CONFLICT DO UPDATE ... WHERE ... IS DISTINCT FROM``, the
shape of :mod:`src.db.repos.upserts`, PostgreSQL 18 INSERT: a row that already holds the same values writes no
tuple), and the stored rows the stage no longer wants go out in set deletes over ``unnest`` arrays. A statement
count never grows with the rows (the upsert is chunked by the parameter budget, the delete by
:data:`DELETE_CHUNK`).

The reads are keyset or set: :func:`stored_chunk` pages the stored rows of one relation by source key (the
primary key and ``ix_entity_relations_src``), :func:`touched_by_events` returns the relations an event set
supported through ``op_relations_touching``, because array overlap is not leakproof under row-level security
and the application role could not use ``ix_entity_relations_support`` through a plain qual. Each takes a
session already inside ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, BigInteger, bindparam, text

from src.db.models.library_graph import EntityRelation
from src.db.repos.upserts import upsert_distinct
from src.domain.graph_model import RELATIONS, SYMMETRIC, StageResult


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.graph_model import Relation

DELETE_CHUNK: Final = 10_000
"""Stored keys per delete statement: bounds the arrays one statement carries."""
MAX_KEYS: Final = 10_000
"""The most keys a page or a key set may hold (a chunk of the build is 2,000 events)."""
_KEY = ('src_key', 'relation', 'dst_key')
_KEYS = ARRAY(BigInteger())

# G2: the stored rows of whole sources, the next ``:n`` source keys after ``:after`` (the keyset), so a source is
# never split between two pages; the page of keys reads ``ix_entity_relations_src`` in order, the join the primary key
STORED_PAGE_SQL = text(
    'WITH page AS (SELECT DISTINCT src_key FROM entity_relations '
    'WHERE project_id = :p AND relation = :r AND src_key > :after ORDER BY src_key LIMIT :n) '
    'SELECT r.src_key, r.dst_key FROM entity_relations r JOIN page ON page.src_key = r.src_key '
    'WHERE r.project_id = :p AND r.relation = :r ORDER BY r.src_key, r.dst_key'
)
# G3, the delete half: by primary key, a set of (source, target) pairs of one relation
DELETE_PAIRS_SQL = text(
    'DELETE FROM entity_relations r '
    'USING unnest(CAST(:src AS bigint[]), CAST(:dst AS bigint[])) AS u(s, d) '
    'WHERE r.project_id = :p AND r.relation = :r AND r.src_key = u.s AND r.dst_key = u.d'
)
# G4: the relations whose ``support`` overlaps a set of events (the GIN index, through the definer function)
TOUCHED_SQL = text(
    'SELECT src_key, dst_key FROM public.op_relations_touching(:relation, :events) '
    'ORDER BY src_key, dst_key'
).bindparams(bindparam('events', type_=_KEYS))


def _known(relation: str) -> None:
    if relation not in RELATIONS:
        msg = f'{relation!r} is not a relation of the graph (known: {", ".join(RELATIONS)})'
        raise ValueError(msg)


def _check_wanted(relation: str, wanted: Sequence[Relation]) -> set[tuple[int, int]]:
    """The wanted pairs; refuses a row of another relation and a symmetric row with no mirror."""
    _known(relation)
    stray = sorted({w.relation for w in wanted if w.relation != relation})
    if stray:
        msg = f'write_diff of {relation}: wanted rows of {", ".join(stray)} are not this relation'
        raise ValueError(msg)
    pairs = {(w.src_key, w.dst_key) for w in wanted}
    if relation in SYMMETRIC:
        lonely = sorted(p for p in pairs if (p[1], p[0]) not in pairs)
        if lonely:
            msg = f'{relation} is stored in both directions: {lonely[0]} has no mirror row'
            raise ValueError(msg)
    return pairs


async def stored_chunk(
    session: AsyncSession, project: uuid.UUID, relation: str, after_src: int, limit: int
) -> list[tuple[int, int]]:
    """The ``(src_key, dst_key)`` of every stored row of ``relation`` whose source is among the next ``limit``
    source keys after ``after_src``, in key order. Continue from the last source of a page; an empty page is
    the end. Whole sources, so the diff of a page never sees half a source."""
    _known(relation)
    if not 1 <= limit <= MAX_KEYS:
        msg = f'limit must be 1 to {MAX_KEYS}, not {limit}'
        raise ValueError(msg)
    rows = await session.execute(
        STORED_PAGE_SQL, {'p': project, 'r': relation, 'after': after_src, 'n': limit}
    )
    return [(int(src), int(dst)) for src, dst in rows]


async def touched_by_events(
    session: AsyncSession, relation: str, event_keys: Sequence[int]
) -> list[tuple[int, int]]:
    """The ``(src_key, dst_key)`` of every stored row of ``relation`` whose supporting events include any of
    ``event_keys``, for the bound project (the function reads the transaction's own binding)."""
    _known(relation)
    if len(event_keys) > MAX_KEYS:
        msg = f'at most {MAX_KEYS} events at a time, not {len(event_keys)}'
        raise ValueError(msg)
    if not event_keys:
        return []
    rows = await session.execute(TOUCHED_SQL, {'relation': relation, 'events': list(event_keys)})
    return [(int(src), int(dst)) for src, dst in rows]


def _row(project: uuid.UUID, analyser_id: int, built_on: dt.date, w: Relation) -> dict[str, object]:
    return {
        'project_id': project,
        'src_key': w.src_key,
        'relation': w.relation,
        'dst_key': w.dst_key,
        'weight': w.weight,
        'basis': w.basis,
        'n_events': w.n_events,
        'n_days': w.n_days,
        'n_photos': w.n_photos,
        'first_at': w.first_at,
        'last_at': w.last_at,
        'support': list(w.support),
        'analyser_id': analyser_id,
        'built_on': built_on,
    }


async def write_diff(
    session: AsyncSession,
    project: uuid.UUID,
    relation: str,
    analyser_id: int,
    built_on: dt.date,
    wanted: Sequence[Relation],
    stored_keys: Sequence[tuple[int, int]],
) -> StageResult:
    """Make the stored rows of ``relation`` among ``stored_keys`` equal ``wanted``.

    A wanted row is inserted, or updated when a value differs from the stored one (``built_on`` is written with
    the row but never decides whether it differs, or every row would be rewritten every day; a new
    ``analyser_id`` does, so a version bump of a stage rewrites its rows). A stored key that is not wanted is
    deleted. ``stored_keys`` is the caller's read of the same range (:func:`stored_chunk` or
    :func:`touched_by_events`); a stored row outside it is never touched. A symmetric relation must come in
    both directions.

    Returns:
        The rows written (new or changed), deleted and left as they were.

    Raises:
        ValueError: an unknown relation, a wanted row of another relation, or a symmetric row with no mirror.
    """
    wanted_pairs = _check_wanted(relation, wanted)
    written = 0
    if wanted:
        rows = [_row(project, analyser_id, built_on, w) for w in wanted]
        written = await upsert_distinct(
            session, EntityRelation, rows, key=_KEY, no_compare=('built_on',)
        )
    stale = sorted(set(stored_keys) - wanted_pairs)
    deleted = 0
    for start in range(0, len(stale), DELETE_CHUNK):
        chunk = stale[start : start + DELETE_CHUNK]
        result = await session.execute(
            DELETE_PAIRS_SQL,
            {
                'p': project,
                'r': relation,
                'src': [s for s, _ in chunk],
                'dst': [d for _, d in chunk],
            },
        )
        deleted += int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return StageResult(written=written, deleted=deleted, unchanged=len(wanted_pairs) - written)
