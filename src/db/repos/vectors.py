"""Vectors of a project's embedding spaces, one table per space, and why a subject has none (15a section 6).

Every function takes a session already inside ``project_tx`` and never commits. A space's table is
``vec.v<lock_key>_<target code>_<space_key>`` (:func:`src.db.vector_ddl.qualified`, which validates the parts before
a name reaches a statement); the application role may select, insert and delete there, never update,
so a vector is replaced whole. The table has no foreign key to its subject (the template cannot know
which table its key points to): a writer that deletes a subject deletes its vectors in the same
transaction through :func:`delete_vectors`, and the box vectors of a deleted item through
:func:`delete_box_vectors_of_items`.

A vector travels as pgvector's text form (``[x,y,...]``) inside one ``text[]`` parameter and is cast to
``halfvec`` by the server, so a group of any size is one statement with three bound arrays (``unnest``
of several arrays zips them row by row: https://www.postgresql.org/docs/18/functions-array.html).
A cast from a string type to any type is the type's input function
(https://www.postgresql.org/docs/18/sql-createcast.html, "automatic I/O conversion casts"); the
column's ``halfvec(<dim>)`` then checks the dimension (https://github.com/pgvector/pgvector, "Half-Precision
Vectors").
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import text

from src.db.models.items import VectorGap
from src.db.repos.upserts import upsert_distinct
from src.db.vector_ddl import SpaceName, qualified_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class VectorShapeError(ValueError):
    """A vector that cannot be stored: empty, or a value that is not a finite number."""


@dataclass(frozen=True)
class VectorRow:
    subject_key: int
    embedding: Sequence[float]
    input_rev: int = 0
    """The subject's geometry or region revision the vector was computed from (15a section 6.1)."""


def vector_literal(values: Sequence[float]) -> str:
    """pgvector's text form of one vector; refuses what the server would refuse, before it goes out."""
    if not values:
        raise VectorShapeError('an empty vector cannot be stored')
    numbers = [float(v) for v in values]
    if not all(math.isfinite(n) for n in numbers):
        raise VectorShapeError('a vector holds a value that is not a finite number')
    return '[' + ','.join(repr(n) for n in numbers) + ']'


async def missing_vector_tables(
    session: AsyncSession, lock_key: int, spaces: Iterable[SpaceName]
) -> list[str]:
    """The ``space_key`` of each of ``spaces`` whose table does not exist (a project made before the
    record store has none), one ``to_regclass`` statement."""
    named = {qualified_of(lock_key, s): s.space_key for s in spaces}
    if not named:
        return []
    rows = await session.execute(
        text(
            'SELECT t.k FROM unnest(CAST(:keys AS text[]), CAST(:names AS text[])) AS t(k, n) '
            'WHERE to_regclass(t.n) IS NULL ORDER BY t.k, t.n'
        ),
        {'keys': list(named.values()), 'names': list(named)},
    )
    return [r.k for r in rows]


async def insert_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    space: SpaceName,
    rows: Sequence[VectorRow],
) -> int:
    """Insert one vector per new subject into the space's table, one statement; the rows inserted.

    The subjects are new in the caller's transaction (ingest creates them), so a subject that already
    has a vector is a writer's bug and fails the statement on the primary key; a re-computation
    replaces through delete and insert (lane S3's ``replace_vectors``)."""
    if not rows:
        return 0
    result = await session.execute(
        text(
            f'INSERT INTO {qualified_of(lock_key, space)} '  # nosec B608  name validated by qualified_of()
            '(subject_key, project_id, input_rev, embedding) '
            'SELECT t.k, CAST(:project AS uuid), t.r, CAST(t.e AS halfvec) '
            'FROM unnest(CAST(:keys AS bigint[]), CAST(:revs AS integer[]), CAST(:vecs AS text[])) '
            'AS t(k, r, e)'
        ).execution_options(preserve_rowcount=True),
        {
            'project': project_id,
            'keys': [r.subject_key for r in rows],
            'revs': [r.input_rev for r in rows],
            'vecs': [vector_literal(r.embedding) for r in rows],
        },
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


async def delete_vectors(
    session: AsyncSession, lock_key: int, spaces: Iterable[SpaceName], subject_keys: Iterable[int]
) -> int:
    """Delete the vectors of subjects that are gone, one ``DELETE ... = ANY`` per space table (each
    table's primary key); the rows deleted."""
    keys = sorted(set(subject_keys))
    if not keys:
        return 0
    deleted = 0
    for table in sorted({qualified_of(lock_key, s) for s in spaces}):
        result = await session.execute(
            text(
                f'DELETE FROM {table} '  # nosec B608  validated name
                'WHERE subject_key = ANY(CAST(:keys AS bigint[]))'
            ),
            {'keys': keys},
        )
        deleted += int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return deleted


async def delete_box_vectors_of_items(
    session: AsyncSession, lock_key: int, spaces: Iterable[SpaceName], item_keys: Iterable[int]
) -> int:
    """Delete the box-space vectors of the boxes of items that are gone, one statement per box space
    table; the rows deleted.

    A box space's subject is ``region_boxes.box_key``; the boxes go with their item by cascade, so
    the caller runs this before it deletes the items. The boxes are found by item through
    ``uq_region_boxes_item_box`` (``item_key`` leads it), the vectors by the table's primary key."""
    items = sorted(set(item_keys))
    if not items:
        return 0
    deleted = 0
    for table in sorted({qualified_of(lock_key, s) for s in spaces}):
        result = await session.execute(
            text(
                f'DELETE FROM {table} AS v '  # nosec B608  validated name
                'USING region_boxes AS b WHERE v.subject_key = b.box_key '
                'AND b.item_key = ANY(CAST(:items AS bigint[]))'
            ),
            {'items': items},
        )
        deleted += int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
    return deleted


async def box_keys_of_items(
    session: AsyncSession, item_keys: Iterable[int]
) -> dict[tuple[int, str], int]:
    """The ``box_key`` of each box of the items, by (item key, box id): the subjects of the box space.
    One statement; ``uq_region_boxes_item_box`` leads with ``item_key``."""
    items = sorted(set(item_keys))
    if not items:
        return {}
    rows = await session.execute(
        text(
            'SELECT item_key, box_id, box_key FROM region_boxes WHERE item_key = ANY(CAST(:items AS bigint[]))'
        ),
        {'items': items},
    )
    return {(r.item_key, r.box_id): r.box_key for r in rows}


async def record_gaps(
    session: AsyncSession,
    project_id: uuid.UUID,
    space_id: uuid.UUID,
    gaps: Sequence[tuple[int, str]],
) -> int:
    """Say why each subject has no vector in the space (``(subject_key, reason)``, reasons of
    ``GAP_REASONS``); a gap that says what the table says writes nothing."""
    return await upsert_distinct(
        session,
        VectorGap,
        [
            {'space_id': space_id, 'project_id': project_id, 'subject_key': key, 'reason': reason}
            for key, reason in gaps
        ],
        key=('space_id', 'subject_key'),
    )
