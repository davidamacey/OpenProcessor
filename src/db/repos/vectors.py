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
from src.db.repos.embedding_spaces import SpaceRow, get_space
from src.db.repos.upserts import upsert_distinct
from src.db.vector_ddl import SpaceName, qualified_of
from src.db.vector_names import checked_table
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class VectorSpaceError(ValueError):
    """A write named a space the project does not have."""


class VectorShapeError(ValueError):
    """A vector that cannot be stored: empty, or a value that is not a finite number."""


@dataclass(frozen=True)
class VectorRow:
    subject_key: int
    embedding: Sequence[float]
    input_rev: int = 0
    """What the vector was computed from (15a section 6.1): ``crop_revision`` of the item's box for an
    item, the item's region revision for a box, 0 for a frame."""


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


# PostgreSQL refuses COPY FROM into a table with row-level security ("COPY FROM not supported with
# row-level security", https://www.postgresql.org/docs/18/sql-copy.html), so a replacement is copied
# into a transaction-local temporary table (no policy) and moved with one INSERT ... SELECT that the
# policy checks like any insert (the pattern of ``src/services/clustering/partitions.py``).
CREATE_STAGING = (
    'CREATE TEMPORARY TABLE IF NOT EXISTS vector_staging '
    '(subject_key bigint, input_rev integer, embedding text) ON COMMIT DROP'
)
COPY_STAGING = 'COPY vector_staging (subject_key, input_rev, embedding) FROM STDIN'
CLEAR_STAGING = 'TRUNCATE vector_staging'


def delete_by_keys_sql(table: str) -> str:
    """Delete the vectors of the keys in ``:keys``: the table's primary key, one probe per key."""
    return (
        f'DELETE FROM {table} '  # nosec B608  the name comes from qualified_of()/checked_table()
        'WHERE subject_key = ANY(CAST(:keys AS bigint[]))'
    )


def delete_box_vectors_of_items_sql(table: str) -> str:
    """Delete the box vectors of the boxes of the items in ``:items``: the boxes by ``uq_region_boxes_item_box``
    (``item_key`` leads it), the vectors by the table's primary key."""
    return (
        f'DELETE FROM {table} AS v '  # nosec B608  the name comes from qualified_of()/checked_table()
        'USING region_boxes AS b WHERE v.subject_key = b.box_key '
        'AND b.item_key = ANY(CAST(:items AS bigint[]))'
    )


def move_staging_sql(table: str) -> str:
    """Insert the staged rows (the row-security policy checks ``project_id``)."""
    return (
        f'INSERT INTO {table} '  # nosec B608  the name comes from qualified_of()/checked_table()
        '(subject_key, project_id, input_rev, embedding) '
        'SELECT subject_key, CAST(:project AS uuid), input_rev, CAST(embedding AS halfvec) '
        'FROM vector_staging'
    )


async def _copy_staged(session: AsyncSession, rows: Iterable[tuple[int, int, str]]) -> None:
    await session.execute(text(CREATE_STAGING))
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    async with raw.driver_connection.cursor() as cursor, cursor.copy(COPY_STAGING) as copy:  # type: ignore[union-attr]
        for row in rows:
            await copy.write_row(row)


def delete_gaps_sql() -> str:
    """Forget why subjects had no vector once they have one: the primary key ``(space_id, subject_key)``."""
    return (
        'DELETE FROM vector_gaps WHERE space_id = :space '
        'AND subject_key = ANY(CAST(:keys AS bigint[]))'
    )


async def _replace_in(
    session: AsyncSession,
    project_id: uuid.UUID,
    space_id: uuid.UUID,
    table: str,
    rows: Sequence[tuple[int, int, Sequence[float]]],
) -> int:
    """Stage ``(subject_key, input_rev, embedding)`` rows, delete the old vectors of their subjects
    and insert the new ones, in the caller's transaction; the rows written. A key given twice keeps
    its last vector. The gaps that said why the subjects had no vector go with it."""
    latest = {key: (key, rev, vector_literal(vector)) for key, rev, vector in rows}
    await _copy_staged(session, latest.values())
    await session.execute(text(delete_by_keys_sql(table)), {'keys': sorted(latest)})
    result = await session.execute(
        text(move_staging_sql(table)).execution_options(preserve_rowcount=True),
        {'project': project_id},
    )
    await session.execute(text(delete_gaps_sql()), {'space': space_id, 'keys': sorted(latest)})
    await session.execute(text(CLEAR_STAGING))
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result


async def replace_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    lock_key: int,
    space: SpaceRow,
    rows: Sequence[VectorRow],
) -> int:
    """Store the vectors of ``rows`` in the space's table, each replacing the one the subject had
    (a subject without one just gets it); the rows written.

    The rows are copied to a staging table, the subjects' old vectors are deleted by primary key and
    the new ones inserted from the staging table, all in the caller's transaction (15a section 1)."""
    if not rows:
        return 0
    return await _replace_in(
        session,
        project_id,
        space.id,
        qualified_of(lock_key, space),
        [(r.subject_key, r.input_rev, r.embedding) for r in rows],
    )


def box_revisions_sql() -> str:
    """The region revision each live box's item stands at: the ``input_rev`` of a box vector. A key with
    no ``box_state`` row (a box deleted or moved since) is not returned. ``box_state`` is probed by the
    partial ``box_key`` index, ``item_state`` by its primary key."""
    return (
        'SELECT bs.box_key AS box_key, s.region_revision AS input_rev '
        'FROM unnest(CAST(:keys AS bigint[])) AS t(k) '
        'JOIN box_state bs ON bs.box_key = t.k AND bs.project_id = :project '
        'JOIN item_state s ON s.item_key = bs.item_key'
    )


async def replace_box_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    space_key: str,
    rows: Sequence[tuple[int, Sequence[float]]],
) -> int:
    """Store the vector of each ``box_key`` in the box space ``space_key``'s table, replacing the one the
    box had; the rows written. A key with no ``box_state`` row is skipped: the box was deleted or moved
    since it was embedded. Each vector is stored against its item's current region revision.

    Raises :class:`VectorSpaceError` when the project has no such box space."""
    if not rows:
        return 0
    space = await get_space(session, project_id, Target.BOX, space_key)
    if space is None:
        raise VectorSpaceError(f'the project has no box space {space_key!r}')
    table = checked_table(space.vector_table)
    by_key = dict(rows)
    revisions = await session.execute(
        text(box_revisions_sql()), {'keys': sorted(by_key), 'project': project_id}
    )
    live = [(r.box_key, r.input_rev, by_key[r.box_key]) for r in revisions]
    if not live:
        return 0
    return await _replace_in(session, project_id, space.id, table, live)


async def has_current_vector(
    session: AsyncSession, lock_key: int, space: SpaceName, subject_key: int, input_rev: int
) -> bool:
    """Whether the subject has a vector computed from ``input_rev`` already (a retried draw skips
    the engine call): one probe of the table's primary key."""
    found = await session.execute(
        text(
            'SELECT EXISTS (SELECT 1 FROM '  # nosec B608  validated name
            f'{qualified_of(lock_key, space)} WHERE subject_key = :key AND input_rev = :rev)'
        ),
        {'key': subject_key, 'rev': input_rev},
    )
    return bool(found.scalar_one())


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
            text(delete_box_vectors_of_items_sql(table)), {'items': items}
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
