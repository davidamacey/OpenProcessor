"""Reading every vector of a scope in one statement (15a section 6.4, 15b section 10, read form P11).

A job that needs one consistent pool (a diverse selection, a clustering, a projection) reads it with
one ``COPY (SELECT ...) TO STDOUT (FORMAT BINARY)``: one statement is one snapshot, so the pool does
not move while writers run, and the binary format skips parsing a thousand numbers per row
(https://www.postgresql.org/docs/18/sql-copy.html). psycopg reads it with ``cursor.copy()``
(https://www.psycopg.org/psycopg3/docs/basic/copy.html). The statement walks the vector table by its
primary key and probes ``item_state`` for each row; it holds no sort (the ``ORDER BY`` is the key
order the walk already has).

A ``halfvec`` arrives as its binary form: two big-endian 16-bit integers (dimension, unused), then
one big-endian IEEE half float per dimension (``halfvec_send`` of pgvector). Each block is returned
as ``float32``.

The session is inside ``project_tx`` (``COPY ... TO`` applies the table's row-security policy); a
table name reaches the statement only through :func:`src.db.vector_names.checked_table`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg

from src.db.repos.embedding_spaces import get_space
from src.db.vector_names import checked_table
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Mapping, Sequence
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

HALFVEC_HEADER_BYTES = 4
_NAMED_BIND = re.compile(r'(?<!:):([A-Za-z_]\w*)')
BLOCK_ROWS = 4096


class VectorStreamError(RuntimeError):
    """A row the stream cannot read: its vector does not have the space's dimension."""


@dataclass(frozen=True)
class VectorBlock:
    """Up to :data:`BLOCK_ROWS` consecutive rows of a stream: the item keys (ascending), the wire ids
    of the items and the vectors, one row each."""

    keys: list[int]
    crop_ids: list[uuid.UUID]
    matrix: np.ndarray


@dataclass(frozen=True)
class FrameBlock:
    """Consecutive frame vectors: the photo keys (ascending), one row of ``matrix`` each."""

    photo_keys: list[int]
    matrix: np.ndarray


def item_stream_sql(table: str, *, where: str, limit: bool) -> str:
    """The item stream over ``table``: the vector rows of the project's items that pass ``where``
    (conjuncts over ``item_state s``; empty for the whole project), in key order. ``limit`` adds
    ``LIMIT :stream_limit``. The wire id comes from ``items`` by its primary key.

    The keys come from ``item_state`` and ``items`` in key order, and each vector is read by its
    primary key (``LIMIT 1``, so the read stays a per-key probe the join cannot reorder). Every table
    names the project. The row policy's ``OR`` over two ``InitPlan`` values gives the planner no
    estimate of its own: a table with no project predicate is taken as read whole, and the join of
    the three sorted the 2 KB vectors instead of walking the keys
    (https://www.postgresql.org/docs/18/ddl-rowsecurity.html,
    https://www.postgresql.org/docs/18/planner-stats.html)."""
    vec = checked_table(table)
    scope = f'AND ({where}) ' if where else ''
    cap = 'LIMIT :stream_limit' if limit else ''
    return (
        'COPY (SELECT s.item_key, i.crop_id, v.embedding '  # nosec B608  validated name
        'FROM item_state s JOIN items i ON i.item_key = s.item_key '
        f'CROSS JOIN LATERAL (SELECT x.embedding FROM {vec} x '
        'WHERE x.subject_key = s.item_key AND x.project_id = :stream_project LIMIT 1) v '
        'WHERE s.project_id = :stream_project AND i.project_id = :stream_project '
        f'{scope}'
        f'ORDER BY s.item_key {cap}) '
        'TO STDOUT (FORMAT BINARY)'
    )


def client_side(sql: str, params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """``sql`` with named ``:binds`` as psycopg's ``%(name)s`` and their values. A ``COPY`` is not
    prepared on the server, so psycopg binds its values on the client; SQLAlchemy's own compiler
    translates the names, so the quoting rules are the ones every other statement has. A value the
    statement does not name is left out: the caller binds ``:flt_project`` for a filter that reads it
    (the serving-partition probe), and a whole-project statement has no such name."""
    named = set(_NAMED_BIND.findall(sql))
    statement = text(sql).bindparams(*(bindparam(k, v) for k, v in params.items() if k in named))
    compiled = statement.compile(dialect=pg_psycopg.dialect())
    return str(compiled), dict(compiled.params)


def decode_halfvec(blob: bytes | memoryview, dim: int) -> np.ndarray:
    """The ``float32`` vector of one binary ``halfvec`` field; refuses a field of another size."""
    if len(blob) != HALFVEC_HEADER_BYTES + 2 * dim:
        msg = (
            f'a vector of {(len(blob) - HALFVEC_HEADER_BYTES) // 2} dimensions in a space of {dim}'
        )
        raise VectorStreamError(msg)
    return np.frombuffer(blob, dtype='>f2', offset=HALFVEC_HEADER_BYTES).astype(np.float32)


async def _copy_rows(
    session: AsyncSession, sql: str, params: Mapping[str, Any], types: list[str]
) -> AsyncIterator[tuple[Any, ...]]:
    """The rows of one ``COPY ... TO STDOUT (FORMAT BINARY)``; the last type is the raw bytes of the
    vector. The session's connection serves nothing else until the iterator ends."""
    statement, values = client_side(sql, params)
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    async with raw.driver_connection.cursor() as cursor, cursor.copy(statement, values) as copy:  # type: ignore[union-attr]
        copy.set_types(types)
        async for row in copy.rows():
            yield row


async def stream_item_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    dim: int,
    where: str = '',
    params: Mapping[str, Any] | None = None,
    limit: int | None = None,
) -> AsyncIterator[VectorBlock]:
    """The vectors of the project's items that pass ``where``, in item-key order, as blocks.
    ``limit`` stops the read after that many rows (a caller that bounds its pool asks for one more
    than its cap to learn that the pool is larger)."""
    bound: dict[str, Any] = {
        **(params or {}),
        'stream_project': project_id,
        'flt_project': project_id,
    }
    if limit is not None:
        bound['stream_limit'] = limit
    keys: list[int] = []
    ids: list[uuid.UUID] = []
    rows = np.empty((BLOCK_ROWS, dim), dtype=np.float32)
    sql = item_stream_sql(table, where=where, limit=limit is not None)
    async for key, crop_id, blob in _copy_rows(session, sql, bound, ['int8', 'uuid', 'bytea']):
        rows[len(keys)] = decode_halfvec(blob, dim)
        keys.append(key)
        ids.append(crop_id)
        if len(keys) == BLOCK_ROWS:
            yield VectorBlock(keys, ids, rows.copy())
            keys, ids = [], []
    if keys:
        yield VectorBlock(keys, ids, rows[: len(keys)].copy())


@dataclass(frozen=True)
class BoxVectorBlock:
    """Up to :data:`BLOCK_ROWS` consecutive box vectors: the box keys (ascending), the wire id of each
    box's item, the box ids and the vectors, one row each."""

    keys: list[int]
    crop_ids: list[uuid.UUID]
    box_ids: list[str]
    matrix: np.ndarray


def box_stream_sql(table: str, *, where: str) -> str:
    """The box stream over ``table``: the vectors of the project's boxes in the states of
    ``:stream_states`` whose vector stands at their item's present region revision (a box that moved
    since it was embedded is not a row), in box-key order. ``where`` is extra conjuncts over
    ``item_state s`` and ``box_state bs`` (empty for none).

    The narrow rows (box key, box id, wire id, region revision; about 30 bytes) are selected and sorted
    in a subquery, and the wide vector rows are then fetched by the table's primary key in that order, so
    the planner never sorts a vector row (a join of the wide rows first is sorted whole under a Gather
    Merge once another project's rows sit beside this one). The planner keeps a subquery that has an
    ``ORDER BY`` apart from the outer join (the plan tests show it)."""
    vec = checked_table(table)
    scope = f'AND ({where}) ' if where else ''
    return (
        'COPY (SELECT n.box_key, n.crop_id, n.box_id, v.embedding '  # nosec B608  validated name
        'FROM (SELECT bs.box_key, bs.box_id, i.crop_id, s.region_revision '
        'FROM box_state bs '
        'JOIN item_state s ON s.item_key = bs.item_key '
        'JOIN items i ON i.item_key = s.item_key '
        'WHERE bs.project_id = :stream_project AND s.project_id = :stream_project '
        f'AND bs.state = ANY(:stream_states) {scope}'
        'ORDER BY bs.box_key) n '
        f'JOIN {vec} v ON v.subject_key = n.box_key AND v.input_rev = n.region_revision '
        'ORDER BY n.box_key) '
        'TO STDOUT (FORMAT BINARY)'
    )


async def stream_box_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    dim: int,
    states: Sequence[str],
    where: str = '',
    params: Mapping[str, Any] | None = None,
) -> AsyncIterator[BoxVectorBlock]:
    """The current vectors of the project's boxes in ``states`` that pass ``where``, in box-key order,
    as blocks (one statement, so one snapshot)."""
    bound: dict[str, Any] = {
        **(params or {}),
        'stream_project': project_id,
        'flt_project': project_id,
        'stream_states': list(states),
    }
    keys: list[int] = []
    ids: list[uuid.UUID] = []
    box_ids: list[str] = []
    rows = np.empty((BLOCK_ROWS, dim), dtype=np.float32)
    sql = box_stream_sql(table, where=where)
    async for key, crop_id, box_id, blob in _copy_rows(
        session, sql, bound, ['int8', 'uuid', 'text', 'bytea']
    ):
        rows[len(keys)] = decode_halfvec(blob, dim)
        keys.append(key)
        ids.append(crop_id)
        box_ids.append(box_id)
        if len(keys) == BLOCK_ROWS:
            yield BoxVectorBlock(keys, ids, box_ids, rows.copy())
            keys, ids, box_ids = [], [], []
    if keys:
        yield BoxVectorBlock(keys, ids, box_ids, rows[: len(keys)].copy())


def frame_stream_sql(table: str, *, stills_only: bool = False) -> str:
    """The frame stream over ``table``: one batch of the project's rows after a photo key, in key
    order. A frame vector belongs to a photo, not to an item, so there is no ``item_state`` join: the
    primary key of the table is the walk and the project is the only filter. ``stills_only`` also
    keeps out the poster vector of a video, with one probe of ``photos`` by its primary key per row
    (the near-duplicate candidates; the meanings' rebuild reads both)."""
    vec = checked_table(table)
    only = (
        " AND EXISTS (SELECT 1 FROM photos ph WHERE ph.photo_key = v.subject_key AND ph.media_kind = 'photo')"
        if stills_only
        else ''
    )
    return (
        'COPY (SELECT v.subject_key, v.embedding '  # nosec B608  validated name
        f'FROM {vec} v WHERE v.project_id = :stream_project AND v.subject_key > :stream_after{only} '
        'ORDER BY v.subject_key LIMIT :stream_limit) TO STDOUT (FORMAT BINARY)'
    )


async def stream_frame_vectors(
    session: AsyncSession,
    project_id: uuid.UUID,
    space_key: str,
    after_photo_key: int,
    limit: int,
    *,
    stills_only: bool = False,
) -> FrameBlock:
    """Up to ``limit`` frame vectors of the project's frame space ``space_key`` whose photo key is
    greater than ``after_photo_key``, in key order (a full rebuild of the meanings walks the space
    batch by batch, passing the last key it was given). An empty block means the walk is done.

    Raises :class:`VectorStreamError` when the project has no such frame space."""
    space = await get_space(session, project_id, Target.FRAME, space_key)
    if space is None:
        msg = f'the project has no frame space {space_key!r}'
        raise VectorStreamError(msg)
    bound = {'stream_project': project_id, 'stream_after': after_photo_key, 'stream_limit': limit}
    rows = [
        (key, decode_halfvec(blob, space.dim))
        async for key, blob in _copy_rows(
            session,
            frame_stream_sql(space.vector_table, stills_only=stills_only),
            bound,
            ['int8', 'bytea'],
        )
    ]
    matrix = np.stack([v for _, v in rows]) if rows else np.zeros((0, space.dim), np.float32)
    return FrameBlock([k for k, _ in rows], matrix)


# Keys per read: one array parameter (``= ANY(:stream_keys)``), so the parameter limit of
# ``src.db.params`` does not apply; the size bounds the rows one statement streams.
KEYS_CHUNK = 5000


@dataclass(frozen=True)
class ItemVector:
    """One item's vector with what the near-duplicate item level needs beside it: the photo it
    stands on and its detector class (``None`` when the detector did not name one)."""

    item_key: int
    photo_key: int
    detector_class: str | None
    vector: np.ndarray


def vectors_by_keys_sql(table: str) -> str:
    """The vectors of given subject keys: one statement, the table's primary key, key order. The
    table carries ``project_id`` (frame, item and box tables alike), so the project predicate is
    written out beside the row security."""
    vec = checked_table(table)
    return (
        'COPY (SELECT v.subject_key, v.embedding '  # nosec B608  validated name
        f'FROM {vec} v WHERE v.project_id = :stream_project AND v.subject_key = ANY(:stream_keys) '
        'ORDER BY v.subject_key) TO STDOUT (FORMAT BINARY)'
    )


def vector_rows_select_sql(table: str) -> str:
    """The vectors of given subject keys with the revision each was computed from: the table's
    primary key, key order (the combine's source read; the plan test explains this statement)."""
    vec = checked_table(table)
    return (
        'SELECT v.subject_key, v.input_rev, v.embedding '  # nosec B608  validated name
        f'FROM {vec} v WHERE v.project_id = :stream_project AND v.subject_key = ANY(:stream_keys) '
        'ORDER BY v.subject_key'
    )


def items_of_photos_sql(table: str) -> str:
    """The items standing on given photos with their vectors: ``item_state`` by
    ``ix_item_state_photo_rank`` (its ``photo_key`` lead), the vector by its primary key."""
    vec = checked_table(table)
    return (
        'COPY (SELECT s.item_key, s.photo_key, s.detector_class_name, v.embedding '  # nosec B608
        f'FROM item_state s JOIN {vec} v ON v.subject_key = s.item_key '
        'WHERE s.project_id = :stream_project AND s.photo_key = ANY(:stream_keys) '
        'ORDER BY s.item_key) TO STDOUT (FORMAT BINARY)'
    )


def items_by_keys_sql(table: str) -> str:
    """Given items with their photo, detector class and vector: ``item_state`` by its primary key,
    the vector by its primary key."""
    vec = checked_table(table)
    return (
        'COPY (SELECT s.item_key, s.photo_key, s.detector_class_name, v.embedding '  # nosec B608
        f'FROM item_state s JOIN {vec} v ON v.subject_key = s.item_key '
        'WHERE s.project_id = :stream_project AND s.item_key = ANY(:stream_keys) '
        'ORDER BY s.item_key) TO STDOUT (FORMAT BINARY)'
    )


async def read_vectors_by_keys(
    session: AsyncSession, project_id: uuid.UUID, *, table: str, dim: int, keys: Sequence[int]
) -> dict[int, np.ndarray]:
    """The stored vectors of ``keys`` (a subject without one is absent from the answer), read in
    chunks of :data:`KEYS_CHUNK` keys."""
    ordered = sorted(set(keys))
    found: dict[int, np.ndarray] = {}
    sql = vectors_by_keys_sql(table)
    for start in range(0, len(ordered), KEYS_CHUNK):
        bound = {'stream_project': project_id, 'stream_keys': ordered[start : start + KEYS_CHUNK]}
        async for key, blob in _copy_rows(session, sql, bound, ['int8', 'bytea']):
            found[key] = decode_halfvec(blob, dim)
    return found


async def read_vector_rows_by_keys(
    session: AsyncSession, project_id: uuid.UUID, *, table: str, dim: int, keys: Sequence[int]
) -> dict[int, tuple[np.ndarray, int]]:
    """The stored vectors of ``keys`` with their ``input_rev`` (a subject without one is absent),
    read in chunks of :data:`KEYS_CHUNK` keys: what a combine copies only while it is current."""
    ordered = sorted(set(keys))
    found: dict[int, tuple[np.ndarray, int]] = {}
    sql = f'COPY ({vector_rows_select_sql(table)}) TO STDOUT (FORMAT BINARY)'
    for start in range(0, len(ordered), KEYS_CHUNK):
        bound = {'stream_project': project_id, 'stream_keys': ordered[start : start + KEYS_CHUNK]}
        async for key, rev, blob in _copy_rows(session, sql, bound, ['int8', 'int4', 'bytea']):
            found[key] = (decode_halfvec(blob, dim), rev)
    return found


async def _read_items(
    session: AsyncSession, project_id: uuid.UUID, sql: str, dim: int, keys: Sequence[int]
) -> list[ItemVector]:
    ordered = sorted(set(keys))
    found: list[ItemVector] = []
    for start in range(0, len(ordered), KEYS_CHUNK):
        bound = {'stream_project': project_id, 'stream_keys': ordered[start : start + KEYS_CHUNK]}
        async for item_key, photo_key, detector_class, blob in _copy_rows(
            session, sql, bound, ['int8', 'int8', 'text', 'bytea']
        ):
            found.append(ItemVector(item_key, photo_key, detector_class, decode_halfvec(blob, dim)))
    return sorted(found, key=lambda v: v.item_key)


async def read_items_of_photos(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    table: str,
    dim: int,
    photo_keys: Sequence[int],
) -> list[ItemVector]:
    """Every item with a vector that stands on one of ``photo_keys``, in item-key order."""
    return await _read_items(session, project_id, items_of_photos_sql(table), dim, photo_keys)


async def read_items_by_keys(
    session: AsyncSession, project_id: uuid.UUID, *, table: str, dim: int, item_keys: Sequence[int]
) -> list[ItemVector]:
    """The items of ``item_keys`` that have a vector, with their photo and class, in key order."""
    return await _read_items(session, project_id, items_by_keys_sql(table), dim, item_keys)
