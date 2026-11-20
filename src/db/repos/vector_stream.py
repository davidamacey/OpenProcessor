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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg

from src.db.vector_names import checked_table


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Mapping
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

HALFVEC_HEADER_BYTES = 4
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


def item_stream_sql(table: str, *, where: str, limit: bool) -> str:
    """The item stream over ``table``: the vector rows of the project's items that pass ``where``
    (conjuncts over ``item_state s``; empty for the whole project), in key order. ``limit`` adds
    ``LIMIT :stream_limit``. The wire id comes from ``items`` by its primary key."""
    vec = checked_table(table)
    scope = f'AND ({where}) ' if where else ''
    cap = 'LIMIT :stream_limit' if limit else ''
    return (
        'COPY (SELECT v.subject_key, i.crop_id, v.embedding '  # nosec B608  validated name
        f'FROM {vec} v '
        'JOIN item_state s ON s.item_key = v.subject_key '
        'JOIN items i ON i.item_key = s.item_key '
        f'WHERE s.project_id = :stream_project {scope}'
        f'ORDER BY v.subject_key {cap}) '
        'TO STDOUT (FORMAT BINARY)'
    )


def client_side(sql: str, params: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """``sql`` with named ``:binds`` as psycopg's ``%(name)s`` and their values. A ``COPY`` is not
    prepared on the server, so psycopg binds its values on the client; SQLAlchemy's own compiler
    translates the names, so the quoting rules are the ones every other statement has."""
    statement = text(sql).bindparams(*(bindparam(k, v) for k, v in params.items()))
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
    bound: dict[str, Any] = {**(params or {}), 'stream_project': project_id}
    if limit is not None:
        bound['stream_limit'] = limit
    statement, values = client_side(
        item_stream_sql(table, where=where, limit=limit is not None), bound
    )
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    keys: list[int] = []
    ids: list[uuid.UUID] = []
    rows = np.empty((BLOCK_ROWS, dim), dtype=np.float32)
    async with raw.driver_connection.cursor() as cursor, cursor.copy(statement, values) as copy:  # type: ignore[union-attr]
        copy.set_types(['int8', 'uuid', 'bytea'])
        async for key, crop_id, blob in copy.rows():
            rows[len(keys)] = decode_halfvec(blob, dim)
            keys.append(key)
            ids.append(crop_id)
            if len(keys) == BLOCK_ROWS:
                yield VectorBlock(keys, ids, rows.copy())
                keys, ids = [], []
    if keys:
        yield VectorBlock(keys, ids, rows[: len(keys)].copy())
