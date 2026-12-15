"""The statement of the vector stream (read form P11) and the decoding of its binary rows; no database."""

from __future__ import annotations

import struct
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.db.repos.vector_stream import (
    VectorBlock,
    VectorStreamError,
    client_side,
    decode_halfvec,
    item_stream_sql,
)
from src.db.vector_ddl import VectorDdlError
from src.services.curation.selection import pool_fetch
from src.services.curation.selection.pool_fetch import PoolQuery, fetch_pool
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

TABLE = 'vec.v7_i_pe_item_v1'


def _halfvec(values: list[float]) -> bytes:
    """pgvector's ``halfvec_send``: dimension and an unused field, then one half float each."""
    return struct.pack('>hh', len(values), 0) + np.asarray(values, dtype='>f2').tobytes()


def test_the_stream_is_one_binary_copy_of_a_select_in_key_order() -> None:
    sql = item_stream_sql(TABLE, where='NOT s.holdout', limit=False)
    assert sql.startswith('COPY (SELECT s.item_key, i.crop_id, v.embedding FROM item_state s ')
    # the vector is a per-key probe of its own, so the join cannot sort the 2 KB rows
    assert (
        'CROSS JOIN LATERAL (SELECT x.embedding FROM vec.v7_i_pe_item_v1 x '
        'WHERE x.subject_key = s.item_key AND x.project_id = :stream_project LIMIT 1) v'
    ) in sql
    # every table names the project, so the planner estimates each side under the row policy
    assert (
        'WHERE s.project_id = :stream_project AND i.project_id = :stream_project '
        'AND (NOT s.holdout) ORDER BY s.item_key'
    ) in sql
    assert sql.endswith('TO STDOUT (FORMAT BINARY)')
    assert 'LIMIT :stream_limit' not in sql


def test_a_limit_goes_inside_the_select() -> None:
    sql = item_stream_sql(TABLE, where='', limit=True)
    assert 'ORDER BY s.item_key LIMIT :stream_limit) TO STDOUT' in sql
    assert 'AND ()' not in sql


def test_a_table_name_outside_the_vector_schema_is_refused() -> None:
    with pytest.raises(VectorDdlError):
        item_stream_sql('public.items; DROP TABLE items', where='', limit=False)


def test_named_binds_become_psycopg_placeholders_with_their_values() -> None:
    project = uuid.uuid4()
    sql, values = client_side(
        item_stream_sql(TABLE, where='s.class_id = ANY(:flt0)', limit=True),
        {'flt0': [1, 2], 'stream_project': project, 'stream_limit': 5},
    )
    assert '%(flt0)s' in sql
    assert '%(stream_project)s' in sql
    assert ':flt0' not in sql
    assert values == {'flt0': [1, 2], 'stream_project': project, 'stream_limit': 5}


def test_a_value_the_statement_does_not_name_is_left_out() -> None:
    """A stream binds the filter's ``flt_project`` for the filters that read it; a statement without
    it (a whole-project read, or a filter with no serving-partition probe) must not be given it."""
    project = uuid.uuid4()
    bare = client_side(
        item_stream_sql(TABLE, where='', limit=False),
        {'stream_project': project, 'flt_project': project},
    )
    assert bare[1] == {'stream_project': project}
    probe = client_side(
        item_stream_sql(TABLE, where='s.item_key = :flt_project', limit=False),
        {'stream_project': project, 'flt_project': project},
    )
    assert probe[1] == {'stream_project': project, 'flt_project': project}


def test_a_binary_halfvec_decodes_to_float32() -> None:
    vector = decode_halfvec(_halfvec([0.5, -1.0, 0.25, 2.0]), 4)
    assert vector.dtype == np.float32
    assert vector.tolist() == [0.5, -1.0, 0.25, 2.0]


def test_a_vector_of_another_dimension_is_refused() -> None:
    with pytest.raises(VectorStreamError, match='3 dimensions in a space of 4'):
        decode_halfvec(_halfvec([1.0, 2.0, 3.0]), 4)


def _stream_of(rows: int, dim: int = 2) -> Any:
    async def stream(*_a: Any, limit: int | None = None, **_k: Any) -> AsyncIterator[VectorBlock]:
        n = rows if limit is None else min(rows, limit)
        yield VectorBlock(
            list(range(n)), [uuid.UUID(int=i) for i in range(n)], np.ones((n, dim), np.float32)
        )

    return stream


def _query(dim: int = 2) -> PoolQuery:
    space = type('S', (), {'vector_table': TABLE, 'dim': dim})()
    where = type('W', (), {'where': 'NOT s.holdout', 'params': {}})()
    return PoolQuery(space, where)


@pytest.mark.asyncio
async def test_a_pool_within_the_cap_is_returned_with_its_wire_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pool_fetch, 'stream_item_vectors', _stream_of(3))
    pool = await fetch_pool(fake_session(object()), uuid.uuid4(), _query(), cap=5)
    assert pool.truncated is False
    assert pool.ids == [uuid.UUID(int=i).hex for i in range(3)]
    assert pool.matrix.shape == (3, 2)


@pytest.mark.asyncio
async def test_a_pool_past_the_cap_is_truncated_not_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pool_fetch, 'stream_item_vectors', _stream_of(10))
    pool = await fetch_pool(fake_session(object()), uuid.uuid4(), _query(), cap=5)
    assert (pool.truncated, pool.ids, pool.matrix.shape) == (True, [], (0, 0))


@pytest.mark.asyncio
async def test_an_empty_pool_has_the_spaces_width(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pool_fetch, 'stream_item_vectors', _stream_of(0, dim=4))
    pool = await fetch_pool(fake_session(object()), uuid.uuid4(), _query(dim=4), cap=5)
    assert pool.ids == []
    assert pool.matrix.shape == (0, 4)
