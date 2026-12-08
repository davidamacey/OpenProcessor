"""The vector reads of the near-duplicate run (15b rows 35, 59, 61): their statements and their
decoding; no database (the plan tests are ``tests/db/test_near_dup_keys.py``)."""

from __future__ import annotations

import struct
import uuid
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from src.db.repos import vector_search, vector_stream
from src.db.vector_ddl import VectorDdlError
from src.domain.embedding_spaces import Target


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

TABLE = 'vec.v7_f_pe_frame_v1'
PROJECT = uuid.uuid4()
_ANY: Any = object()


def _halfvec(values: list[float]) -> bytes:
    return struct.pack('>hh', len(values), 0) + np.asarray(values, dtype='>f2').tobytes()


def test_vectors_by_keys_read_the_primary_key_in_key_order() -> None:
    sql = vector_stream.vectors_by_keys_sql(TABLE)
    assert 'WHERE v.project_id = :stream_project AND v.subject_key = ANY(:stream_keys)' in sql
    assert 'ORDER BY v.subject_key' in sql
    assert sql.endswith('TO STDOUT (FORMAT BINARY)')


def test_items_of_photos_lead_with_the_photo_key_and_carry_the_class() -> None:
    sql = vector_stream.items_of_photos_sql('vec.v7_i_pe_item_v1')
    assert 's.detector_class_name' in sql
    assert 's.project_id = :stream_project AND s.photo_key = ANY(:stream_keys)' in sql
    assert 'JOIN vec.v7_i_pe_item_v1 v ON v.subject_key = s.item_key' in sql


@pytest.mark.parametrize(
    'build',
    [
        vector_stream.vectors_by_keys_sql,
        vector_stream.items_of_photos_sql,
        vector_search.knn_frame_sql,
        lambda t: vector_search.knn_item_sql(t, same_class=False),
    ],
)
def test_a_table_outside_the_vector_schema_is_refused(build: Any) -> None:
    with pytest.raises(VectorDdlError):
        build('public.items; DROP TABLE items')


def test_the_frame_knn_orders_by_distance_inside_a_lateral_and_drops_the_query_row() -> None:
    sql = vector_search.knn_frame_sql(TABLE)
    assert 'CROSS JOIN LATERAL' in sql
    assert 'ORDER BY v.embedding <=> q.embedding LIMIT :knn_k' in sql
    assert 'v.subject_key <> q.subject_key' in sql
    assert 'OFFSET' not in sql


def test_the_item_knn_stays_in_the_partition_off_the_query_photo() -> None:
    sql = vector_search.knn_item_sql('vec.v7_i_pe_item_v1', same_class=True)
    assert 'ns.photo_key = ANY(:knn_scope)' in sql
    assert 'ns.photo_key <> qs.photo_key' in sql
    assert 'ns.detector_class_name IS NOT DISTINCT FROM qs.detector_class_name' in sql
    loose = vector_search.knn_item_sql('vec.v7_i_pe_item_v1', same_class=False)
    assert 'detector_class_name' not in loose


@pytest.mark.asyncio
async def test_vectors_by_keys_decode_and_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[int]] = []

    async def copy_rows(
        _s: Any, _sql: str, params: Mapping[str, Any], _t: list[str]
    ) -> AsyncIterator[tuple[Any, ...]]:
        seen.append(list(params['stream_keys']))
        for key in params['stream_keys']:
            yield key, _halfvec([float(key), 1.0])

    monkeypatch.setattr(vector_stream, '_copy_rows', copy_rows)
    monkeypatch.setattr(vector_stream, 'KEYS_CHUNK', 2)
    found = await vector_stream.read_vectors_by_keys(
        _ANY,
        PROJECT,
        table=TABLE,
        dim=2,
        keys=[5, 3, 3, 9],
    )
    assert seen == [[3, 5], [9]]
    assert sorted(found) == [3, 5, 9]
    assert found[5].tolist() == [5.0, 1.0]


@pytest.mark.asyncio
async def test_items_of_photos_come_back_in_item_key_order(monkeypatch: pytest.MonkeyPatch) -> None:
    async def copy_rows(*_a: Any) -> AsyncIterator[tuple[Any, ...]]:
        yield 9, 2, None, _halfvec([1.0, 0.0])
        yield 4, 1, 'car', _halfvec([0.0, 1.0])

    monkeypatch.setattr(vector_stream, '_copy_rows', copy_rows)
    items = await vector_stream.read_items_of_photos(
        _ANY,
        PROJECT,
        table=TABLE,
        dim=2,
        photo_keys=[1, 2],
    )
    assert [(i.item_key, i.photo_key, i.detector_class) for i in items] == [
        (4, 1, 'car'),
        (9, 2, None),
    ]


def cast_session(value: object) -> Any:
    return value


class _Session:
    def __init__(self) -> None:
        self.params: list[Mapping[str, Any]] = []

    async def execute(self, _stmt: Any, params: Mapping[str, Any]) -> list[Any]:
        self.params.append(params)
        row = type('R', (), {'key': params['knn_keys'][0], 'other_key': 99, 'd': 0.25})()
        return [row]


@pytest.mark.asyncio
async def test_knn_by_keys_runs_one_statement_per_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vector_search, 'KNN_KEY_CHUNK', 2)
    session: Any = _Session()
    found = await vector_search.knn_by_keys(
        session,
        PROJECT,
        table=TABLE,
        keys=[1, 2, 3],
        k=4,
        target=Target.FRAME,
    )
    assert [p['knn_keys'] for p in session.params] == [[1, 2], [3]]
    assert {p['knn_k'] for p in session.params} == {4}
    assert [(n.key, n.other_key, n.distance) for n in found] == [(1, 99, 0.25), (3, 99, 0.25)]


@pytest.mark.asyncio
async def test_an_item_search_without_its_partition_is_refused() -> None:
    with pytest.raises(ValueError, match='photo keys of its partition'):
        await vector_search.knn_by_keys(
            cast_session(_Session()),
            PROJECT,
            table=TABLE,
            keys=[1],
            k=3,
            target=Target.ITEM,
        )


@pytest.mark.asyncio
async def test_a_box_space_is_refused() -> None:
    with pytest.raises(ValueError, match='frame or an item space'):
        await vector_search.knn_by_keys(
            cast_session(_Session()),
            PROJECT,
            table=TABLE,
            keys=[1],
            k=3,
            target=Target.BOX,
        )
