"""``upsert_returning`` sends one cached statement text however many rows (offline, no database).

A recording session stands in for the connection: the test proves that every chunk runs the same
statement object with the single parameter ``rows`` (never one parameter per value), that the
statement is cacheable for SQLAlchemy's compiled cache, and that its text does not depend on the row
count. A multi-row ``VALUES`` statement fails all three: it carries a parameter per value and a text
that grows with the rows.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.models.item_state import BoxStateRow
from src.db.repos import upserts


class _Result:
    def all(self) -> list[Any]:
        return []


class RecordingSession:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any] | None = None) -> _Result:
        self.calls.append((statement, params or {}))
        return _Result()


PROJECT = uuid.uuid4()


def box_rows(count: int) -> list[dict[str, Any]]:
    return [
        {
            'project_id': PROJECT,
            'item_key': n,
            'box_id': f'b{n}',
            'bbox': [0.1, 0.2, 0.3, 0.4],
            'state': 'accepted',
            'ordinal': 0,
        }
        for n in range(count)
    ]


async def send(rows: list[dict[str, Any]]) -> RecordingSession:
    session = RecordingSession()
    await upserts.upsert_returning(
        session,  # type: ignore[arg-type]  # the recorder answers execute only
        BoxStateRow,
        rows,
        key=('item_key', 'box_id'),
        returning={'k': 'new.item_key'},
    )
    return session


def compiled(statement: Any) -> Any:
    return statement.compile(dialect=postgresql.psycopg.dialect())


@pytest.mark.asyncio
async def test_a_chunk_is_one_parameter_however_many_rows() -> None:
    small, large = await send(box_rows(2)), await send(box_rows(900))
    for session in (small, large):
        ((_statement, params),) = session.calls
        assert list(params) == ['rows']
    assert len(json.loads(large.calls[0][1]['rows'])) == 900
    assert list(compiled(large.calls[0][0]).params) == ['rows']


@pytest.mark.asyncio
async def test_the_statement_text_does_not_depend_on_the_row_count() -> None:
    small, large = await send(box_rows(2)), await send(box_rows(900))
    assert str(compiled(small.calls[0][0])) == str(compiled(large.calls[0][0]))


@pytest.mark.asyncio
async def test_the_statement_is_cacheable_and_two_chunks_share_one_cache_key() -> None:
    first, second = await send(box_rows(3)), await send(box_rows(50))
    key_one = first.calls[0][0]._generate_cache_key()
    key_two = second.calls[0][0]._generate_cache_key()
    assert key_one is not None
    assert key_one == key_two


@pytest.mark.asyncio
async def test_rows_over_the_chunk_bound_go_in_several_statements(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upserts, 'RETURNING_CHUNK', 4)
    session = await send(box_rows(10))
    sizes = [len(json.loads(p['rows'])) for _s, p in session.calls]
    assert sizes == [4, 4, 2]
    assert len({id(s) for s, _p in session.calls}) == 1


@pytest.mark.asyncio
async def test_no_rows_sends_nothing() -> None:
    assert (await send([])).calls == []
