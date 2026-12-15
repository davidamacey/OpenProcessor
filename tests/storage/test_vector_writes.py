"""The statements and the order of the vector writers (``src/db/repos/vectors.py``), no database.

A fake session records what the writers send: what is staged, what is deleted, what is inserted and
in which order. The plans of the statements are owed to ``tests/db/test_vector_writes.py``.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from src.db import vector_ddl
from src.db.repos import vectors
from src.db.repos.embedding_spaces import SpaceRow
from src.db.repos.vectors import VectorRow
from tests._fake_args import fake_as, fake_session


PROJECT = uuid.uuid4()
SPACE_ID = uuid.uuid4()
SPACE = SimpleNamespace(id=SPACE_ID, target='item', space_key='pe_core_l14_336_v1')
TABLE = vector_ddl.qualified(7, 'item', 'pe_core_l14_336_v1')


class _Copy:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    async def __aenter__(self) -> _Copy:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def write_row(self, row: tuple[Any, ...]) -> None:
        self._log.append(('staged', row))


class _Cursor(_Copy):
    def copy(self, statement: str) -> _Copy:
        self._log.append(('copy', statement))
        return _Copy(self._log)


@dataclass
class _Raw:
    driver_connection: Any


class _Conn:
    def __init__(self, log: list[tuple[str, Any]]) -> None:
        self._log = log

    async def get_raw_connection(self) -> _Raw:
        return _Raw(SimpleNamespace(cursor=lambda: _Cursor(self._log)))


class _Result:
    def __init__(self, rowcount: int, value: Any = None, rows: list[Any] | None = None) -> None:
        self.rowcount = rowcount
        self._value = value
        self._rows = rows or []

    def __iter__(self) -> Any:
        return iter(self._rows)

    def scalar_one(self) -> Any:
        return self._value


class _Session:
    def __init__(
        self, *, has_vector: bool = False, revisions: dict[int, int] | None = None
    ) -> None:
        self.log: list[tuple[str, Any]] = []
        self._has_vector = has_vector
        self._revisions = revisions or {}

    async def connection(self) -> _Conn:
        return _Conn(self.log)

    async def execute(self, statement: Any, params: Any = None) -> _Result:
        sql = str(statement)
        self.log.append(('sql', (sql, params)))
        if 'FROM box_state' in sql or 'JOIN box_state' in sql:
            rows = [
                SimpleNamespace(box_key=k, input_rev=self._revisions[k])
                for k in params['keys']
                if k in self._revisions
            ]
            return _Result(0, rows=rows)
        staged = sum(1 for k, _ in self.log if k == 'staged')
        return _Result(staged if sql.startswith('INSERT') else 0, self._has_vector)

    def sql(self) -> list[str]:
        return [v[0] for k, v in self.log if k == 'sql']


def _replace(rows: list[VectorRow], session: _Session) -> int:
    return asyncio.run(
        vectors.replace_vectors(fake_session(session), PROJECT, 7, fake_as(SpaceRow, SPACE), rows)
    )


def test_replace_stages_then_deletes_the_old_vectors_then_inserts_from_the_staging_table() -> None:
    session = _Session()
    _replace([VectorRow(5, [0.5, 0.25], 3), VectorRow(2, [1.0, 0.0], 4)], session)

    kinds = [k for k, _ in session.log]
    assert kinds == ['sql', 'copy', 'staged', 'staged', 'sql', 'sql', 'sql', 'sql']
    create, delete, insert, gaps, clear = session.sql()
    assert create == vectors.CREATE_STAGING
    assert delete.startswith(f'DELETE FROM {TABLE} WHERE subject_key = ANY(')
    assert insert.startswith(f'INSERT INTO {TABLE} ')
    assert 'FROM vector_staging' in insert
    assert gaps == vectors.delete_gaps_sql()
    assert clear == vectors.CLEAR_STAGING
    staged = [v for k, v in session.log if k == 'staged']
    assert staged == [(5, 3, '[0.5,0.25]'), (2, 4, '[1.0,0.0]')]
    assert session.log[4][1][1] == {'keys': [2, 5]}  # sorted keys: one ordered pass over the pkey
    assert session.log[6][1][1] == {'space': SPACE_ID, 'keys': [2, 5]}


def test_a_key_given_twice_keeps_its_last_vector() -> None:
    session = _Session()
    _replace([VectorRow(1, [0.0, 1.0], 1), VectorRow(1, [1.0, 1.0], 2)], session)

    assert [v for k, v in session.log if k == 'staged'] == [(1, 2, '[1.0,1.0]')]


def test_no_rows_send_nothing() -> None:
    session = _Session()
    assert _replace([], session) == 0
    assert session.log == []


def test_has_current_vector_probes_the_table_by_key_and_revision() -> None:
    session = _Session(has_vector=True)
    found = asyncio.run(vectors.has_current_vector(fake_session(session), 7, SPACE, 11, 3))

    assert found is True
    [(sql, params)] = [v for k, v in session.log if k == 'sql']
    assert f'FROM {TABLE} WHERE subject_key = :key AND input_rev = :rev' in sql
    assert params == {'key': 11, 'rev': 3}


BOX_SPACE = SimpleNamespace(
    id=SPACE_ID,
    vector_table=vector_ddl.qualified(7, 'box', 'pe_core_l14_336_v1'),
    space_key='pe_core_l14_336_v1',
)


def _replace_boxes(
    rows: list[tuple[int, list[float]]], session: _Session, monkeypatch: pytest.MonkeyPatch
) -> int:
    async def get_space(*_args: Any) -> Any:
        return BOX_SPACE

    monkeypatch.setattr(vectors, 'get_space', get_space)
    return asyncio.run(
        vectors.replace_box_vectors(fake_session(session), PROJECT, 'pe_core_l14_336_v1', rows)
    )


def test_a_box_vector_is_stored_against_its_items_region_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _Session(revisions={10: 4, 11: 9})
    written = _replace_boxes([(10, [0.5, 0.5]), (11, [1.0, 0.0])], session, monkeypatch)

    assert written == 2
    assert [v for k, v in session.log if k == 'staged'] == [
        (10, 4, '[0.5,0.5]'),
        (11, 9, '[1.0,0.0]'),
    ]
    delete = next(sql for sql in session.sql() if sql.startswith('DELETE'))
    assert delete.startswith(f'DELETE FROM {BOX_SPACE.vector_table} ')


def test_a_box_with_no_box_state_row_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _Session(revisions={10: 4})
    assert _replace_boxes([(10, [0.5, 0.5]), (99, [1.0, 0.0])], session, monkeypatch) == 1
    assert [v for k, v in session.log if k == 'staged'] == [(10, 4, '[0.5,0.5]')]


def test_when_every_box_is_gone_nothing_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _Session()
    assert _replace_boxes([(99, [1.0, 0.0])], session, monkeypatch) == 0
    assert not [k for k, _ in session.log if k in ('copy', 'staged')]


def test_a_project_without_the_box_space_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    async def none(*_args: Any) -> None:
        return None

    monkeypatch.setattr(vectors, 'get_space', none)
    with pytest.raises(vectors.VectorSpaceError):
        asyncio.run(
            vectors.replace_box_vectors(
                fake_session(_Session()), PROJECT, 'nope_space', [(1, [1.0])]
            )
        )
