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

from src.db import vector_ddl
from src.db.repos import vectors
from src.db.repos.vectors import VectorRow


PROJECT = uuid.uuid4()
SPACE = SimpleNamespace(target='item', space_key='pe_core_l14_336_v1')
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
    def __init__(self, rowcount: int, value: Any = None) -> None:
        self.rowcount = rowcount
        self._value = value

    def scalar_one(self) -> Any:
        return self._value


class _Session:
    def __init__(self, *, has_vector: bool = False) -> None:
        self.log: list[tuple[str, Any]] = []
        self._has_vector = has_vector

    async def connection(self) -> _Conn:
        return _Conn(self.log)

    async def execute(self, statement: Any, params: Any = None) -> _Result:
        sql = str(statement)
        self.log.append(('sql', (sql, params)))
        return _Result(len((params or {}).get('keys', [])), self._has_vector)

    def sql(self) -> list[str]:
        return [v[0] for k, v in self.log if k == 'sql']


def _replace(rows: list[VectorRow], session: _Session) -> int:
    return asyncio.run(vectors.replace_vectors(session, PROJECT, 7, SPACE, rows))  # type: ignore[arg-type]


def test_replace_stages_then_deletes_the_old_vectors_then_inserts_from_the_staging_table() -> None:
    session = _Session()
    _replace([VectorRow(5, [0.5, 0.25], 3), VectorRow(2, [1.0, 0.0], 4)], session)

    kinds = [k for k, _ in session.log]
    assert kinds == ['sql', 'copy', 'staged', 'staged', 'sql', 'sql', 'sql']
    create, delete, insert, clear = session.sql()
    assert create == vectors.CREATE_STAGING
    assert delete.startswith(f'DELETE FROM {TABLE} WHERE subject_key = ANY(')
    assert insert.startswith(f'INSERT INTO {TABLE} ')
    assert 'FROM vector_staging' in insert
    assert clear == vectors.CLEAR_STAGING
    staged = [v for k, v in session.log if k == 'staged']
    assert staged == [(5, 3, '[0.5,0.25]'), (2, 4, '[1.0,0.0]')]
    assert session.log[4][1][1] == {'keys': [2, 5]}  # sorted keys: one ordered pass over the pkey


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
    found = asyncio.run(vectors.has_current_vector(session, 7, SPACE, 11, 3))  # type: ignore[arg-type]

    assert found is True
    [(sql, params)] = [v for k, v in session.log if k == 'sql']
    assert f'FROM {TABLE} WHERE subject_key = :key AND input_rev = :rev' in sql
    assert params == {'key': 11, 'rev': 3}
