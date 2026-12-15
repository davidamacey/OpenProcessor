"""``get_or_create_analyser`` asks the database once per identity, not once per call (offline, no database).

A photo's write resolved eight analysers: 927k ``INSERT ... ON CONFLICT DO NOTHING`` plus 927k ``SELECT``
for 66 rows in 2.3 days, and every conflicting insert burned an identity value (audit 2026-12-05). The
session here is a recorder over a dict standing in for ``analysers``: it keeps every statement, shows a
transaction only its own and committed rows, and loses a rolled-back transaction's rows.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.sql.dml import Insert

from src.db.repos import analysers
from src.db.repos.analysers import get_or_create_analyser
from tests._fake_args import fake_session


PARAMS = {'conf': 0.25}
IDENTITY: dict[str, Any] = {'kind': 'detector', 'name': 'yolo', 'version': '1', 'params': PARAMS}
Type = tuple[str, str, str, str]


class _Scalar:
    def __init__(self, value: int | None) -> None:
        self._value = value

    def scalar_one_or_none(self) -> int | None:
        return self._value

    def scalar_one(self) -> int:
        assert self._value is not None
        return self._value


class FakeDatabase:
    """The ``analysers`` table: committed rows, a sequence that every conflicting insert also advances."""

    def __init__(self, name: str = 'db') -> None:
        self.engine = SimpleNamespace(
            url=SimpleNamespace(render_as_string=lambda hide_password=True: name)
        )
        self.rows: dict[Type, int] = {}
        self.sequence = itertools.count(1)
        self.inserts = 0
        self.selects = 0


class FakeSession:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.sync_session = SimpleNamespace(info={})
        self.pending: dict[Type, int] = {}

    def get_bind(self) -> FakeDatabase:
        return self.database

    def commit(self) -> None:
        self.database.rows.update(self.pending)
        self.pending = {}

    def rollback(self) -> None:
        self.pending = {}

    async def execute(self, statement: Any) -> _Scalar:
        compiled = statement.compile()
        values = {
            k.removesuffix('_1'): v
            for k, v in compiled.params.items()
            if k.startswith(('kind', 'name', 'version', 'config_sha256'))
        }
        identity: Type = (
            values['kind'],
            values['name'],
            values['version'],
            values['config_sha256'],
        )
        visible = {**self.database.rows, **self.pending}
        if isinstance(statement, Insert):
            self.database.inserts += 1
            next(self.database.sequence)
            if identity in visible:
                return _Scalar(None)
            self.pending[identity] = len(visible) + 1
            return _Scalar(self.pending[identity])
        self.database.selects += 1
        return _Scalar(visible.get(identity))


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    analysers._ANALYSER_IDS.clear()


async def _call(session: FakeSession) -> int:
    return await get_or_create_analyser(fake_session(session), **IDENTITY)


@pytest.mark.asyncio
async def test_a_hit_runs_one_select_and_no_insert() -> None:
    database = FakeDatabase()
    first = FakeSession(database)
    created = await _call(first)
    first.commit()
    database.inserts = database.selects = 0
    again = FakeSession(database)
    assert await _call(again) == created
    assert (database.selects, database.inserts) == (1, 0)


@pytest.mark.asyncio
async def test_a_hundred_calls_after_the_first_run_no_statement() -> None:
    database = FakeDatabase()
    seed = FakeSession(database)
    await _call(seed)
    seed.commit()
    await _call(FakeSession(database))
    database.inserts = database.selects = 0
    for _ in range(100):
        await _call(FakeSession(database))
    assert (database.selects, database.inserts) == (0, 0)


@pytest.mark.asyncio
async def test_a_miss_runs_one_select_and_one_insert_and_burns_one_value() -> None:
    database = FakeDatabase()
    session = FakeSession(database)
    await _call(session)
    assert (database.selects, database.inserts) == (1, 1)
    assert next(database.sequence) == 2


@pytest.mark.asyncio
async def test_a_row_created_in_a_rolled_back_transaction_is_never_served_from_the_cache() -> None:
    database = FakeDatabase()
    doomed = FakeSession(database)
    stale = await _call(doomed)
    assert await _call(doomed) == stale
    doomed.rollback()
    fresh = FakeSession(database)
    await _call(fresh)
    assert database.inserts == 2, 'the second transaction had to create the row again'
    fresh.commit()
    assert database.rows


@pytest.mark.asyncio
async def test_two_databases_do_not_share_ids() -> None:
    one, other = FakeDatabase('one'), FakeDatabase('other')
    other.rows[('detector', 'yolo', '1', analysers.config_sha256(PARAMS))] = 99
    seed = FakeSession(one)
    await _call(seed)
    seed.commit()
    await _call(FakeSession(one))
    assert await _call(FakeSession(other)) == 99
