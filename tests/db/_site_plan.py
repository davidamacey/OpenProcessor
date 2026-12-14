"""Plans of the statement a repository function or a query builder really sends (never a copy of its text).

``record`` runs one function of ``src/db/repos`` against a session that keeps what it is asked to run and
answers nothing; ``plan_of`` compiles each kept statement the way the driver sends it (SQLAlchemy's psycopg
dialect, https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#module-sqlalchemy.dialects.postgresql.psycopg)
and explains it as the application role through ``_app_plan.app_explain``, under row-level security. A changed
statement is therefore the one planned. ``assert_plan`` then names the index a plan must use and the large
tables it must not read in full.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import types
from typing import Any

from _app_plan import app_explain
from psycopg.types.json import Jsonb
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg


class _Rows:
    """The answer of a statement that returned nothing: every way a caller reads a result."""

    def __init__(self, row: Any = None) -> None:
        self._row = row
        self.rowcount = 0

    def all(self) -> list[Any]:
        return []

    def fetchall(self) -> list[Any]:
        return []

    def first(self) -> Any:
        return self._row

    def one(self) -> Any:
        return self._row

    def one_or_none(self) -> Any:
        return self._row

    def fetchone(self) -> Any:
        return self._row

    def scalar(self) -> Any:
        return None if self._row is None else self._row[0]

    def scalar_one(self) -> Any:
        return 0 if self._row is None else self._row[0]

    def scalar_one_or_none(self) -> Any:
        return self.scalar()

    def scalars(self) -> _Rows:
        return self

    def mappings(self) -> _Rows:
        return self

    def __iter__(self) -> Any:
        return iter(())


def _values(params: Any) -> dict[str, Any]:
    """The values of one call; an executemany batch is planned with its first row."""
    if isinstance(params, list | tuple) and params and isinstance(params[0], dict):
        return dict(params[0])
    return dict(params or {})


class SyncRecorder:
    """A blocking session (``sqlalchemy.orm.Session``) that keeps every statement it is asked to run."""

    def __init__(self, row: Any = None) -> None:
        self.seen: list[tuple[Any, dict[str, Any]]] = []
        self._row = row

    def execute(self, statement: Any, params: Any = None, *_a: Any, **_k: Any) -> _Rows:
        self.seen.append((statement, _values(params)))
        return _Rows(self._row)

    def scalar(self, statement: Any, params: Any = None, *_a: Any, **_k: Any) -> Any:
        return self.execute(statement, params).scalar()

    def begin_nested(self) -> Any:
        return contextlib.nullcontext(self)


class Recorder:
    """A session that keeps every statement it is asked to run, with the values it was given."""

    def __init__(self, row: Any = None) -> None:
        self.seen: list[tuple[Any, dict[str, Any]]] = []
        self._row = row
        self._info: dict[str, Any] = {}

    async def execute(self, statement: Any, params: Any = None, *_a: Any, **_k: Any) -> _Rows:
        self.seen.append((statement, _values(params)))
        return _Rows(self._row)

    async def scalar(self, statement: Any, params: Any = None, *_a: Any, **_k: Any) -> Any:
        return (await self.execute(statement, params)).scalar()

    @property
    def sync_session(self) -> Any:
        """The blocking session under it: the repositories keep per-transaction notes in its ``info``."""
        return types.SimpleNamespace(info=self._info)

    async def scalars(self, statement: Any, params: Any = None, *_a: Any, **_k: Any) -> _Rows:
        return await self.execute(statement, params)

    @property
    def statement(self) -> tuple[Any, dict[str, Any]]:
        """The last statement and its values."""
        return self.seen[-1]


def record(call: Any, row: Any = None, *, tolerate: bool = False) -> Recorder:
    """Run ``call(session)`` (a function of one session) and return the session with what it was asked.

    ``tolerate``: the function builds a record from the row its statement returns (an insert with ``RETURNING``),
    which the recording session does not have; what it fails to read after the statement was sent is ignored."""
    recorder = Recorder(row)
    try:
        asyncio.run(call(recorder))
    except (TypeError, AttributeError, KeyError, RuntimeError):
        if not (tolerate and recorder.seen):
            raise
    if not recorder.seen:
        msg = 'the call sent no statement'
        raise AssertionError(msg)
    return recorder


def record_sync(call: Any, row: Any = None, *, tolerate: bool = False) -> SyncRecorder:
    """Run ``call(session)`` (a function of one blocking session) and return the session with what it was asked;
    ``tolerate`` as in :func:`record`."""
    recorder = SyncRecorder(row)
    try:
        call(recorder)
    except (TypeError, AttributeError, KeyError, RuntimeError):
        if not (tolerate and recorder.seen):
            raise
    if not recorder.seen:
        msg = 'the call sent no statement'
        raise AssertionError(msg)
    return recorder


def compiled(statement: Any, params: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """``(sql, values)`` in the driver's own parameter style, the values bound by name."""
    if isinstance(statement, str):
        return re.sub(r'(?<!:):(\w+)', r'%(\1)s', statement), dict(params or {})
    made = statement.compile(
        dialect=pg_psycopg.dialect(),
        compile_kwargs={'render_postcompile': True},
        column_keys=list(params) if params else None,
    )
    values = {**made.params, **(params or {})}
    return str(made), {k: Jsonb(v) if isinstance(v, dict) else v for k, v in values.items()}


def plan_of(
    conn: Any,
    statement: Any,
    params: dict[str, Any] | None = None,
    *,
    project: Any = None,
    actor: int | None = None,
    small: bool = False,
) -> str:
    """The text plan of ``statement`` as the application role (``project`` bound, or the deployment scope).

    ``small``: the table is one page whatever the install holds (a handful of settings, the counters), so a planner
    left to itself reads it with a sequential scan; the plan is read with sequential scans off, which shows the index
    the statement has to use (the pattern of ``test_model_residency_plans``)."""
    sql, values = compiled(statement, params)
    if small:
        conn.execute('SET enable_seqscan = off')
    try:
        rows = app_explain(conn, 'EXPLAIN ' + sql, values or {}, project=project, actor=actor)
    finally:
        if small:
            conn.execute('RESET enable_seqscan')
    return '\n'.join(r[0] for r in rows.fetchall())


def plan_of_call(
    conn: Any,
    call: Any,
    *,
    project: Any = None,
    actor: int | None = None,
    nth: int = 0,
    sync: bool = False,
    row: Any = None,
    small: bool = False,
    find: str | None = None,
    tolerate: bool = False,
) -> str:
    """The plan of the ``nth`` statement ``call(session)`` sends (the first by default); ``sync``: the call
    takes a blocking session; ``find``: the first statement whose text holds it (a call that checks a fence or
    binds a scope before the statement of interest)."""
    seen = (
        record_sync(call, row, tolerate=tolerate) if sync else record(call, row, tolerate=tolerate)
    ).seen
    if find is not None:
        seen = [s for s in seen if find in compiled(*s)[0]]
        assert seen, f'no statement holds {find!r}'
    statement, params = seen[nth]
    return plan_of(conn, statement, params, project=project, actor=actor, small=small)


def assert_plan(
    plan: str, uses: tuple[str, ...] = (), *, never_scanned: tuple[str, ...] = ()
) -> None:
    """Every ``uses`` names an index (``a|b``: either) the plan reads; no table of ``never_scanned`` is
    read by a sequential scan."""
    for index in uses:
        assert re.search(rf'(?:{index})\b', plan), f'{index} is not in the plan:\n{plan}'
    for table in never_scanned:
        assert f'Seq Scan on {table}' not in plan, f'{table} is read in full:\n{plan}'
