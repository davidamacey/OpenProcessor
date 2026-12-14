"""Plans of the statement a repository function or a query builder really sends (never a copy of its text).

``record`` runs one function of ``src/db/repos`` against a session that keeps what it is asked to run and
answers nothing; ``plan_of`` compiles each kept statement the way the driver sends it (SQLAlchemy's psycopg
dialect, https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#module-sqlalchemy.dialects.postgresql.psycopg)
and explains it as the application role through ``_app_plan.app_explain``, under row-level security. A changed
statement is therefore the one planned. ``assert_plan`` then names the index a plan must use and the large
tables it must not read in full.

``captured`` and ``captured_sync`` are the other way in: they run the function in a rolled-back transaction against
the seeded library (``LIBRARY_SEED``) and keep every statement it really sent, so the plan is of the statement
with the values the function bound.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import types
import uuid
from typing import Any, NamedTuple

import pytest
from _app_plan import app_explain, app_plan_with_bodies, binds_settings
from _library9_frame import LIBRARY_TABLES, library_frame, seed_library
from _library_extras_seed import seed_extras
from fixtures.seed_cache import Seed
from psycopg.types.json import Jsonb
from sqlalchemy import event
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from src.db.queries.library_filter import LibraryScope
from src.db.session import (
    async_session_factory,
    deployment_tx,
    project_tx,
    sync_deployment_tx,
    sync_project_tx,
)
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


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


# --- the statements a function really sends, run against the seeded library (``captured``) ---


_CONTROL = ('SAVEPOINT', 'RELEASE', 'ROLLBACK', 'SET LOCAL')
"""Statements a transaction sends about itself (a savepoint, a statement timeout): nothing to plan."""


def seed_world(conn: Any) -> dict[str, str]:
    """The library of ``_library9_frame.seed_library`` and the tables it leaves empty (``_library_extras_seed``),
    for the project under test and for the neighbour the library holds beside it."""
    handle = seed_library(conn)
    project = uuid.UUID(handle['project'])
    other = conn.execute(
        'SELECT project_id FROM photos WHERE project_id <> %s LIMIT 1', (project,)
    ).fetchone()
    assert other is not None
    seed_extras(conn, project, other[0])
    return handle


LIBRARY_SEED = Seed(seed_world, defer_foreign_keys=(*LIBRARY_TABLES, 'geo_points'))
"""The library of 100,000 photos beside its neighbour (``_library9_frame.seed_library``): a module that
plans against it declares ``PG_SEED = LIBRARY_SEED`` and takes the ``library`` fixture."""


@pytest.fixture(scope='module')
def library(pg: Any) -> Any:
    """``(super connection, project)`` of the seeded library."""
    yield from library_frame(pg, LIBRARY_SEED)


@pytest.fixture(scope='module')
def app_engine(pg: Any) -> Any:
    """The synchronous engine of the application role on the module's database (the workers' own)."""
    engine = pg.engine('app')
    yield engine
    engine.dispose()


def some(conn: Any, project: uuid.UUID, column: str, table: str, n: int = 5) -> list[Any]:
    """``n`` values of ``column`` of the project's rows in ``table``, in key order."""
    rows = conn.execute(
        f'SELECT {column} FROM {table} WHERE project_id = %s ORDER BY 1 LIMIT %s',  # nosec B608  names of the caller
        (project, n),
    ).fetchall()
    return [r[0] for r in rows]


class Statement(NamedTuple):
    text: str
    params: Any


class _RollbackError(Exception):
    """Ends the transaction of a captured call without committing it."""


async def captured(
    call: Any, project: uuid.UUID | str | None = None, *, reason: str = 'plan test'
) -> list[Statement]:
    """The statements ``await call(session)`` sends in a transaction that is rolled back.

    ``project`` binds that project (``project_tx``); ``None`` is the deployment scope."""
    seen: list[Statement] = []

    def record(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, many: bool
    ) -> None:
        if binds_settings(statement) or statement.lstrip().upper().startswith(_CONTROL):
            return
        seen.append(
            Statement(
                statement,
                parameters[0]
                if many and isinstance(parameters, list | tuple) and parameters
                else parameters,
            )
        )

    event.listen(Engine, 'before_cursor_execute', record)
    try:
        async with async_session_factory()() as session:
            scope = project_tx(session, project) if project else deployment_tx(session, reason)
            try:
                async with scope:
                    await call(session)
                    raise _RollbackError
            except _RollbackError:
                pass
    finally:
        event.remove(Engine, 'before_cursor_execute', record)
    return seen


def captured_sync(
    engine: Engine,
    call: Any,
    project: uuid.UUID | str | None = None,
    *,
    reason: str = 'plan test',
) -> list[Statement]:
    """:func:`captured` for a function that takes a synchronous session (the workers' own), run on ``engine``
    (``pg.engine('app')``)."""
    seen: list[Statement] = []

    def record(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, many: bool
    ) -> None:
        if binds_settings(statement) or statement.lstrip().upper().startswith(_CONTROL):
            return
        seen.append(
            Statement(
                statement,
                parameters[0]
                if many and isinstance(parameters, list | tuple) and parameters
                else parameters,
            )
        )

    event.listen(engine, 'before_cursor_execute', record)
    try:
        with Session(engine) as session:
            scope = (
                sync_project_tx(session, project)
                if project
                else sync_deployment_tx(session, reason)
            )
            try:
                with scope:
                    call(session)
                    raise _RollbackError
            except _RollbackError:
                pass
    finally:
        event.remove(engine, 'before_cursor_execute', record)
    return seen


def nodes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    found = [plan]
    for child in plan.get('Plans', []):
        found.extend(nodes(child))
    return found


def _rows_read(node: dict[str, Any]) -> int:
    return (int(node.get('Actual Rows', 0)) + int(node.get('Rows Removed by Filter', 0))) * int(
        node.get('Actual Loops', 1)
    )


def plans(
    conn: Any,
    statements: list[Statement],
    project: uuid.UUID | str | None = None,
    *,
    analyze: bool = False,
    small: bool = False,
) -> list[list[dict[str, Any]]]:
    """Each statement's plan nodes, planned as the application role bound to ``project``.

    ``small``: the table is a handful of rows whatever the install holds, so a planner left to itself reads it
    with a sequential scan; the plan is read with sequential scans off (as ``plan_of(small=True)``)."""
    out = []
    for statement in statements:
        if small:
            conn.execute('SET enable_seqscan = off')
        try:
            row = app_explain(
                conn,
                f'EXPLAIN ({"ANALYZE, " if analyze else ""}FORMAT JSON) ' + statement.text,
                statement.params,
                project=project,
            ).fetchone()
        finally:
            if small:
                conn.execute('RESET enable_seqscan')
        assert row is not None
        plan = row[0] if isinstance(row[0], list) else json.loads(row[0])
        out.append(nodes(plan[0]['Plan']))
    return out


def seq_scans(plan: list[dict[str, Any]]) -> set[str]:
    return {
        n['Relation Name'] for n in plan if n['Node Type'] in ('Seq Scan',) and 'Relation Name' in n
    }


def check(
    conn: Any,
    statements: list[Statement],
    project: uuid.UUID | str | None,
    *,
    never_scanned: tuple[str, ...] = (),
    indexes: tuple[str, ...] = (),
    count: int | None = None,
    bounded: dict[str, int] | None = None,
    small: bool = False,
) -> list[list[dict[str, Any]]]:
    """Plan ``statements`` as the application role and refuse a plan that reads one of ``never_scanned`` in
    full, or an ``indexes`` list (one alternative per ``a|b`` entry) that no statement of the call uses.

    ``count`` is the number of statements the call must send. ``bounded`` runs each statement
    (``EXPLAIN ANALYZE``, rolled back) and refuses one whose scans of a table read more rows than the bound
    (kept and removed by a filter): a probe that may start as a scan but stops at its first match."""
    assert statements, 'the call sent no statement'
    if count is not None:
        assert len(statements) == count, [s.text for s in statements]
    found = plans(conn, statements, project, analyze=bool(bounded), small=small)
    for statement, plan in zip(statements, found, strict=True):
        scanned = seq_scans(plan) & set(never_scanned)
        assert not scanned, f'a sequential scan of {sorted(scanned)}: {statement.text}\n{plan}'
        for table, bound in (bounded or {}).items():
            read = sum(_rows_read(n) for n in plan if n.get('Relation Name') == table)
            assert read <= bound, f'{read} rows of {table} read (bound {bound}): {statement.text}'
    used = {n.get('Index Name') for plan in found for n in plan}
    for index in indexes:
        assert used & set(index.split('|')), (
            f'{index} is not used; plans used {sorted(map(str, used))}'
        )
    return found


def view(project: uuid.UUID, **spec: Any) -> tuple[list[str], dict[str, Any]]:
    """The conjuncts over ``photo_state s`` (and their values) the library's own filter builder makes for
    ``spec``: what the routes hand the repositories as ``where`` and ``params``."""
    built = query.build(
        LibraryScope(project_id=project, location_policy='store'),
        query.ListSpec(LibraryFilterSpec(**spec)),
    )
    return list(built.where), dict(built.params)


def check_bodies(
    conn: Any,
    statements: list[Statement],
    project: uuid.UUID | str,
    *,
    never_scanned: tuple[str, ...] = (),
    contains: tuple[str, ...] = (),
) -> str:
    """:func:`check` for statements that call a ``SECURITY DEFINER`` function: the plan of each body is read
    too (``app_plan_with_bodies``), as text, and must hold every name of ``contains``."""
    assert statements, 'the call sent no statement'
    found = '\n'.join(
        app_plan_with_bodies(conn, s.text, s.params, project=project) for s in statements
    )
    for table in never_scanned:
        assert f'Seq Scan on {table}' not in found, found
        assert f'Parallel Seq Scan on {table}' not in found, found
    for name in contains:
        assert name in found, f'{name} is not in the plan:\n{found}'
    return found
