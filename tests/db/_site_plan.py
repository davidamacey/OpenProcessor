"""Plans of the statement a repository function or a query builder really sends (never a copy of its text).

``record`` runs one function of ``src/db/repos`` against a session that keeps what it is asked to run and
answers nothing; ``plan_of`` compiles each kept statement the way the driver sends it (SQLAlchemy's psycopg
dialect, https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#module-sqlalchemy.dialects.postgresql.psycopg)
and explains it as the application role through ``_app_plan.app_explain``, under row-level security. A changed
statement is therefore the one planned. ``assert_plan`` then names the index a plan must use and the large
tables it must not read in full.

``capturing`` is the other way to the same plans, for a function that must really run (a lock, a savepoint, a
read of its own writes): ``undone_session`` runs it in a rolled-back project transaction, the ``Capture`` keeps
the statements SQLAlchemy sends under a label, and ``check_captured`` explains each one as the application role
(an ``INSERT`` or ``UPDATE`` is only explained, and rolled back). A step names the index its statements must
read (a tuple: one of them; a list: all of them; ``None``: none is expected, as for an insert of literal rows),
and no statement may scan a table of ``large`` in full. A statement a module holds as a constant, or builds in
a pure function, is added with ``Capture.statement``.

A function whose later statements depend on what the earlier ones answered (a read that picks the rows it then
writes, an ORM flush, a ``COPY`` into a staging table) cannot be recorded: ``run`` and ``run_real`` run it for
real and keep the plan of every statement it sent. ``run`` is a session that explains each statement as the
application role (scope and actor as the caller names them) and then runs it as the superuser in a transaction
that is rolled back; ``run_real`` (``run_real_sync``, ``run_call``) is the application's own session, in
``project_tx``, on the engine ``bound_async_engine`` binds, with the statements it sent explained afterwards.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import re
import types
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies, binds_settings
from _library9_frame import LIBRARY_TABLES, library_frame, seed_library
from _library_extras_seed import seed_extras
from fixtures.seed_cache import Seed
from psycopg.types.json import Jsonb
from sqlalchemy import event
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session as OrmSession

from src.db.engine import current_async_engine, get_sync_engine
from src.db.queries.library_filter import LibraryScope
from src.db.session import (
    async_session_factory,
    deployment_tx,
    project_tx,
    sync_deployment_tx,
    sync_project_tx,
    sync_session_factory,
)
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from sqlalchemy.ext.asyncio import AsyncSession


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


_DEFINER_CALL = re.compile(r'\bop_\w+\(')
_VERBS = ('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH')


class _RollBackError(Exception):
    """Raised at the end of a block to roll its transaction back."""


@dataclass
class Capture:
    """The statements captured per labelled step."""

    steps: dict[str, list[tuple[str, Any]]] = field(default_factory=dict)
    expected: dict[str, str | tuple[str, ...] | list[str] | None] = field(default_factory=dict)
    _label: str | None = None

    def step(self, name: str, index: str | tuple[str, ...] | list[str] | None) -> None:
        """Statements sent from now on belong to ``name``, which must read ``index``."""
        self._label = name
        self.expected[name] = index
        self.steps.setdefault(name, [])

    def statement(
        self, name: str, index: str | tuple[str, ...] | list[str] | None, sql: Any, params: Any
    ) -> None:
        """A statement the module holds as a constant or builds in a pure function (``text(...)`` or its
        string, ``:name`` binds), explained as it is with ``params``."""
        self.step(name, index)
        self.steps[name].append(compiled(str(sql).replace('%', '%%'), params))

    def _capture(
        self, _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if self._label is None or binds_settings(statement):
            return
        if not statement.lstrip().upper().startswith(_VERBS):
            return
        if isinstance(parameters, list | tuple) and parameters and isinstance(parameters[0], dict):
            parameters = parameters[0]
        self.steps[self._label].append((statement, parameters))


@contextmanager
def capturing() -> Iterator[Capture]:
    capture = Capture()
    event.listen(Engine, 'before_cursor_execute', capture._capture)
    try:
        yield capture
    finally:
        event.remove(Engine, 'before_cursor_execute', capture._capture)


@asynccontextmanager
async def undone_session(project: uuid.UUID | None) -> AsyncIterator[AsyncSession]:
    """A session in ``project``'s transaction (the deployment scope for ``None``) that is rolled back at
    the end of the block: a writer runs for its statements and leaves the seeded rows as they were."""
    try:
        async with async_session_factory()() as session:
            scoped = (
                deployment_tx(session, 'plan test')
                if project is None
                else project_tx(session, project)
            )
            async with scoped:
                yield session
                raise _RollBackError
    except _RollBackError:
        return


def _nodes(plan: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def explain_problems(
    conn: psycopg.Connection[Any],
    capture: Capture,
    *,
    project: uuid.UUID | None,
    large: set[str],
) -> list[str]:
    """What is wrong with the plans of the recorded statements, as lines (empty: none)."""
    found: list[str] = []
    for name, index in capture.expected.items():
        statements = capture.steps[name]
        if not statements:
            found.append(f'{name}: no statement was captured')
            continue
        used: set[str] = set()
        for statement, params in statements:
            if _DEFINER_CALL.search(statement):
                plan = app_plan_with_bodies(conn, statement, params, project=project)
                used |= _index_names(plan)
                found += [
                    f'{name}: sequential scan of {t}' for t in large if f'Seq Scan on {t} ' in plan
                ]
                continue
            rows = app_explain(
                conn, 'EXPLAIN (FORMAT JSON) ' + statement, params, project=project
            ).fetchone()[0]
            rows = rows if isinstance(rows, list) else json.loads(rows)
            nodes = list(_nodes(rows[0]['Plan']))
            used |= {n['Index Name'] for n in nodes if n.get('Index Name')}
            for node in nodes:
                used |= set(node.get('Conflict Arbiter Indexes', []))
            found += [
                f'{name}: sequential scan of {n["Relation Name"]}'
                for n in nodes
                if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in large
            ]
        if isinstance(index, list):
            found += [
                f'{name}: no plan uses {i} (used {sorted(used)})' for i in index if i not in used
            ]
        elif index is not None:
            wanted = (index,) if isinstance(index, str) else index
            if not used & set(wanted):
                found.append(f'{name}: no plan uses {" or ".join(wanted)} (used {sorted(used)})')
    return found


def _index_names(plan_text: str) -> set[str]:
    names: set[str] = set()
    for line in plan_text.splitlines():
        for marker in ('Index Scan using ', 'Index Only Scan using ', 'Bitmap Index Scan on '):
            if marker in line:
                names.add(line.split(marker, 1)[1].split()[0])
    return names


def check_captured(
    conn: psycopg.Connection[Any],
    capture: Capture,
    *,
    project: uuid.UUID | None,
    large: set[str],
) -> None:
    """Fail with every problem of :func:`explain_problems`, one per line."""
    found = explain_problems(conn, capture, project=project, large=large)
    assert not found, '\n' + '\n'.join(found)


# --- running a function for real ----------------------------------------


class Rows:
    """The result of one statement, read as a SQLAlchemy ``Result`` is."""

    def __init__(self, cursor: psycopg.Cursor[Any]) -> None:
        names = [c.name for c in cursor.description or []]
        self.tuples = cursor.fetchall() if names else []
        self.rowcount = cursor.rowcount
        self._rows = [
            _Tuple(
                t,
                SimpleNamespace(
                    _mapping=dict(zip(names, t, strict=True)), **dict(zip(names, t, strict=True))
                ),
            )
            for t in self.tuples
        ]

    def __iter__(self) -> Any:
        return iter(self._rows)

    def all(self) -> list[Any]:
        return list(self._rows)

    def fetchall(self) -> list[Any]:
        return self.tuples

    def first(self) -> Any:
        return self._rows[0] if self._rows else None

    def one(self) -> Any:
        assert len(self._rows) == 1, f'one row expected, got {len(self._rows)}'
        return self._rows[0]

    def one_or_none(self) -> Any:
        return self._rows[0] if self._rows else None

    def scalar_one(self) -> Any:
        assert len(self.tuples) == 1, f'one row expected, got {len(self.tuples)}'
        return self.tuples[0][0]

    def scalar_one_or_none(self) -> Any:
        return self.tuples[0][0] if self.tuples else None

    def scalar(self) -> Any:
        return self.scalar_one_or_none()

    def scalars(self) -> _Column:
        return _Column(self)

    def mappings(self) -> Any:
        return _Mappings(self)

    def tuples_(self) -> list[Any]:
        return self.tuples


class _Tuple(tuple):
    """A row that unpacks like a tuple and reads columns by name."""

    _named: Any

    def __new__(cls, values: Any, named: Any) -> _Tuple:
        row = super().__new__(cls, values)
        row._named = named
        return row

    def __getattr__(self, name: str) -> Any:
        return getattr(self._named, name)


class _Column:
    def __init__(self, rows: Rows) -> None:
        self._values = [t[0] for t in rows.tuples]

    def __iter__(self) -> Any:
        return iter(self._values)

    def all(self) -> list[Any]:
        return list(self._values)

    def first(self) -> Any:
        return self._values[0] if self._values else None

    def one_or_none(self) -> Any:
        return self.first()


class _Mappings:
    def __init__(self, rows: Rows) -> None:
        self._maps = [r._mapping for r in rows._rows]

    def __iter__(self) -> Any:
        return iter(self._maps)

    def all(self) -> list[Any]:
        return list(self._maps)

    def first(self) -> Any:
        return self._maps[0] if self._maps else None

    def one(self) -> Any:
        assert len(self._maps) == 1
        return self._maps[0]


class Session:
    """Explains each statement as the application role bound to ``project``, then runs it."""

    def __init__(
        self, conn: psycopg.Connection[Any], project: uuid.UUID | None, actor: int | None
    ) -> None:
        conn.execute('BEGIN')
        self._conn = conn
        self._project = project
        self._actor = actor
        self.plans: list[str] = []
        self.statements: list[str] = []

    def begin_nested(self) -> Any:
        conn = self._conn

        class _Savepoint:
            async def __aenter__(self) -> None:
                conn.execute('SAVEPOINT site_plan')

            async def __aexit__(self, kind: Any, exc: Any, tb: Any) -> bool:
                conn.execute(
                    'RELEASE SAVEPOINT site_plan'
                    if exc is None
                    else 'ROLLBACK TO SAVEPOINT site_plan'
                )
                return False

        return _Savepoint()

    async def flush(self) -> None:
        return None

    def _send(self, statement: Any, params: Any) -> Rows:
        if isinstance(params, list):  # an executemany: the first set is explained, every set is run
            rows = [self._send(statement, one) for one in params]
            return rows[-1]
        sql, values = compiled(statement, params)
        if not sql.startswith(('SET LOCAL', 'EXPLAIN', 'SAVEPOINT', 'RELEASE')):
            self.statements.append(sql)
            self.plans.append(
                '\n'.join(
                    r[0]
                    for r in app_explain(
                        self._conn,
                        'EXPLAIN ' + sql,
                        values,
                        project=self._project,
                        actor=self._actor,
                    )
                )
            )
        return Rows(self._conn.execute(sql, values))

    async def execute(self, statement: Any, params: Any = None) -> Rows:
        return self._send(statement, params)

    async def scalar(self, statement: Any, params: Any = None) -> Any:
        return self._send(statement, params).scalar()

    async def scalars(self, statement: Any, params: Any = None) -> _Column:
        return _Column(self._send(statement, params))


class SyncSession(Session):
    """The synchronous ``Session`` of a worker task."""

    def execute(self, statement: Any, params: Any = None) -> Rows:  # type: ignore[override]
        return self._send(statement, params)

    def scalar(self, statement: Any, params: Any = None) -> Any:
        return self._send(statement, params).scalar()

    def scalars(self, statement: Any, params: Any = None) -> _Column:  # type: ignore[override]
        return _Column(self._send(statement, params))

    def flush(self) -> None:  # type: ignore[override]
        return None


def connect(pg: Any) -> psycopg.Connection[Any]:
    """An autocommit superuser connection that sends values client-side (a plan of ``%(name)s`` text)."""
    return psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    )


def run(
    conn: psycopg.Connection[Any],
    project: uuid.UUID | None,
    read: Any,
    *,
    sync: bool = False,
    actor: int | None = None,
) -> tuple[Any, list[str]]:
    """``read(session)`` (a coroutine function, or a function when ``sync``) and the plans of its statements.

    The rows it wrote are rolled back."""
    session: Session = (SyncSession if sync else Session)(conn, project, actor)
    try:
        found = read(session) if sync else asyncio.run(_await(read, session))
    finally:
        conn.execute('ROLLBACK')
    return found, session.plans


async def _await(read: Any, session: Session) -> Any:
    found = read(session)
    return await found if inspect.isawaitable(found) else found


_INDEX_SCAN = re.compile(r'Index (?:Only )?Scan(?: Backward)? using (\S+) on (\S+)')
_BITMAP = re.compile(r'Bitmap Index Scan on (\S+)')


def index_scans(plan: str, table: str) -> list[str]:
    """The indexes the plan reads ``table`` through (an index scan of it; any bitmap scan is listed by
    ``bitmap_indexes``)."""
    return [m.group(1) for m in _INDEX_SCAN.finditer(plan) if m.group(2) == table]


def bitmap_indexes(plan: str) -> list[str]:
    return _BITMAP.findall(plan)


def reads_by_index(plan: str, table: str) -> list[str]:
    """The indexes ``table`` is read through, by index scan or bitmap scan; none is a failure."""
    found = [*index_scans(plan, table), *bitmap_indexes(plan)]
    assert found, plan
    assert_plan(plan, never_scanned=(table,))
    return found


_SKIPPED = re.compile(
    r'^\s*(SET |SELECT op_bind_scope|SAVEPOINT|RELEASE|ROLLBACK|BEGIN|COMMIT|SELECT set_config|CREATE |COPY |DROP |TRUNCATE )',
    re.I,
)


def run_call(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    call: Any,
    *,
    actor: int | None = None,
) -> tuple[Any, list[str]]:
    """``call()`` (a coroutine function that opens its own real sessions) and the plan, as the application
    role, of each statement the driver got (the statement text and values it was sent). Its rows stay."""
    sent: list[tuple[str, Any]] = []

    async def go() -> Any:
        engine = current_async_engine()

        def capture(_c: Any, _cur: Any, statement: str, parameters: Any, *_a: Any) -> None:
            # a statement over the session's temporary staging table cannot be planned from another connection
            if not _SKIPPED.match(statement) and 'vector_staging' not in statement:
                sent.append((statement, parameters))

        event.listen(engine.sync_engine, 'before_cursor_execute', capture)
        try:
            return await call()
        finally:
            event.remove(engine.sync_engine, 'before_cursor_execute', capture)

    found = asyncio.run(go())
    plans = [
        '\n'.join(
            r[0]
            for r in app_explain(
                conn, 'EXPLAIN ' + statement, parameters, project=project, actor=actor
            )
        )
        for statement, parameters in sent
    ]
    return found, plans


def run_real(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    read: Any,
    *,
    actor: int | None = None,
) -> tuple[Any, list[str]]:
    """``read(session)`` on a real ``AsyncSession`` in ``project_tx`` (as the application role, committed), and
    the plan of each statement it sent (see :func:`run_call`).

    For the repository functions that use the ORM (``session.add``, ``refresh``, entities), which a fake
    session cannot stand in for. The rows it wrote stay: give each test its own keys."""

    async def call() -> Any:
        async with async_session_factory()() as session, project_tx(session, project):
            found = read(session)
            return await found if inspect.isawaitable(found) else found

    return run_call(conn, project, call, actor=actor)


def run_real_sync(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    read: Any,
    *,
    actor: int | None = None,
) -> tuple[Any, list[str]]:
    """``read(session)`` on a real sync ``Session`` in ``sync_project_tx`` (a worker task's session, committed)
    and the plan of each statement it sent, as :func:`run_call` does for an async one."""
    sent: list[tuple[str, Any]] = []
    engine = get_sync_engine()

    def capture(_c: Any, _cur: Any, statement: str, parameters: Any, *_a: Any) -> None:
        if not _SKIPPED.match(statement):
            sent.append((statement, parameters))

    event.listen(engine, 'before_cursor_execute', capture)
    try:
        with sync_session_factory()() as session, sync_project_tx(session, project):
            found = read(session)
    finally:
        event.remove(engine, 'before_cursor_execute', capture)
    plans = [
        '\n'.join(
            r[0]
            for r in app_explain(
                conn, 'EXPLAIN ' + statement, parameters, project=project, actor=actor
            )
        )
        for statement, parameters in sent
    ]
    return found, plans


def bulk_projects(conn: psycopg.Connection[Any], count: int, prefix: str) -> list[uuid.UUID]:
    """``count`` active projects in one statement each (slugs ``<prefix>1`` ... ``<prefix>N``); their ids."""
    conn.execute(
        'INSERT INTO project_slugs (slug) SELECT %s || g FROM generate_series(1, %s) g',
        (prefix, count),
    )
    return [
        r[0]
        for r in conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
            "mlflow_experiment, created_by) SELECT gen_random_uuid(), %s || g, %s || g, 'active', "
            "'projects/' || %s || g, %s || g || '__', %s || g, 'test' FROM generate_series(1, %s) g "
            'RETURNING id',
            (prefix, prefix, prefix, prefix, prefix, count),
        ).fetchall()
    ]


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
        with OrmSession(engine) as session:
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
