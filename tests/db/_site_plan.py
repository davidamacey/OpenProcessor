"""Plans of the statements a repository function or a query builder really sends (never a copy of its text).

One helper, three steps. Every plan is explained as the application role (``_app_plan.app_explain``: under
row-level security, as the product runs a statement), on a connection of the superuser.

1. **Get the statements.** Four ways, by what the function under test needs:

   * ``record`` / ``record_sync`` (a session that keeps what it is asked and answers nothing; nothing runs):
     for a function whose statement does not depend on an answer. ``plan_of`` / ``plan_of_call`` compile a
     kept statement the way the driver sends it (SQLAlchemy's psycopg dialect,
     https://docs.sqlalchemy.org/en/20/dialects/postgresql.html#module-sqlalchemy.dialects.postgresql.psycopg)
     and return its text plan.
   * ``captured`` / ``captured_sync`` (the function really runs, in a transaction that is rolled back; the
     statements SQLAlchemy sent are returned): for a function that must run (a lock, a savepoint, a read of
     its own writes). Several steps in one rolled-back transaction, each naming the index it must read, are
     ``capturing`` + ``undone_session`` / ``undone_sync_session`` + ``Capture.step`` (``captured`` is one step of
     these); a statement a module holds as a constant, or builds in a pure function, is added with
     ``Capture.statement``.
   * ``run`` (a fake session that explains each statement and then runs it as the superuser, rolled back): for
     a function whose later statements depend on what the earlier ones answered and that uses no ORM entity.
   * ``run_real`` / ``run_real_sync`` / ``run_call`` (the application's own session, its rows committed): for the
     ORM (``session.add``, ``refresh``), a ``COPY`` into a staging table, or a call that opens its own sessions.
     Give each test its own keys.

2. **Plan them.** ``check`` plans a list of statements (``captured``'s or a ``Capture`` step's) and refuses a
   sequential scan of a table of ``never_scanned``, an index of ``indexes`` that no statement reads
   (``a|b``: either), a wrong statement count, or more rows read than a ``bounded`` table allows; a statement
   that calls a ``SECURITY DEFINER`` function (``op_...(``) is planned with the plans of its bodies.
   ``check_captured`` is ``check`` for every step of a ``Capture`` (an index is a string or a tuple: one of them;
   a list: all of them; ``None``: none is expected, as for an insert of literal rows).

3. **Assert on a text plan** (``plan_of``'s, ``run``'s, ``run_real``'s): ``assert_plan`` names the indexes a plan
   reads and the tables it never scans in full; ``reads_by_index`` asserts a table is read through an index.

The seeded worlds: ``LIBRARY_SEED`` (the ``library`` fixture, 100,000 photos beside a neighbour, the tables a
library fills; ``some`` and ``view`` read from it) is for a statement of the library; a module whose tables are
not the library's seeds its own rows, and ``bulk_projects`` adds projects by the thousand.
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
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import psycopg
import pytest
from _app_plan import (
    APP_ROLE,
    app_explain,
    app_plan_with_bodies,
    as_app,
    binds_settings,
    explain_in,
    rows_read,
)
from _library9_frame import LIBRARY_TABLES, library_frame, psycopg_style, seed_library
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
    from collections.abc import AsyncIterator, Iterator, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class Statement(NamedTuple):
    """A statement as the driver got it and the values it was sent with."""

    text: str
    params: Any


@contextmanager
def _seqscan_off(conn: Any, small: bool) -> Iterator[None]:
    """``small``: the table is a handful of rows whatever the install holds (settings, counters), so a planner left
    to itself reads it with a sequential scan; read with sequential scans off, the plan shows the index the
    statement has to use (the pattern of ``test_model_residency_plans``)."""
    if small:
        conn.execute('SET enable_seqscan = off')
    try:
        yield
    finally:
        if small:
            conn.execute('RESET enable_seqscan')


def _plan_text(
    conn: Any,
    statement: Statement,
    project: uuid.UUID | str | None,
    actor: int | None = None,
    *,
    small: bool = False,
    analyze: bool = False,
) -> str:
    with _seqscan_off(conn, small):
        rows = app_explain(
            conn,
            ('EXPLAIN (ANALYZE) ' if analyze else 'EXPLAIN ') + statement.text,
            statement.params,
            project=project,
            actor=actor,
        )
        return '\n'.join(r[0] for r in rows.fetchall())


def explain(
    conn: Any,
    statement: str,
    params: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    project: uuid.UUID | str | None = None,
    actor: int | None = None,
    role: str = APP_ROLE,
    analyze: bool = False,
    timing: bool = True,
    settings: Mapping[str, str] | None = None,
    bodies: bool | None = None,
) -> str:
    """The text plan of ``statement`` (the driver's ``%(name)s`` style) as the application role bound to
    ``project`` (``None``: the deployment scope), the one place a plan is explained.

    ``role`` takes another role with the application role's session settings (``TEXT_OWNER`` for a
    ``DO`` block or a definer's own statement); ``analyze`` runs the statement, rolled back
    (https://www.postgresql.org/docs/18/sql-explain.html), ``timing=False`` without the per-node timing (a run
    judged by its planning and execution time); ``settings`` are set for the transaction last (a
    planner cost constant: a plan that holds on a server not tuned like the product's). A statement that calls
    a definer function (``public.op_...``, whose body reads past row security) carries the plans of its bodies
    (``app_plan_with_bodies``: an analysed run, the application role only); ``bodies`` forces or refuses that."""
    with_bodies = 'public.op_' in statement if bodies is None else bodies
    if with_bodies:
        assert role == APP_ROLE, "the plans of function bodies are the application role's"
        assert not analyze, 'the plans of function bodies are already an analyzed run'
        return app_plan_with_bodies(conn, statement, params, project=project, settings=settings)
    assert analyze or timing, 'TIMING OFF is an option of an analyzed run'
    head = (
        ('EXPLAIN (ANALYZE) ' if timing else 'EXPLAIN (ANALYZE, TIMING OFF) ')
        if analyze
        else 'EXPLAIN '
    )
    rows = app_explain(
        conn, head + statement, params, project=project, actor=actor, role=role, settings=settings
    )
    return '\n'.join(r[0] for r in rows.fetchall())


def plan_in(app: Any, statement: str, params: dict[str, Any] | None = None) -> str:
    """The text plan of ``statement`` on the connection of an open ``as_app`` transaction, for a statement
    over what the test made inside it (a temporary table)."""
    return '\n'.join(r[0] for r in explain_in(app, 'EXPLAIN ' + statement, params).fetchall())


def explain_sql(conn: Any, sql: Any, params: dict[str, Any] | None = None, **options: Any) -> str:
    """:func:`explain` of a statement in SQLAlchemy's ``:name`` style (a ``text``, or its string), without the
    plans of function bodies unless ``bodies=True``."""
    options.setdefault('bodies', False)
    return explain(conn, psycopg_style(sql), params, **options)


def plan_trees(
    conn: Any,
    statement: str,
    params: dict[str, Any] | None = None,
    *,
    project: uuid.UUID | str | None = None,
    actor: int | None = None,
    runs: int = 1,
    buffers: bool = False,
    analyze: bool = True,
) -> list[dict[str, Any]]:
    """The root node of ``EXPLAIN (ANALYZE, FORMAT JSON)`` of ``statement`` (the driver's ``%(name)s`` style), once
    for each of ``runs`` runs in one rolled-back transaction as the application role. A second run of an upsert
    sees the rows the first wrote: its ``Rows Removed by Conflict Filter`` counts what was not rewritten
    (:func:`conflict_filtered`). ``buffers`` adds the buffer counts; ``analyze=False`` plans without running."""
    options = ', '.join(
        [*(['ANALYZE'] if analyze else []), *(['BUFFERS'] if buffers else []), 'FORMAT JSON']
    )
    found: list[dict[str, Any]] = []
    with as_app(conn, project, actor=actor) as app:
        for _ in range(runs):
            raw = app.execute(f'EXPLAIN ({options}) ' + statement, params).fetchone()
            assert raw is not None
            plan = raw[0] if isinstance(raw[0], list) else json.loads(raw[0])
            found.append(plan[0]['Plan'])
    return found


def plan_tree(
    conn: Any, statement: str, params: dict[str, Any] | None = None, **options: Any
) -> dict[str, Any]:
    """:func:`plan_trees` of one run."""
    return plan_trees(conn, statement, params, **options)[0]


def conflict_filtered(plan: dict[str, Any]) -> int:
    """The rows an upsert's nodes left unwritten because they held the values already
    (``Rows Removed by Conflict Filter``)."""
    return sum(int(n.get('Rows Removed by Conflict Filter', 0)) for n in nodes(plan))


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
    analyze: bool = False,
) -> str:
    """The text plan of ``statement`` as the application role (``project`` bound, or the deployment scope);
    ``small`` as in :func:`_seqscan_off`; ``analyze`` runs it, rolled back."""
    return _plan_text(
        conn, Statement(*compiled(statement, params)), project, actor, small=small, analyze=analyze
    )


def plan_pg(
    pg: Any,
    statement: Any,
    params: dict[str, Any] | None = None,
    *,
    setup: Sequence[str] = (),
    **options: Any,
) -> str:
    """:func:`plan_of` on a connection of the database's superuser (closed after), for a module whose tests hold the
    database and no connection; ``setup`` statements (an ``ANALYZE``) run first; ``options`` are those of ``plan_of``."""
    with connect(pg) as conn:
        for command in setup:
            conn.execute(command)
        return plan_of(conn, statement, params, **options)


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


def assert_statement_plan(
    conn: Any, params: dict[str, Any], statement: str, table: str, index: str
) -> None:
    """:func:`assert_plan` of ``statement`` explained with ``params`` (``params['p']`` is the project it is bound
    to): ``index`` (``a|b``: either) is read and ``table`` is never scanned."""
    assert_plan(
        explain(conn, statement, params, project=params['p']), (index,), never_scanned=(table,)
    )


# --- the function really runs, in a transaction that is rolled back (captured) ---

_VERBS = ('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'WITH')
"""What is planned: a transaction's own statements (a savepoint, a statement timeout, a rollback) are not."""
_DEFINER_CALL = re.compile(r'\bop_\w+\(')


class _RollBackError(Exception):
    """Raised at the end of a block to roll its transaction back."""


Index = str | tuple[str, ...] | list[str] | None
"""What a step must read: a name or a tuple (one of them), a list (all of them), ``None`` (no index)."""


class Capture:
    """The statements SQLAlchemy sent, per labelled step."""

    def __init__(self, skip: tuple[str, ...] = ()) -> None:
        self.steps: dict[str, list[Statement]] = {}
        self.expected: dict[str, Index] = {}
        self._label: str | None = None
        self.skip = skip

    def step(self, name: str, index: Index) -> None:
        """Statements sent from now on belong to ``name``, which must read ``index``."""
        self._label = name
        self.expected[name] = index
        self.steps.setdefault(name, [])

    async def read(self, name: str, index: Index, call: Any) -> Any:
        """:meth:`step`, then await ``call`` (a coroutine built but not yet awaited) and answer what it answers;
        statements sent after it (the reads that set up the next step) belong to no step."""
        self.step(name, index)
        try:
            return await call
        finally:
            self._label = None

    def statement(self, name: str, index: Index, sql: Any, params: Any) -> None:
        """A statement the module holds as a constant or builds in a pure function (``text(...)`` or its
        string, ``:name`` binds), explained as it is with ``params``."""
        self.step(name, index)
        self.steps[name].append(Statement(*compiled(str(sql).replace('%', '%%'), params)))

    @property
    def statements(self) -> list[Statement]:
        """Every statement of every step, in the order they were sent."""
        return [s for found in self.steps.values() for s in found]

    def _capture(
        self, _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, many: bool
    ) -> None:
        if self._label is None or binds_settings(statement):
            return
        if not statement.lstrip().upper().startswith(_VERBS):
            return
        if any(s in statement for s in self.skip):
            return
        if many and isinstance(parameters, list | tuple) and parameters:
            parameters = parameters[0]
        self.steps[self._label].append(Statement(statement, parameters))


@contextmanager
def capturing(engine: Engine | None = None, *, skip: tuple[str, ...] = ()) -> Iterator[Capture]:
    """Keep the statements ``engine`` (every engine by default) sends, per :meth:`Capture.step`; a statement
    that holds a text of ``skip`` is left out (one over a temporary table cannot be planned from another
    connection)."""
    capture = Capture(skip)
    target = engine or Engine
    event.listen(target, 'before_cursor_execute', capture._capture)
    try:
        yield capture
    finally:
        event.remove(target, 'before_cursor_execute', capture._capture)


@asynccontextmanager
async def undone_session(
    project: uuid.UUID | str | None, *, reason: str = 'plan test'
) -> AsyncIterator[AsyncSession]:
    """A session in ``project``'s transaction (the deployment scope for ``None``) that is rolled back at
    the end of the block: a writer runs for its statements and leaves the seeded rows as they were."""
    try:
        async with async_session_factory()() as session:
            scoped = (
                deployment_tx(session, reason) if project is None else project_tx(session, project)
            )
            async with scoped:
                yield session
                raise _RollBackError
    except _RollBackError:
        return


@contextmanager
def undone_sync_session(
    engine: Engine, project: uuid.UUID | str | None, *, reason: str = 'plan test'
) -> Iterator[OrmSession]:
    """:func:`undone_session` for a function that takes a synchronous session (the workers' own), on ``engine``
    (``pg.engine('app')``)."""
    try:
        with OrmSession(engine) as session:
            scoped = (
                sync_deployment_tx(session, reason)
                if project is None
                else sync_project_tx(session, project)
            )
            with scoped:
                yield session
                raise _RollBackError
    except _RollBackError:
        return


async def captured(
    call: Any, project: uuid.UUID | str | None = None, *, reason: str = 'plan test'
) -> list[Statement]:
    """The statements ``await call(session)`` sends in a transaction that is rolled back.

    ``project`` binds that project (``project_tx``); ``None`` is the deployment scope."""
    with capturing() as capture:
        capture.step('call', None)
        async with undone_session(project, reason=reason) as session:
            await call(session)
    return capture.statements


def captured_sync(
    engine: Engine,
    call: Any,
    project: uuid.UUID | str | None = None,
    *,
    reason: str = 'plan test',
) -> list[Statement]:
    """:func:`captured` for a function that takes a synchronous session, run on ``engine``."""
    with capturing(engine) as capture:
        capture.step('call', None)
        with undone_sync_session(engine, project, reason=reason) as session:
            call(session)
    return capture.statements


# --- a fake session that answers for real (run), and the application's own session (run_real) ---


class Rows:
    """The result of one statement, read as a SQLAlchemy ``Result`` is."""

    def __init__(self, cursor: psycopg.Cursor[Any]) -> None:
        names = [c.name for c in cursor.description or []]
        self.width = len(names)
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


class _PlanningSession:
    """What the async and the blocking session share: each statement is explained as the application role bound to
    ``project``, then run."""

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        project: uuid.UUID | None,
        actor: int | None,
        entities: bool = False,
    ) -> None:
        conn.execute('BEGIN')
        self._conn = conn
        self._project = project
        self._actor = actor
        self._entities = entities
        self.plans: list[str] = []
        self.statements: list[str] = []

    def _send(self, statement: Any, params: Any) -> Rows:
        if isinstance(params, list):  # an executemany: the first set is explained, every set is run
            rows = [self._send(statement, one) for one in params]
            return rows[-1]
        sql, values = compiled(statement, params)
        if not sql.startswith(('SET LOCAL', 'EXPLAIN', 'SAVEPOINT', 'RELEASE')):
            self.statements.append(sql)
            self.plans.append(
                _plan_text(self._conn, Statement(sql, values), self._project, self._actor)
            )
        return Rows(self._conn.execute(sql, values))

    def _entity(self, found: Rows) -> bool:
        """``entities``: a select of a mapped entity (several columns) answers its rows, each read by
        attribute, as the ORM answers the entity; one column answers its value."""
        return self._entities and found.width > 1


class Session(_PlanningSession):
    """The asynchronous session of the application: explains each statement, then runs it."""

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

    async def execute(self, statement: Any, params: Any = None) -> Rows:
        return self._send(statement, params)

    async def scalar(self, statement: Any, params: Any = None) -> Any:
        found = self._send(statement, params)
        return found.first() if self._entity(found) else found.scalar()

    async def scalars(self, statement: Any, params: Any = None) -> Any:
        found = self._send(statement, params)
        return found.all() if self._entity(found) else _Column(found)


class SyncSession(_PlanningSession):
    """The synchronous ``Session`` of a worker task."""

    def execute(self, statement: Any, params: Any = None) -> Rows:
        return self._send(statement, params)

    def scalar(self, statement: Any, params: Any = None) -> Any:
        return self._send(statement, params).scalar()

    def scalars(self, statement: Any, params: Any = None) -> _Column:
        return _Column(self._send(statement, params))

    def flush(self) -> None:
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
    entities: bool = False,
) -> tuple[Any, list[str]]:
    """``read(session)`` (a coroutine function, or a function when ``sync``) and the plans of its statements.

    The rows it wrote are rolled back. ``entities``: ``scalar`` and ``scalars`` of a select of an entity answer
    its rows (see ``Session``), for a repository function that reads an entity of the ORM."""
    session: _PlanningSession = (SyncSession if sync else Session)(conn, project, actor, entities)
    try:
        found = read(session) if sync else asyncio.run(_await(read, session))
    finally:
        conn.execute('ROLLBACK')
    return found, session.plans


def run_pg(
    pg: Any,
    read: Any,
    *,
    project: uuid.UUID | None = None,
    actor: int | None = None,
    entities: bool = True,
) -> tuple[Any, list[str]]:
    """:func:`run` on a connection of the database's superuser (the connection is closed after), for a module
    whose tests hold the database and no connection; ``project`` ``None`` is the deployment scope. Entities
    are read as the ORM does (``entities``), as the repositories of the vector worlds read them."""
    with connect(pg) as conn:
        return run(conn, project, read, actor=actor, entities=entities)


async def _await(read: Any, session: _PlanningSession) -> Any:
    found = read(session)
    return await found if inspect.isawaitable(found) else found


_STAGING = ('vector_staging',)
"""A statement over the session's temporary staging table cannot be planned from another connection."""


def _texts(
    conn: Any, statements: list[Statement], project: uuid.UUID, actor: int | None
) -> list[str]:
    return [_plan_text(conn, s, project, actor) for s in statements]


def run_call(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    call: Any,
    *,
    actor: int | None = None,
) -> tuple[Any, list[str]]:
    """``call()`` (a coroutine function that opens its own real sessions) and the plan, as the application
    role, of each statement the driver got (the statement text and values it was sent). Its rows stay."""

    async def go() -> tuple[Any, list[Statement]]:
        with capturing(current_async_engine().sync_engine, skip=_STAGING) as capture:
            capture.step('call', None)
            return await call(), capture.statements

    found, sent = asyncio.run(go())
    return found, _texts(conn, sent, project, actor)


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
    with capturing(get_sync_engine()) as capture:
        capture.step('call', None)
        with sync_session_factory()() as session, sync_project_tx(session, project):
            found = read(session)
    return found, _texts(conn, capture.statements, project, actor)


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


# --- reading the plans ---


def nodes(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """The node of an ``EXPLAIN (FORMAT JSON)`` plan and every node below it, the root first."""
    found = [plan]
    for child in plan.get('Plans', []):
        found.extend(nodes(child))
    return found


_INDEX_READ = re.compile(
    r'Index (?:Only )?Scan(?: Backward)? using (\S+) on (\S+)|Bitmap Index Scan on (\S+)'
)
_SEQ_SCAN = re.compile(r'Seq Scan on (?:\w+\.)?(\w+)')


def index_names(plan: str, table: str | None = None) -> list[str]:
    """The indexes a text plan reads: by index scan (of ``table`` when given) or by bitmap scan (of any table:
    the plan line of a bitmap scan does not name it)."""
    return [
        scan or bitmap
        for scan, on, bitmap in _INDEX_READ.findall(plan)
        if bitmap or table is None or on == table
    ]


def reads_by_index(plan: str, table: str) -> list[str]:
    """The indexes ``table`` is read through, by index scan or bitmap scan; none is a failure."""
    found = index_names(plan, table)
    assert found, plan
    assert_plan(plan, never_scanned=(table,))
    return found


def _probe(
    conn: Any, statement: Statement, project: uuid.UUID | str | None, *, analyze: bool, small: bool
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """``(indexes read, tables read by a sequential scan, plan nodes)`` of one statement, as the application
    role. A statement that calls a ``SECURITY DEFINER`` function is planned with the plans of its bodies
    (``app_plan_with_bodies``, which has no nodes: the list is empty, and it cannot be ``analyze``d)."""
    if _DEFINER_CALL.search(statement.text):
        assert not analyze, f'a bound cannot be read through a function body: {statement.text}'
        text = app_plan_with_bodies(
            conn,
            statement.text,
            statement.params,
            project=project,
            settings={'enable_seqscan': 'off'} if small else None,
        )
        return set(index_names(text)), set(_SEQ_SCAN.findall(text)), []
    with _seqscan_off(conn, small):
        row = app_explain(
            conn,
            f'EXPLAIN ({"ANALYZE, " if analyze else ""}FORMAT JSON) ' + statement.text,
            statement.params,
            project=project,
        ).fetchone()
    assert row is not None
    plan = row[0] if isinstance(row[0], list) else json.loads(row[0])
    found = nodes(plan[0]['Plan'])
    used = {n['Index Name'] for n in found if n.get('Index Name')}
    for node in found:
        used |= set(node.get('Conflict Arbiter Indexes', []))
    scanned = {
        n['Relation Name'] for n in found if n['Node Type'] == 'Seq Scan' and 'Relation Name' in n
    }
    return used, scanned, found


@contextmanager
def queued_backlog(conn: Any, project: uuid.UUID, queued: int = 100_000) -> Iterator[None]:
    """A busy server's queue inside a transaction that is rolled back: ``queued`` queued jobs of ``project`` and
    the table analysed. A statement over the queued or live jobs plans differently on a seed with a handful of
    them (a bitmap of two small partial indexes) than on a backlog (the ordered ``ix_jobs_queued``, the live
    ``ix_jobs_live``): the plan under test is the backlog's."""
    with conn.transaction(force_rollback=True):
        conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, queued_at) '
            "SELECT %s, 'backlog', 'library', 'queued', interval '1 hour', 'plan test', "
            "now() - g * interval '1 second' FROM generate_series(1, %s) g",
            (project, queued),
        )
        conn.execute('ANALYZE jobs')
        yield


def plan_nodes(
    conn: Any, statement: Statement, project: uuid.UUID | str | None
) -> list[dict[str, Any]]:
    """The nodes of ``statement``'s plan as the application role (the root first), for a check on the shape of a
    plan that :func:`check` does not make (a sort node, the condition an index is read with)."""
    return _probe(conn, statement, project, analyze=False, small=False)[2]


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
) -> None:
    """Plan ``statements`` as the application role and refuse a plan that reads one of ``never_scanned`` in
    full, or an ``indexes`` entry (``a|b``: either index) that no statement of the call uses.

    ``count`` is the number of statements the call must send. ``bounded`` runs each statement
    (``EXPLAIN ANALYZE``, rolled back) and refuses one whose scans of a table read more rows than the bound
    (kept and removed by a filter): a probe that may start as a scan but stops at its first match. ``small``
    as in :func:`_seqscan_off`."""
    assert statements, 'the call sent no statement'
    if count is not None:
        assert len(statements) == count, [s.text for s in statements]
    used: set[str] = set()
    for statement in statements:
        indexes_read, scanned, found = _probe(
            conn, statement, project, analyze=bool(bounded), small=small
        )
        used |= indexes_read
        refused = scanned & set(never_scanned)
        assert not refused, f'a sequential scan of {sorted(refused)}: {statement.text}\n{found}'
        for table, bound in (bounded or {}).items():
            read = rows_read(found[0], table)
            assert read <= bound, f'{read} rows of {table} read (bound {bound}): {statement.text}'
    for index in indexes:
        assert used & set(index.split('|')), f'{index} is not used; plans used {sorted(used)}'


def _wanted(index: Index) -> tuple[str, ...]:
    """The ``indexes`` of :func:`check` for what a step must read."""
    if index is None:
        return ()
    if isinstance(index, str):
        return (index,)
    return tuple(index) if isinstance(index, list) else ('|'.join(index),)


def check_captured(
    conn: psycopg.Connection[Any],
    capture: Capture,
    *,
    project: uuid.UUID | None,
    large: set[str],
    allowed: dict[str, set[str]] | None = None,
) -> None:
    """:func:`check` for every step of ``capture`` against the index it names, no table of ``large`` read in
    full (``allowed``: the tables a named step may read in full, as the one whole-library aggregate does);
    fails with every problem, one per line."""
    found: list[str] = []
    for name, index in capture.expected.items():
        try:
            check(
                conn,
                capture.steps[name],
                project,
                never_scanned=tuple(sorted(large - (allowed or {}).get(name, set()))),
                indexes=_wanted(index),
            )
        except AssertionError as problem:
            found.append(f'{name}: {problem}')
    assert not found, '\n' + '\n'.join(found)


# --- the seeded library ---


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


def view(project: uuid.UUID, **spec: Any) -> tuple[list[str], dict[str, Any]]:
    """The conjuncts over ``photo_state s`` (and their values) the library's own filter builder makes for
    ``spec``: what the routes hand the repositories as ``where`` and ``params``."""
    built = query.build(
        LibraryScope(project_id=project, location_policy='store'),
        query.ListSpec(LibraryFilterSpec(**spec)),
    )
    return list(built.where), dict(built.params)
