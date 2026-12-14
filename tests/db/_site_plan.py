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
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import types
import uuid
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from _app_plan import app_explain, app_plan_with_bodies, binds_settings
from psycopg.types.json import Jsonb
from sqlalchemy import event
from sqlalchemy.dialects.postgresql import psycopg as pg_psycopg
from sqlalchemy.engine import Engine

from src.db.session import async_session_factory, deployment_tx, project_tx


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    import psycopg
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
