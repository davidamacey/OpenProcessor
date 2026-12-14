"""Run a repository function (or a statement constant) and keep the plan of every statement it sends.

A plan test of a SQL site (``scripts/codegen/check_plan_coverage.py``) proves the statement as the application
runs it: the application role, scope bound to the project, row-level security forced. ``run`` calls the repository
function with a session that explains each statement it receives with ``app_explain`` (``_app_plan``) and then
runs it for real inside a transaction that is rolled back; ``explain`` explains one statement constant.

The session is the part of ``AsyncSession``/``Session`` the repositories use (``execute``, ``scalar``,
``scalars``, ``flush``, ``add``-free reads and the DML result's ``rowcount``).
"""

from __future__ import annotations

import asyncio
import inspect
import re
import uuid
from types import SimpleNamespace
from typing import Any

import psycopg
from _app_plan import app_explain
from psycopg.types.json import Jsonb
from sqlalchemy.dialects import postgresql


_NODE = re.compile(r'^\s*(?:->\s*)?(Seq Scan|Parallel Seq Scan) on (\S+)', re.MULTILINE)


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
        if isinstance(statement, str):
            sql, values = statement, params or {}
        else:
            compiled = statement.compile(
                dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
            )
            sql, values = str(compiled), {**compiled.params, **(params or {})}
            values = {k: Jsonb(v) if isinstance(v, dict) else v for k, v in values.items()}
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


def explain(
    conn: psycopg.Connection[Any],
    statement: Any,
    params: dict[str, Any] | None = None,
    *,
    project: uuid.UUID | None,
    actor: int | None = None,
) -> str:
    """The plan of one statement (a ``text()`` constant, a SQLAlchemy statement or a string of ``%(name)s``)."""
    _, plans = run(conn, project, lambda s: s.execute(statement, params), actor=actor)
    [plan] = plans
    return plan


def seq_scans(plan: str) -> list[str]:
    """The tables a plan reads in full."""
    return [m.group(2) for m in _NODE.finditer(plan)]


def no_seq_scan(plan: str, *tables: str) -> None:
    scanned = seq_scans(plan)
    assert not [t for t in scanned if t in tables], plan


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
    no_seq_scan(plan, table)
    return found


def index_used(plan: str, name: str) -> None:
    assert name in plan, plan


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
    from sqlalchemy import event

    from src.db.engine import current_async_engine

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
    from src.db.session import async_session_factory, project_tx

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
    from sqlalchemy import event

    from src.db.engine import get_sync_engine
    from src.db.session import sync_project_tx, sync_session_factory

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
