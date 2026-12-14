"""Plans of the statements a repository function sends, taken from the function itself.

``captured`` runs the function in a rolled-back project (or deployment) transaction on the application engine
and records every statement it sends (the SQL the product sends, not a copy: a changed query is the one
planned). ``plans`` explains each of them as the application role (``_app_plan.app_explain``) and returns the
``EXPLAIN (FORMAT JSON)`` plan nodes, so a test names the index a statement must use and the large tables it
must not read in full.

The ``captured`` call needs the test to carry ``bound_async_engine`` (the engine a worker binds).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, NamedTuple

import pytest
from _app_plan import app_explain, app_plan_with_bodies, binds_settings
from _library9_frame import LIBRARY_TABLES, library_frame, seed_library
from _site_plans_seed import seed_extras
from fixtures.seed_cache import Seed
from sqlalchemy import event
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


__all__ = [
    'LIBRARY_SEED',
    'Statement',
    'app_engine',
    'captured',
    'captured_sync',
    'check',
    'check_bodies',
    'library',
    'nodes',
    'plans',
    'seq_scans',
    'some',
    'view',
]


def seed_world(conn: Any) -> dict[str, str]:
    """The library of ``_library9_frame.seed_library`` and the tables it leaves empty (``_site_plans_seed``),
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
        if binds_settings(statement):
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
        if binds_settings(statement):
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
) -> list[list[dict[str, Any]]]:
    """Each statement's plan nodes, planned as the application role bound to ``project``."""
    out = []
    for statement in statements:
        row = app_explain(
            conn,
            f'EXPLAIN ({"ANALYZE, " if analyze else ""}FORMAT JSON) ' + statement.text,
            statement.params,
            project=project,
        ).fetchone()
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
) -> list[list[dict[str, Any]]]:
    """Plan ``statements`` as the application role and refuse a plan that reads one of ``never_scanned`` in
    full, or an ``indexes`` list (one alternative per ``a|b`` entry) that no statement of the call uses.

    ``count`` is the number of statements the call must send. ``bounded`` runs each statement
    (``EXPLAIN ANALYZE``, rolled back) and refuses one whose scans of a table read more rows than the bound
    (kept and removed by a filter): a probe that may start as a scan but stops at its first match."""
    assert statements, 'the call sent no statement'
    if count is not None:
        assert len(statements) == count, [s.text for s in statements]
    found = plans(conn, statements, project, analyze=bool(bounded))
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
