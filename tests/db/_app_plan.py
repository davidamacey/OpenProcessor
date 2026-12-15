"""Plans read the way the application runs a statement: as the application role, under row-level security.

A plan explained as the superuser or the owner role (both bypass row-level security) carries no policy
quals, so it cannot show what the policies cost: a qual the planner holds to be leaky may not run below
a policy qual nor serve as an index condition, and becomes a filter over a sequential scan instead
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html; ``LEAKPROOF`` in
https://www.postgresql.org/docs/18/sql-createfunction.html).

``as_app`` takes a test's superuser connection into a transaction that becomes the application role
(``SET LOCAL ROLE``: row-level security keys on the current user), takes the settings that role's
login session gets from ``ALTER ROLE ... SET`` (read from ``pg_db_role_setting``: ``SET ROLE`` alone
does not apply them, https://www.postgresql.org/docs/18/sql-alterrole.html), and binds the scope through
the application's own ``op_bind_scope(scope, project, actor kind, user key)`` as
``project_tx`` and ``deployment_tx`` do (``deployment`` when ``project`` is ``None``): with an actor, the
system by default or the person ``actor`` names, so the account tables' policies, which read the actor,
see what the application sees. The binding checks a person is active and a member of the project and raises
its refusal (``not_a_member``, ``user_not_active``) as the application would. The binding runs before the
role changes (the function is ``SECURITY DEFINER``; its four settings last the transaction). The
transaction is always rolled back, so an ``EXPLAIN ANALYZE`` of a write leaves nothing behind and the
connection is the superuser again afterwards.

A statement the application runs inside one of the ``SECURITY DEFINER`` functions of schema ``txt``
runs as that function's owner: ``role=TEXT_OWNER`` takes that role instead, with the application
role's session settings (a definer function changes the current user, not the session's settings).

``app_explain`` runs one statement that way and refuses a plan with a ``JIT`` section: a request-path
statement is short, and the application role runs with ``jit = off``
(https://www.postgresql.org/docs/18/jit-decision.html).

``COVERAGE_SINK`` is a list the audit plugin sets at configure time; ``app_explain`` appends the explained
statement and the running test, so the coverage report names every statement a plan test explained.
``refuses_spill`` refuses a plan that sorted or hashed on disk, and ``buffers_touched`` reads the buffers
a plan hit or read from ``EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)``.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from fixtures.statement_budget import binds_settings
from psycopg import sql

from src.config.database import DatabaseSettings
from src.db.roles import TEXT_OWNER


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    import psycopg

APP_ROLE = DatabaseSettings.from_env().app_user
__all__ = [
    'APP_ROLE',
    'COVERAGE_SINK',
    'TEXT_OWNER',
    'app_explain',
    'app_plan_with_bodies',
    'as_app',
    'binds_settings',
    'buffers_touched',
    'explain_in',
    'refuses_spill',
    'rows_read',
    'scanned',
]
_ROLE_SETTINGS = (
    'SELECT unnest(s.setconfig) FROM pg_db_role_setting s '
    'LEFT JOIN pg_database d ON d.oid = s.setdatabase AND d.datname = current_database() '
    'WHERE s.setrole IN (0, %s::regrole) AND (s.setdatabase = 0 OR d.oid IS NOT NULL) '
    # login order: the role's own settings override the database-wide ones
    'ORDER BY s.setrole = 0 DESC, s.setdatabase = 0 DESC'
)
_BIND = 'SELECT op_bind_scope(%s, %s::uuid, %s, %s::bigint)'


def scanned(node: dict[str, Any]) -> int:
    """The most rows any node of an ``EXPLAIN (ANALYZE, FORMAT JSON)`` plan read or threw away by its filter:
    what a bounded page must stay far under."""
    own = int(node.get('Actual Rows', 0)) + int(node.get('Rows Removed by Filter', 0))
    return max([own, *(scanned(child) for child in node.get('Plans', []))])


def rows_read(node: dict[str, Any], relation: str) -> int:
    """The rows the scans of ``relation`` in an ``EXPLAIN (ANALYZE, FORMAT JSON)`` plan read in all (kept and
    removed by a filter, times the loops of the node): an index scan that filters every row of a table still
    "uses the index" and reads the table."""
    own = 0
    if node.get('Relation Name') == relation:
        own = (int(node.get('Actual Rows', 0)) + int(node.get('Rows Removed by Filter', 0))) * int(
            node.get('Actual Loops', 1)
        )
    return own + sum(rows_read(child, relation) for child in node.get('Plans', []))


def buffers_touched(plan: dict[str, Any]) -> int:
    """The shared buffers a plan hit or read, from the root node of ``EXPLAIN (ANALYZE, BUFFERS, FORMAT
    JSON)`` (a node's counts include its children's): a bound on the work a page may do, independent of
    timing."""
    return int(plan.get('Shared Hit Blocks', 0)) + int(plan.get('Shared Read Blocks', 0))


class SpillInPlanError(AssertionError):
    """The plan sorted or hashed on disk."""


_SPILL = re.compile(r'external merge|Disk:|"Sort Space Type": "Disk"')


def refuses_spill(rows: list[Any], statement: Any = '') -> None:
    """Refuse a plan (the rows of an ``EXPLAIN ANALYZE``, text or JSON) that spilled to disk: an
    ``external merge`` sort, a ``Disk:`` usage or a sort on disk."""
    text = '\n'.join(r[0] if isinstance(r[0], str) else json.dumps(r[0]) for r in rows if r)
    if _SPILL.search(text):
        head = ' '.join(str(statement).split())[:200]
        raise SpillInPlanError(f'the plan spilled to disk: {head}')


# Set by the audit plugin at configure time to a list it writes out at the end of the session: one
# ``{"text": <explained statement>, "node": <pytest node id>}`` per explained statement. A list the plugin
# cannot write fails the session there.
COVERAGE_SINK: list[dict[str, str]] | None = None
_EXPLAIN_PREFIX = re.compile(r'^\s*EXPLAIN\s*(?:\([^)]*\))?\s*', re.IGNORECASE)


def _record_coverage(conn: psycopg.Connection[Any], statement: Any) -> None:
    if COVERAGE_SINK is None:
        return
    text = statement if isinstance(statement, str) else statement.as_string(conn)
    COVERAGE_SINK.append(
        {
            'text': _EXPLAIN_PREFIX.sub('', text),
            'node': os.environ.get('PYTEST_CURRENT_TEST', ''),
        }
    )


class JitInPlanError(AssertionError):
    """The plan carries a ``JIT`` section: the statement was planned with JIT compilation on."""


def _has_jit(rows: list[Any]) -> bool:
    """A text plan's ``JIT:`` line, or the ``JIT`` key of a ``FORMAT JSON`` plan."""
    for row in rows:
        value = row[0] if row else None
        if isinstance(value, str) and value.lstrip().startswith('JIT:'):
            return True
        if isinstance(value, list) and value and isinstance(value[0], dict) and 'JIT' in value[0]:
            return True
    return False


class _Rows:
    """The rows of one finished statement, read like a psycopg cursor."""

    def __init__(self, rows: list[Any]) -> None:
        self._rows = rows

    def fetchone(self) -> Any:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[Any]:
        return list(self._rows)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._rows)


@contextmanager
def as_app(
    conn: psycopg.Connection[Any],
    project: uuid.UUID | str | None = None,
    *,
    role: str = APP_ROLE,
    actor: int | None = None,
    settings: Mapping[str, str] | None = None,
) -> Iterator[psycopg.Connection[Any]]:
    """``conn`` (a superuser) as the application role in a scope-bound, rolled-back transaction.

    ``actor`` is the ``user_key`` of the person the transaction acts for; ``None`` is the system. ``settings``
    are set last, over the role's own (a planner cost constant, to prove a plan holds on a server that is not
    tuned like the product's)."""
    with conn.transaction(force_rollback=True):
        scope = (
            ('deployment', None) if project is None else ('project', str(uuid.UUID(str(project))))
        )
        conn.execute(_BIND, (*scope, 'system' if actor is None else 'user', actor))
        role_settings = [r[0] for r in conn.execute(_ROLE_SETTINGS, (APP_ROLE,)).fetchall()]
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(sql.Identifier(role)))
        for setting in role_settings:
            name, _, value = setting.partition('=')
            conn.execute('SELECT set_config(%s, %s, true)', (name, value))
        for name, value in (settings or {}).items():
            conn.execute('SELECT set_config(%s, %s, true)', (name, value))
        yield conn


def check_no_jit(rows: list[Any], statement: Any) -> None:
    """Refuse a plan (the rows of an ``EXPLAIN``) that has a ``JIT`` section."""
    if _has_jit(rows):
        head = ' '.join(str(statement).split())[:200]
        raise JitInPlanError(f'the plan was JIT-compiled: {head}')


def app_explain(
    conn: psycopg.Connection[Any],
    statement: Any,
    params: Any = None,
    *,
    project: uuid.UUID | str | None = None,
    role: str = APP_ROLE,
    actor: int | None = None,
    settings: Mapping[str, str] | None = None,
) -> _Rows:
    """``conn.execute(statement, params)`` as the application role (see the module docstring); the
    statement is an ``EXPLAIN``, and its plan must have no ``JIT`` section."""
    with as_app(conn, project, role=role, actor=actor, settings=settings) as app:
        return explain_in(app, statement, params)


def explain_in(app: psycopg.Connection[Any], statement: Any, params: Any = None) -> _Rows:
    """``app.execute(statement, params)`` on the connection :func:`as_app` yielded, for a test that sets up
    objects of the transaction (a temporary table) before the plan; same checks as :func:`app_explain`."""
    _record_coverage(app, statement)
    cursor = app.execute(statement, params)
    rows = cursor.fetchall() if cursor.description else []
    check_no_jit(rows, statement)
    return _Rows(rows)


# auto_explain's settings are superuser-only, so they are set before the role changes; NOTICE reaches
# the client (https://www.postgresql.org/docs/18/auto-explain.html).
_NESTED_PLANS = (
    ('auto_explain.log_min_duration', '0'),
    ('auto_explain.log_nested_statements', 'on'),
    ('auto_explain.log_level', 'notice'),
    ('client_min_messages', 'notice'),
)


def app_plan_with_bodies(
    conn: psycopg.Connection[Any],
    statement: str,
    params: Any,
    *,
    project: uuid.UUID | str | None,
    settings: Mapping[str, str] | None = None,
) -> str:
    """The plan of ``statement`` as the application role bound to ``project`` (``None``: the system actor in
    deployment scope), followed by the plan of
    every statement run inside a function it calls.

    ``settings`` are set for the transaction before the role changes (a planner cost constant, to prove a
    plan holds on a server that is not tuned like the product's).

    A ``SECURITY DEFINER`` function's body runs as the function's owner, and its plan is not part of the
    caller's ``EXPLAIN``. ``EXPLAIN ANALYZE`` runs the statement (in the rolled-back transaction of
    :func:`as_app`) and ``auto_explain``, loaded for this session with ``log_nested_statements``, sends the
    plan each body really ran with to the client. Neither plan may carry a ``JIT`` section.
    """
    notices: list[str] = []

    def collect(diagnostic: Any) -> None:
        notices.append(str(diagnostic.message_primary or ''))

    conn.add_notice_handler(collect)
    try:
        with conn.transaction(force_rollback=True):
            conn.execute("LOAD 'auto_explain'")
            for name, value in (*_NESTED_PLANS, *(settings or {}).items()):
                conn.execute('SELECT set_config(%s, %s, true)', (name, value))
            with as_app(conn, project) as app:
                rows = app.execute('EXPLAIN (ANALYZE, TIMING OFF) ' + statement, params).fetchall()
    finally:
        conn.remove_notice_handler(collect)
    check_no_jit(rows, statement)
    bodies = [n for n in notices if 'plan:' in n and 'EXPLAIN (ANALYZE' not in n]
    for body in bodies:
        if '\nJIT:' in body:
            raise JitInPlanError(f'a function body was JIT-compiled: {body[:200]}')
    return '\n'.join([*(r[0] for r in rows), *bodies])
