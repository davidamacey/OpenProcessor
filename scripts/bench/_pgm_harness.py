"""Shared parts of the Postgres "measure first" bench (``pg_measure_first.py``): the scratch-database
guard, the application-role scope the product's statements run in, timing, plan checks and the report.

Pure helpers (names, statement conversion, summaries, rendering) have offline tests in
``tests/bench/test_pg_measure_first.py``; the connection helpers run only at the bench window.
"""

from __future__ import annotations

import os
import re
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from psycopg import sql

from scripts.bench.library_bench_budgets import percentile


if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    import psycopg

SCRATCH_PREFIX: Final = 'scratch_'
_IDENTIFIER: Final = re.compile(r'[a-z_][a-z0-9_]{0,62}')
_NAMED: Final = re.compile(r'(?<![:\w]):([a-z_][a-z0-9_]*)')
WARM_UP_RUNS: Final = 1
_ROLE_SETTINGS: Final = (
    'SELECT unnest(s.setconfig) FROM pg_db_role_setting s '
    'LEFT JOIN pg_database d ON d.oid = s.setdatabase AND d.datname = current_database() '
    'WHERE s.setrole IN (0, %s::regrole) AND (s.setdatabase = 0 OR d.oid IS NOT NULL) '
    'ORDER BY s.setrole = 0 DESC, s.setdatabase = 0 DESC'
)
_BIND: Final = "SELECT set_config('op.scope', %s, true), set_config('op.project_id', %s, true)"


class MeasureError(RuntimeError):
    """The bench cannot run as asked; the message says what to change."""


def check_scratch_name(database: str, product: str) -> str:
    """``database`` when it is a scratch database name that is not the product's, else refuse."""
    if not _IDENTIFIER.fullmatch(database):
        raise MeasureError(f'{database!r} is not a lower-case database identifier')
    if not database.startswith(SCRATCH_PREFIX):
        raise MeasureError(
            f'the scratch database must start with {SCRATCH_PREFIX!r}, got {database!r}'
        )
    if database == product:
        raise MeasureError(f'{database!r} is the product database; use a scratch copy')
    return database


def to_psycopg(statement: str) -> str:
    """A statement with ``:name`` binds (the product's SQLAlchemy ``text`` style) as ``%(name)s``."""
    return _NAMED.sub(r'%(\1)s', statement.replace('%', '%%'))


def run(
    conn: psycopg.Connection[Any],
    statement: str,
    params: Mapping[str, Any] | Sequence[Any] | None = None,
) -> psycopg.Cursor[Any]:
    """Execute a statement built at run time (bytes: psycopg types a built string as untrusted)."""
    return conn.execute(statement.encode(), params)


@contextmanager
def app_scope(conn: psycopg.Connection[Any], app_role: str, project: uuid.UUID) -> Iterator[None]:
    """The superuser connection as the application role in a project-bound, rolled-back transaction:
    what a request runs as (row-level security keys on the current user and ``op.scope``;
    https://www.postgresql.org/docs/18/ddl-rowsecurity.html). The role's own ``ALTER ROLE ... SET``
    values (``jit = off`` among them) are applied, as a login would
    (https://www.postgresql.org/docs/18/sql-alterrole.html)."""
    with conn.transaction(force_rollback=True):
        settings = [r[0] for r in conn.execute(_ROLE_SETTINGS, (app_role,)).fetchall()]
        conn.execute(sql.SQL('SET LOCAL ROLE {}').format(sql.Identifier(app_role)))
        for setting in settings:
            name, _, value = setting.partition('=')
            conn.execute('SELECT set_config(%s, %s, true)', (name, value))
        conn.execute(_BIND, ('project', str(project)))
        yield


@dataclass(frozen=True)
class Spread:
    """p50, p95 and p99 in milliseconds of one repetition, and the host load when it ended."""

    p50: float
    p95: float
    p99: float
    n: int
    load_1m: float


def summarise(timings_ms: Sequence[float]) -> Spread:
    return Spread(
        percentile(timings_ms, 0.5),
        percentile(timings_ms, 0.95),
        percentile(timings_ms, 0.99),
        len(timings_ms),
        os.getloadavg()[0],
    )


def time_statements(
    conn: psycopg.Connection[Any],
    app_role: str,
    project: uuid.UUID,
    calls: Sequence[tuple[str, Mapping[str, Any]]],
    runs: int,
) -> list[float]:
    """Milliseconds of each of ``runs`` rounds over ``calls`` (statement and binds), in one app-role
    transaction, after one warm-up round that is not kept."""
    import time

    converted = [(to_psycopg(s), p) for s, p in calls]
    out: list[float] = []
    with app_scope(conn, app_role, project):
        for round_no in range(WARM_UP_RUNS + runs):
            for statement, params in converted:
                started = time.perf_counter()
                run(conn, statement, params).fetchall()
                if round_no >= WARM_UP_RUNS:
                    out.append((time.perf_counter() - started) * 1000)
    return out


def explain(
    conn: psycopg.Connection[Any],
    app_role: str,
    project: uuid.UUID,
    statement: str,
    params: Mapping[str, Any],
) -> str:
    """``EXPLAIN (ANALYZE, BUFFERS)`` of the statement as the application role
    (https://www.postgresql.org/docs/18/sql-explain.html)."""
    with app_scope(conn, app_role, project):
        rows = run(conn, 'EXPLAIN (ANALYZE, BUFFERS) ' + to_psycopg(statement), params)
        return '\n'.join(r[0] for r in rows.fetchall())


def plan_has(plan: str, needles: Sequence[str]) -> bool:
    """Whether every expected fragment (an index name, a node type) is in the plan text."""
    return all(n in plan for n in needles)


def over_bar(p95_by_repetition: Sequence[float], bar_ms: float | None) -> str:
    """``measurement`` with no bar, else ``pass`` when every repetition's p95 is within it."""
    if bar_ms is None:
        return 'measurement'
    return 'pass' if max(p95_by_repetition) <= bar_ms else 'over'


def spread_dict(s: Spread) -> dict[str, float | int]:
    return {'p50_ms': s.p50, 'p95_ms': s.p95, 'p99_ms': s.p99, 'n': s.n, 'load_1m': s.load_1m}


def render_markdown(report: Mapping[str, Any]) -> str:
    """The report as a markdown table per row: one line per variant and repetition."""
    lines = [
        '# Postgres measure-first rows (replica)',
        '',
        f'Host: {report["host"]}. Scratch database: `{report["database"]}`. Label: replica.',
        '',
    ]
    for row in report['rows']:
        lines += [f'## {row["name"]}', '', row['measures'], '', f'Bar: {row["bar"]}', '']
        if row.get('skipped'):
            lines += [f'Skipped: {row["skipped"]}', '']
            continue
        keys = row['columns']
        lines += ['| variant | rep | ' + ' | '.join(keys) + ' |', '|---|---|' + '---|' * len(keys)]
        for item in row['results']:
            cells = [str(item.get(k, '')) for k in keys]
            lines.append(f'| {item["variant"]} | {item["rep"]} | ' + ' | '.join(cells) + ' |')
        lines += ['', f'Verdict: {row["verdict"]}', '']
    return '\n'.join(lines)
