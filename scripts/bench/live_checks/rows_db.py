"""Row ``db_top``: the heaviest statements since a reset, and their plans as the application role.

``pg_stat_statements`` (schema ``stats``, https://www.postgresql.org/docs/18/pgstatstatements.html) keeps
normalised statement text (``$1``), calls, mean and total time and rows, with no parameter values. A statement
with a captured parameter set (``--params-file``: ``{"<queryid>": [values...]}``) is run under
``EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)``; one without is planned with ``EXPLAIN (GENERIC_PLAN, FORMAT JSON)``
(https://www.postgresql.org/docs/18/sql-explain.html: the placeholders stay, no ``ANALYZE`` allowed).
Plans run as the application role through ``tests/db/_app_plan.py`` (``as_app``), rolled back.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Final

import psycopg

from scripts.bench.live_checks import verdict as v


if TYPE_CHECKING:
    from scripts.bench.live_checks.ctx import Ctx

TOP_N: Final = 25
_STATS: Final = (
    'SELECT queryid::text, query, calls, total_exec_time, mean_exec_time, rows '
    'FROM stats.pg_stat_statements WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database()) '
    'ORDER BY {order} DESC LIMIT %s'
)
_RESET_AT: Final = 'SELECT stats_reset FROM stats.pg_stat_statements_info'
_RELATION_ROWS: Final = (
    'SELECT c.relname, c.reltuples::bigint FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
    "WHERE c.relkind = 'r' AND n.nspname = 'public'"
)


def reset(conn: psycopg.Connection[Any]) -> None:
    conn.execute('SELECT stats.pg_stat_statements_reset()')


def top_statements(conn: psycopg.Connection[Any]) -> list[dict[str, Any]]:
    """The top 25 by total time and the top 25 by mean time, each statement once."""
    seen: dict[str, dict[str, Any]] = {}
    for order, tag in (('total_exec_time', 'total'), ('mean_exec_time', 'mean')):
        for qid, query, calls, total, mean, rows in conn.execute(
            _STATS.format(order=order), (TOP_N,)
        ):
            entry = seen.setdefault(
                qid,
                {
                    'queryid': qid,
                    'query': query,
                    'calls': calls,
                    'total_ms': total,
                    'mean_ms': mean,
                    'rows': rows,
                    'in': [],
                },
            )
            entry['in'].append(tag)
    return list(seen.values())


def explain_statement(
    conn: psycopg.Connection[Any],
    statement: dict[str, Any],
    params: list[Any] | None,
    project: str | None,
) -> dict[str, Any] | None:
    """The plan root of one statement as the application role, or ``None`` when it cannot be explained."""
    from tests.db._app_plan import as_app

    options = 'ANALYZE, BUFFERS, FORMAT JSON' if params is not None else 'GENERIC_PLAN, FORMAT JSON'
    try:
        with as_app(conn, project) as app:
            row = app.execute(
                f'EXPLAIN ({options}) {statement["query"]}'.encode(), params
            ).fetchone()
    except psycopg.Error as exc:
        statement['explain_error'] = str(exc).splitlines()[0][:200]
        return None
    plan = row[0] if row else None
    plan = json.loads(plan) if isinstance(plan, str) else plan
    return plan[0]['Plan'] if plan else None


def run(ctx: Ctx) -> v.Row:
    bar = f'no seq scan above {ctx.args.seq_min_rows} rows, no nested loop above {ctx.args.loops_max} loops'
    params_by_id: dict[str, list[Any]] = {}
    if ctx.args.params_file:
        params_by_id = json.loads(ctx.args.params_file.read_text(encoding='utf-8'))
    with ctx.connect() as conn:
        window_start = conn.execute(_RESET_AT).fetchone()
        statements = top_statements(conn)
        relation_rows = {name: int(n) for name, n in conn.execute(_RELATION_ROWS)}
        findings: dict[str, list[str]] = {}
        for st in statements:
            if not v.explainable(st['query']):
                continue
            params = params_by_id.get(st['queryid'])
            if params is None and v.placeholder_count(st['query']) == 0:
                params = []
            plan = explain_statement(conn, st, params, ctx.args.project_id)
            if plan is not None:
                st['findings'] = v.plan_findings(
                    plan,
                    relation_rows,
                    seq_min_rows=ctx.args.seq_min_rows,
                    loops_max=ctx.args.loops_max,
                )
                findings[st['queryid']] = st['findings']
    verdict, summary = v.db_top_verdict(findings, len(statements))
    if ctx.args.since_reset:
        verdict, summary = v.since_reset_verdict(
            verdict, summary, window_start[0] if window_start else None
        )
    return v.Row(
        'db_top',
        verdict,
        bar,
        summary,
        {'window_start': window_start[0] if window_start else None, 'statements': statements},
    )
