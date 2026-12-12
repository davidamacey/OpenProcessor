"""Resolve: plan every inventoried statement as the application role, and read ``pg_stat_statements`` by key.

Plan 18, section 4.5. Imports :func:`rows_db.explain_statement` and :func:`rows_db.top_statements` (no copy):
the plan of a statement runs as ``op_app`` under row-level security, rolled back, through ``tests/db/_app_plan.py``.
``EXPLAIN (GENERIC_PLAN, FORMAT JSON)`` takes the placeholders as ``$n`` and allows no ``ANALYZE``
(PostgreSQL 16 or later, https://www.postgresql.org/docs/18/sql-explain.html); a statement that does not plan
(an untyped ``= ANY($1)`` is the usual case) is *unresolved* with its error, never dropped.
``pg_stat_statements`` (https://www.postgresql.org/docs/18/pgstatstatements.html) is read whole from schema
``stats`` and merged by the normalised text, because one statement can carry several query identifiers (4.4).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.live_checks import rows_db
from scripts.bench.sqlaudit import normalise as nm


if TYPE_CHECKING:
    import psycopg

_NAMED: Final = re.compile(r'%\(\w+\)s|(?<![:\w]):[A-Za-z_]\w*')
_PGSS_ALL: Final = (
    'SELECT query, calls, total_exec_time, rows, temp_blks_written '
    'FROM stats.pg_stat_statements WHERE dbid = (SELECT oid FROM pg_database WHERE datname = current_database())'
)
_RELATION_ROWS: Final = (
    'SELECT c.relname, c.reltuples::bigint FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
    "WHERE c.relkind = 'r' AND n.nspname = 'public'"
)


def numbered(text: str) -> str:
    """The text with ``:name`` and ``%(name)s`` placeholders as ``$1``, ``$2``, ... (one number per name)."""
    seen: dict[str, int] = {}

    def number(match: re.Match[str]) -> str:
        name = (
            match.group(0).strip('%()s:') if match.group(0).startswith('%') else match.group(0)[1:]
        )
        return f'${seen.setdefault(name, len(seen) + 1)}'

    return _NAMED.sub(number, text)


def plan_summary(plan: dict[str, Any], relation_rows: dict[str, int]) -> dict[str, Any]:
    """What the report keeps of a plan root: the rows of the largest relation read sequentially, the first index."""
    seq_rows = 0
    indexes: list[str] = []

    def walk(node: dict[str, Any]) -> None:
        nonlocal seq_rows
        if node.get('Node Type') == 'Seq Scan':
            seq_rows = max(seq_rows, relation_rows.get(node.get('Relation Name', ''), 0))
        index = node.get('Index Name')
        if index and index not in indexes:
            indexes.append(index)
        for child in node.get('Plans', []):
            walk(child)

    walk(plan)
    return {'seq_scan_rows': seq_rows, 'index': indexes[0] if indexes else None, 'indexes': indexes}


def explain_all(
    conn: psycopg.Connection[Any],
    statements: dict[str, str],
    project: str | None,
    out_dir: Path,
) -> dict[str, dict[str, Any]]:
    """``key -> {'generic_plan_at_scale': ..., 'unresolved': ...}`` for ``key -> statement text``; plans go to ``out_dir/explain/``."""
    relation_rows = {name: int(n) for name, n in conn.execute(_RELATION_ROWS)}
    (out_dir / 'explain').mkdir(parents=True, exist_ok=True)
    resolved: dict[str, dict[str, Any]] = {}
    for key, text in sorted(statements.items()):
        entry: dict[str, Any] = {'query': numbered(text)}
        plan = rows_db.explain_statement(conn, entry, None, project)
        if plan is None:
            resolved[key] = {
                'generic_plan_at_scale': None,
                'unresolved': entry.get('explain_error', 'no plan returned'),
            }
            continue
        path = out_dir / 'explain' / f'{key}.json'
        path.write_text(json.dumps(plan, indent=1), encoding='utf-8')
        resolved[key] = {
            'generic_plan_at_scale': {
                **plan_summary(plan, relation_rows),
                'path': f'explain/{key}.json',
            },
            'unresolved': None,
        }
    return resolved


def pgss_by_key(conn: psycopg.Connection[Any]) -> dict[str, dict[str, Any]]:
    """Every ``stats.pg_stat_statements`` row of this database, merged by the normalised text."""
    merged: dict[str, dict[str, Any]] = defaultdict(
        lambda: {'calls': 0, 'total_ms': 0.0, 'temp_blks_written': 0, 'rows': 0, 'text': ''}
    )
    for query, calls, total, rows, temp in conn.execute(_PGSS_ALL):
        slot = merged[nm.key(query)]
        slot['text'] = nm.normalise(query)
        slot['calls'] += calls
        slot['total_ms'] += total
        slot['rows'] += rows
        slot['temp_blks_written'] += temp
    for slot in merged.values():
        slot['mean_ms'] = slot['total_ms'] / slot['calls'] if slot['calls'] else 0.0
        slot['p95_ms'] = (
            None  # pg_stat_statements keeps no quantiles; the load run's statement timings fill it
        )
    return dict(merged)


def heaviest(conn: psycopg.Connection[Any]) -> list[dict[str, Any]]:
    """The top statements by total and by mean time (the live checks' own reader)."""
    return rows_db.top_statements(conn)


def statements_to_plan(
    static_doc: dict[str, Any], pgss: dict[str, dict[str, Any]]
) -> dict[str, str]:
    """``key -> text``: every static text that is not a template, then the pg_stat_statements text of each key
    no static site holds (a Core statement has no static text; the database saw what ran)."""
    texts = {
        site['key']: site['text']
        for site in static_doc['sites']
        if site.get('text') and not site.get('template')
    }
    for key, slot in pgss.items():
        texts.setdefault(key, slot['text'])
    return texts


def main(argv: list[str] | None = None) -> int:
    from scripts.bench.live_checks.ctx import pg_connect

    parser = argparse.ArgumentParser(
        description='plan the inventory as the application role and read pg_stat_statements'
    )
    parser.add_argument(
        '--static', type=Path, required=True, help='the JSON of inventory_static.py'
    )
    parser.add_argument(
        '--out-dir', type=Path, required=True, help='artifacts_local/sqlaudit/<run>'
    )
    parser.add_argument(
        '--project-id', default=None, help='the project uuid plans bind (default: deployment scope)'
    )
    args = parser.parse_args(argv)
    static_doc = json.loads(args.static.read_text(encoding='utf-8'))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with pg_connect() as conn:
        pgss = pgss_by_key(conn)
        resolved = explain_all(
            conn, statements_to_plan(static_doc, pgss), args.project_id, args.out_dir
        )
        top = heaviest(conn)
    document = {'schema': 1, 'explain': resolved, 'pgss': pgss, 'heaviest': top}
    (args.out_dir / 'resolved.json').write_text(
        json.dumps(document, indent=1, sort_keys=True), encoding='utf-8'
    )
    print(
        json.dumps(
            {
                'planned': len(resolved),
                'unresolved': sum(1 for r in resolved.values() if r['unresolved']),
            }
        )
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
