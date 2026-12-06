"""Row ``vchord_live``: the vchordrq indexes of every vector table, a timed search and recall against exact.

* Per table of schema ``vec``: the ``vchordrq`` index (valid, ready, size), the table size, the ``lists`` and
  ``rerank_in_table`` of its options.
* Timing: ``/search/text`` and ``/library/search`` of the named project (``--project``) over ``--queries``
  public COCO captions (``--captions``, a ``captions_*.json`` or one caption per line), p50 and p95 after a
  warm-up, against ``--search-p95-ms`` (300, the ``search`` budget of ``library_bench_budgets.py``).
* Recall: for a sample of stored vectors, the top-k of the index scan (``vchordrq.probes`` set from
  ``OP_VECTOR_PROBES_PERCENT`` through ``src.domain.vector_index.probes``, as the product does) against the
  top-k of the same SQL with index scans off (an exact read). Bar ``--recall-bar``.

VectorChord docs: indexing and search settings (``vchordrq.probes`` is the lists to probe, one value for a
single-level ``lists = [N]``; ``vchordrq.epsilon`` default 1.9; ``rerank_in_table`` is a build option)
https://vchord.pgsty.com/docs/vchord/usage/indexing/ ; prefilter https://vchord.pgsty.com/docs/vchord/usage/filtering/ .
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.live_checks import verdict as v
from src.db.vector_ddl import SCHEMA
from src.domain import vector_index
from src.services.vector_index.paths import probes_percent


if TYPE_CHECKING:
    import psycopg

    from scripts.bench.live_checks.ctx import Ctx

_TABLES: Final = (
    'SELECT c.oid::regclass::text, GREATEST(c.reltuples, 0)::bigint, pg_table_size(c.oid), '
    'i.indexrelid::regclass::text, i.indisvalid, i.indisready, pg_relation_size(i.indexrelid), '
    'pg_get_indexdef(i.indexrelid) '
    'FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
    'LEFT JOIN pg_index i ON i.indrelid = c.oid AND i.indexrelid IN '
    "(SELECT x.oid FROM pg_class x JOIN pg_am a ON a.oid = x.relam WHERE a.amname = 'vchordrq') "
    "WHERE n.nspname = %s AND c.relkind = 'r' ORDER BY 3 DESC"
)
_LISTS: Final = re.compile(r'lists\s*=\s*\[(\d+)')
_RERANK: Final = re.compile(r'rerank_in_table\s*=\s*(true|false)')
WARM_UP: Final = 3
TOP_K: Final = 10
STATEMENT_TIMEOUT_MS: Final = 120_000


def table_facts(conn: psycopg.Connection[Any], min_rows: int) -> list[dict[str, Any]]:
    out = []
    for table, rows, tsize, index, valid, ready, isize, indexdef in conn.execute(
        _TABLES, (SCHEMA,)
    ):
        verdict, note = v.index_verdict(
            has_index=index is not None,
            valid=bool(valid),
            ready=bool(ready),
            table_rows=rows,
            min_rows=min_rows,
        )
        lists = _LISTS.search(indexdef or '')
        rerank = _RERANK.search(indexdef or '')
        out.append(
            {
                'table': table, 'rows': rows, 'table_bytes': tsize, 'index': index, 'index_bytes': isize,
                'valid': valid, 'ready': ready, 'lists': int(lists.group(1)) if lists else None,
                'rerank_in_table': rerank.group(1) if rerank else None, 'verdict': verdict, 'note': note,
            }
        )  # fmt: skip
    return out


def time_route(ctx: Ctx, path: str, queries: list[str]) -> list[float]:
    """Milliseconds of each query after ``WARM_UP`` uncounted ones; a non-200 answer stops the run."""
    timings: list[float] = []
    for i, q in enumerate(queries):
        started = time.perf_counter()
        reply = ctx.api.get(path, params={'q': q})
        elapsed = (time.perf_counter() - started) * 1000
        if reply.status != 200:
            msg = f'{path} answered {reply.status}'
            raise RuntimeError(msg)
        if i >= WARM_UP:
            timings.append(elapsed)
    return timings


def _top(
    conn: psycopg.Connection[Any], table: str, key: int, *, exact: bool, probes: int | None
) -> list[int]:
    settings = (
        ['SET LOCAL enable_indexscan = off', 'SET LOCAL enable_bitmapscan = off']
        if exact
        else ['SET LOCAL enable_seqscan = off']
    )
    with conn.transaction(force_rollback=True):
        conn.execute(f'SET LOCAL statement_timeout = {STATEMENT_TIMEOUT_MS}')
        for s in settings:
            conn.execute(s)
        if probes is not None and not exact:
            conn.execute("SELECT set_config('vchordrq.probes', %s, true)", (str(probes),))
        rows = conn.execute(
            f'SELECT subject_key FROM {table} ORDER BY embedding <=> '
            f'(SELECT embedding FROM {table} WHERE subject_key = %s) LIMIT {TOP_K}',  # nosec B608
            (key,),
        ).fetchall()
    return [r[0] for r in rows]


def recall_of(conn: psycopg.Connection[Any], fact: dict[str, Any], sample: int) -> float | None:
    """Mean recall@k of the index scan against the exact read over ``sample`` stored vectors."""
    if fact['index'] is None or fact['rows'] == 0:
        return None
    percent = min(100.0, max(0.01, 5000 / fact['rows'] * 100))
    keys = [
        r[0]
        for r in conn.execute(
            f'SELECT subject_key FROM {fact["table"]} TABLESAMPLE SYSTEM ({percent}) LIMIT {int(sample)}'  # nosec B608
        )
    ]
    lists = fact['lists']
    probes = vector_index.probes(lists, probes_percent()) if lists and lists > 1 else None
    pairs = [
        (
            _top(conn, fact['table'], k, exact=False, probes=probes),
            _top(conn, fact['table'], k, exact=True, probes=None),
        )
        for k in keys
    ]
    return v.mean_recall(pairs)


def run(ctx: Ctx) -> v.Row:
    a = ctx.args
    with ctx.connect() as conn:
        facts = table_facts(conn, a.min_index_rows)
        indexed = [f for f in facts if f['index'] is not None and f['rows'] > 0]
        recall = recall_of(conn, indexed[0], a.recall_sample) if indexed else None
    timings: dict[str, dict[str, float]] = {}
    p95s: list[float] = []
    if a.captions and a.project:
        queries = v.pick_queries(
            v.parse_captions(a.captions.read_text(encoding='utf-8')), a.queries + WARM_UP, a.seed
        )
        for name, path in (('search_text', '/search/text'), ('library_search', '/library/search')):
            summary = v.latency_summary(
                time_route(ctx, ctx.api.project_path(a.project, path), queries)
            )
            timings[name] = summary
            p95s.append(summary['p95_ms'])
    worst_p95 = max(p95s) if p95s else None
    s_verdict, s_note = v.search_verdict(
        worst_p95, recall, p95_bar_ms=a.search_p95_ms, recall_bar=a.recall_bar
    )
    verdict = v.worst([f['verdict'] for f in facts] + [s_verdict])
    if not facts:
        verdict, s_note = 'info', f'no table in schema {SCHEMA}'
    return v.Row(
        'vchord_live',
        verdict,
        f'valid index on tables over {a.min_index_rows} rows; search p95 <= {a.search_p95_ms:.0f} ms; recall@{TOP_K} >= {a.recall_bar}',
        s_note,
        {
            'tables': facts, 'timings': timings, 'recall_at_k': recall, 'k': TOP_K,
            'probes_percent': probes_percent(), 'OP_VECTOR_PROBES_PERCENT_in_effect': probes_percent(),
        },
    )  # fmt: skip
