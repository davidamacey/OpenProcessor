"""The run report of one timed turn (plan 18, sections 4.5, 5.5 and 8): what the turn measured against what was promised.

A turn directory holds the raw outputs the wave collected (all files optional but ``locust_stats.csv``):

* ``locust_stats.csv`` (Locust ``--csv`` prefix + ``_stats.csv``, https://docs.locust.io/en/stable/running-without-web-ui.html),
* ``scrape_start.prom`` and ``scrape_end.prom`` (Prometheus text of the API ``/metrics``),
* ``pgss.json`` (:func:`dump_pgss`: ``stats.pg_stat_statements`` after the reset, and ``pg_stat_statements_info.dealloc``),
* ``stats_start.json`` and ``stats_end.json`` (:func:`dump_stats`), the cumulative views before and after,
* ``sampler.json`` (``pg_sampler``), ``auto_explain.log`` (the server log of pass B), ``host.json`` (1-minute load
  and core count per sample, plus the hardware, scale, settings and ``label``),
* ``classes.json``: ``{"<locust name>": {"class": "B", "library_row": "timeline photos" | null}}``.

Reading rules (section 8): client p50, p95, p99 from the CSV, the verdict on the client p95 minus the client
overhead on ``/live``; fewer than 300 calls reports p95 only (p99 "too few samples"), fewer than 100 neither; a server
histogram p99 is a range between two bucket bounds; a turn is noisy when the 1-minute load exceeded the core count at
any sample; the cache regime comes from the ``pg_statio_user_tables`` hit ratio; a ``pg_stat_statements`` eviction in
the window (``dealloc`` grew) marks the turn incomplete. The verdict of a route is the worst repetition (:func:`worst_of`).

    .venv/bin/python -m scripts.bench.sqlaudit.run_report build --run m1-a1 --turn DIR --out DIR/run_report.json
    .venv/bin/python -m scripts.bench.sqlaudit.run_report worst REP1/run_report.json REP2/run_report.json REP3/run_report.json
    .venv/bin/python -m scripts.bench.sqlaudit.run_report snapshot --kind pgss --out DIR/pgss.json   # libpq env
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from prometheus_client.parser import text_string_to_metric_families

from scripts.bench.sqlaudit import budgets as bud, pg_sampler as sampler, resolve as res


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SCHEMA: Final = 1
FULL_SAMPLES: Final = 300
P95_SAMPLES: Final = 100
OVERHEAD_ROW: Final = '/live'
WARM: Final = 0.99
PARTLY_WARM: Final = 0.90


def read_locust(path: Path) -> dict[str, dict[str, Any]]:
    """``name -> {calls, failures, p50, p95, p99}`` from a Locust ``_stats.csv`` (the ``Aggregated`` row is dropped)."""
    out: dict[str, dict[str, Any]] = {}
    with path.open(newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            if row['Name'] == 'Aggregated':
                continue
            out[f'{row["Type"]} {row["Name"]}'.strip()] = {
                'calls': int(row['Request Count']),
                'failures': int(row['Failure Count']),
                'p50': float(row['50%']),
                'p95': float(row['95%']),
                'p99': float(row['99%']),
            }
    return out


def sample_rule(calls: int) -> dict[str, str | None]:
    """What a route with ``calls`` samples may report (6.1): p99 needs 300, p95 needs 100."""
    if calls >= FULL_SAMPLES:
        return {'p95': 'ok', 'p99': 'ok'}
    if calls >= P95_SAMPLES:
        return {'p95': 'ok', 'p99': 'too few samples'}
    return {'p95': 'too few samples', 'p99': 'too few samples'}


def route_rows(
    locust: Mapping[str, Mapping[str, Any]], classes: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """One row per route: client numbers, the overhead-corrected p95, the budget and what breaks it."""
    live = next((v for k, v in locust.items() if k.endswith(OVERHEAD_ROW)), None)
    overhead = float(live['p95']) if live else 0.0
    rows = []
    for name, m in sorted(locust.items()):
        rule = sample_rule(m['calls'])
        meta = classes.get(name, {})
        letter = meta.get('class')
        corrected = max(0.0, m['p95'] - overhead) if rule['p95'] == 'ok' else None
        broken: list[str] = []
        if letter in bud.BUDGETS and corrected is not None and not name.endswith(OVERHEAD_ROW):
            broken = bud.exceeds(letter, p95_ms=corrected)
            row_p95 = bud.LIBRARY_P95_MS.get(meta.get('library_row') or '')
            if row_p95 is not None and corrected > row_p95:
                broken.append(f'p95 {corrected:.0f} ms > {row_p95:.0f} ms ({meta["library_row"]})')
        rows.append(
            {
                'route': name,
                'class': letter,
                'calls': m['calls'],
                'failures': m['failures'],
                'p50_ms': m['p50'],
                'p95_ms': m['p95'] if rule['p95'] == 'ok' else rule['p95'],
                'p99_ms': m['p99'] if rule['p99'] == 'ok' else rule['p99'],
                'p95_minus_overhead_ms': corrected,
                'verdict': 'unjudged'
                if corrected is None or letter is None
                else ('over' if broken else 'pass'),
                'broken': broken,
            }
        )
    return rows


def worst_of(turns: Sequence[Sequence[Mapping[str, Any]]]) -> dict[str, str]:
    """``route -> verdict`` over the repetitions: the worst one (``over`` beats ``pass`` beats ``unjudged``)."""
    order = ['unjudged', 'pass', 'over']
    worst: dict[str, str] = {}
    for rows in turns:
        for row in rows:
            old = worst.get(row['route'], 'unjudged')
            worst[row['route']] = max(old, row['verdict'], key=order.index)
    return worst


def histogram_ranges(text: str, quantile: float = 0.99) -> dict[str, list[float | None]]:
    """``histogram{labels}`` -> ``[lower, upper]`` bucket bounds that hold the quantile (a range, not a number)."""
    buckets: dict[str, list[tuple[float, float]]] = {}
    for family in text_string_to_metric_families(text):
        if family.type != 'histogram':
            continue
        for s in family.samples:
            if not s.name.endswith('_bucket'):
                continue
            labels = {k: v for k, v in s.labels.items() if k != 'le'}
            ident = family.name + json.dumps(labels, sort_keys=True)
            buckets.setdefault(ident, []).append((float(s.labels['le']), s.value))
    out: dict[str, list[float | None]] = {}
    for ident, pairs in buckets.items():
        pairs.sort()
        total = pairs[-1][1]
        if not total:
            continue
        lower = 0.0
        for bound, count in pairs:
            if count >= quantile * total:
                out[ident] = [lower, None if bound == float('inf') else bound]
                break
            lower = bound
    return out


def counter_deltas(start: str, end: str) -> dict[str, float]:
    """Counter and histogram ``_count`` / ``_sum`` growth between two scrapes, by sample name and labels."""

    def read(text: str) -> dict[str, float]:
        out = {}
        for family in text_string_to_metric_families(text):
            for s in family.samples:
                if s.name.endswith(('_total', '_count', '_sum')):
                    out[s.name + json.dumps(s.labels, sort_keys=True)] = s.value
        return out

    before, after = read(start), read(end)
    return {k: v - before.get(k, 0.0) for k, v in after.items() if v != before.get(k, 0.0)}


def cache_regime(stat_delta: Mapping[str, Any]) -> dict[str, Any]:
    """warm (hit ratio >= 0.99), partly warm (>= 0.90) or cold from the ``pg_statio_user_tables`` delta, per table and in all."""
    per_table: dict[str, float] = {}
    hits = reads = 0.0
    for row in stat_delta.get('pg_statio_user_tables', []):
        hit, read = row['delta'].get('heap_blks_hit', 0.0), row['delta'].get('heap_blks_read', 0.0)
        hits, reads = hits + hit, reads + read
        if hit + read:
            per_table[str(row['key'][0])] = hit / (hit + read)
    ratio = hits / (hits + reads) if hits + reads else None
    regime = (
        'unknown'
        if ratio is None
        else 'warm'
        if ratio >= WARM
        else 'partly warm'
        if ratio >= PARTLY_WARM
        else 'cold'
    )
    io_reads = sum(
        r['delta'].get('reads', 0.0)
        for r in stat_delta.get('pg_stat_io', [])
        if r['key'][0] == 'client backend'
    )
    return {
        'regime': regime,
        'hit_ratio': ratio,
        'pg_stat_io_client_reads': io_reads,
        'by_table': per_table,
    }


def noisy(host: Sequence[Mapping[str, float]]) -> bool:
    """A turn is noisy (and repeated) when the 1-minute load average exceeded the core count at any sample."""
    return any(s['load1'] > s['cores'] for s in host)


def parse_auto_explain(log: str) -> list[dict[str, Any]]:
    """The plans of an auto_explain JSON log (``duration: N ms  plan:`` then one JSON object), no parse of timings."""
    decoder = json.JSONDecoder()
    plans = []
    pos = 0
    while (at := log.find('plan:', pos)) != -1:
        start = log.find('{', at)
        if start == -1:
            break
        head = log[max(0, log.rfind('duration:', 0, at)) : at]
        try:
            doc, end = decoder.raw_decode(log[start:])
        except json.JSONDecodeError:
            pos = at + 5
            continue
        pos = start + end
        text = json.dumps(doc.get('Plan', doc))
        plans.append(
            {
                'duration_ms': _duration(head),
                'query': doc.get('Query Text'),
                'seq_scans': sorted(set(_seq_relations(doc.get('Plan', doc)))),
                'temp_blocks': 'Temp Written Blocks' in text
                and '"Temp Written Blocks": 0' not in text,
            }
        )
    return plans


def _duration(head: str) -> float | None:
    words = head.replace('duration:', ' ').split()
    try:
        return float(words[0])
    except (IndexError, ValueError):
        return None


def _seq_relations(node: Mapping[str, Any]) -> list[str]:
    found = (
        [node['Relation Name']]
        if node.get('Node Type') == 'Seq Scan' and 'Relation Name' in node
        else []
    )
    for child in node.get('Plans', []):
        found.extend(_seq_relations(child))
    return found


def dump_pgss(conn: Any) -> dict[str, Any]:
    """``stats.pg_stat_statements`` merged by normalised text, with ``dealloc`` (evictions) from the info view."""
    dealloc = conn.execute('SELECT dealloc FROM stats.pg_stat_statements_info').fetchone()[0]
    return {'dealloc': dealloc, 'statements': res.pgss_by_key(conn)}


def dump_stats(conn: Any) -> dict[str, Any]:
    """The cumulative views as JSON: ``view -> [{key, counters}]``."""
    return {
        view: [{'key': list(k), 'counters': c} for k, c in rows.items()]
        for view, rows in sampler.snapshot(conn).items()
    }


def _load_stats(doc: Mapping[str, Any]) -> dict[str, dict[tuple[Any, ...], dict[str, float]]]:
    return {v: {tuple(r['key']): r['counters'] for r in rows} for v, rows in doc.items()}


def build(run: str, turn: Path, dealloc_before: int = 0) -> dict[str, Any]:
    """The report of one turn directory (see the module docstring for the files)."""

    def load(name: str) -> Any:
        path = turn / name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None

    def read_text(name: str) -> str | None:
        path = turn / name
        return path.read_text(encoding='utf-8') if path.exists() else None

    classes = load('classes.json') or {}
    host = load('host.json') or {}
    pgss = load('pgss.json')
    stats_before, stats_after = load('stats_start.json'), load('stats_end.json')
    stat_delta = (
        sampler.delta(_load_stats(stats_before), _load_stats(stats_after))
        if stats_before and stats_after
        else {}
    )
    start, end = read_text('scrape_start.prom'), read_text('scrape_end.prom')
    log = read_text('auto_explain.log')
    plans = parse_auto_explain(log) if log else []
    evicted = bool(pgss) and pgss['dealloc'] > dealloc_before
    return {
        'schema': SCHEMA,
        'run': run,
        'label': host.get('label', 'replica'),
        'hardware': host.get('hardware'),
        'scale': host.get('scale'),
        'settings': host.get('settings'),
        'synchronous_commit': host.get('synchronous_commit'),
        'noisy': noisy(host.get('samples', [])),
        'incomplete': evicted,
        'incomplete_reason': 'pg_stat_statements evicted entries in the window (dealloc grew)'
        if evicted
        else None,
        'routes': route_rows(read_locust(turn / 'locust_stats.csv'), classes),
        'server_p99_ranges': histogram_ranges(end) if end else {},
        'scrape_deltas': counter_deltas(start, end) if start and end else {},
        'pgss': pgss,
        'stat_deltas': stat_delta,
        'cache': cache_regime(stat_delta),
        'sampler': load('sampler.json'),
        'auto_explain': {
            'plans': len(plans),
            'seq_scans': sorted({r for p in plans for r in p['seq_scans']}),
            'slow': plans[:200],
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='the report of one turn directory')
    b.add_argument('--run', required=True)
    b.add_argument('--turn', required=True, type=Path)
    b.add_argument('--dealloc-before', type=int, default=0)
    b.add_argument('--out', required=True, type=Path)
    s = sub.add_parser(
        'snapshot', help='dump pg_stat_statements or the cumulative views (libpq environment)'
    )
    s.add_argument('--kind', choices=('pgss', 'stats'), required=True)
    s.add_argument('--out', required=True, type=Path)
    a = parser.parse_args(argv)
    if a.cmd == 'worst':
        turns = [json.loads(p.read_text(encoding='utf-8'))['routes'] for p in a.reports]
        sys.stdout.write(json.dumps(worst_of(turns), indent=1, sort_keys=True) + '\n')
        return 0
    if a.cmd == 'build':
        report = build(a.run, a.turn, a.dealloc_before)
    else:
        import psycopg

        with psycopg.connect(autocommit=True, connect_timeout=10) as conn:
            report = dump_pgss(conn) if a.kind == 'pgss' else dump_stats(conn)
    a.out.write_text(json.dumps(report, indent=1, default=str) + '\n', encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
