"""Report: join the static inventory, the captures, the plans and ``pg_stat_statements`` into ``inventory.json``.

Plan 18, section 4.5. The join key is the normalised text (:mod:`normalise`); a static template site matches a
captured text by its regular expression. The verdict and its thresholds are the live checks' own
(:mod:`scripts.bench.live_checks.verdict`, ``--seq-min-rows`` of ``live_checks.run``), not a fork.

``inventory.json`` (schema 1) is read by the fix lanes; the gap lists are in it and in ``inventory.md``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Final

from scripts.bench.live_checks import run as live_run, verdict as v
from scripts.bench.sqlaudit import budgets as bud, normalise as nm


SCHEMA: Final = 1
SEQ_MIN_ROWS: Final[int] = live_run.build_parser().get_default('seq_min_rows')
_NOT_EXECUTABLE: Final = (
    'captured form only: no executable text from a static site or pg_stat_statements'
)


def _site_rows(
    static_doc: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], list[tuple[re.Pattern[str], dict[str, Any]]]]:
    exact: dict[str, list[dict[str, Any]]] = defaultdict(list)
    templates: list[tuple[re.Pattern[str], dict[str, Any]]] = []
    for site in static_doc['sites']:
        if not site.get('text'):
            continue
        if site.get('template'):
            templates.append((re.compile(site['pattern'], re.DOTALL), site))
        else:
            exact[site['key']].append(site)
    return exact, templates


def _merge_captures(captures: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for doc in captures:
        for row in doc['statements']:
            slot = merged.setdefault(row['key'], {'text': row['text'], 'entries': {}})
            entry = slot['entries'].setdefault(
                row['entry'], {'calls': 0, 'requests': 0, 'weighted': 0.0}
            )
            entry['calls'] += row['calls']
            if row['calls_per_request'] is not None:
                entry['requests'] += row['requests']
                entry['weighted'] += row['calls_per_request'] * row['requests']
    return merged


def assemble(
    run: str,
    static_doc: dict[str, Any],
    captures: list[dict[str, Any]],
    resolved: dict[str, Any] | None = None,
    coverage: list[dict[str, str]] | None = None,
    classes: dict[str, str] | None = None,
    all_entries: list[str] | None = None,
) -> dict[str, Any]:
    exact, templates = _site_rows(static_doc)
    captured = _merge_captures(captures)
    explain = (resolved or {}).get('explain', {})
    pgss = (resolved or {}).get('pgss', {})
    tests: dict[str, set[str]] = defaultdict(set)
    for item in coverage or []:
        tests[nm.key(item['text'])].add(item['node'])

    keys = set(captured) | set(exact) | set(pgss)
    rows: list[dict[str, Any]] = []
    matched_sites: set[str] = set()
    for key in sorted(keys):
        text = captured.get(key, {}).get('text') or (
            exact[key][0]['text'] if key in exact else pgss[key]['text']
        )
        sites = list(exact.get(key, []))
        if not sites:
            sites = [site for pattern, site in templates if pattern.fullmatch(nm.normalise(text))]
        if key in captured or key in pgss:
            matched_sites.update(site['file_line'] for site in sites)
        entries = [
            {
                'entry': name,
                'calls_per_request': (e['weighted'] / e['requests']) if e['requests'] else None,
            }
            for name, e in sorted(captured.get(key, {}).get('entries', {}).items())
        ]
        letter = bud.strictest((classes or {}).get(e['entry'], '') for e in entries)
        plan = explain.get(key, {})
        stats = pgss.get(key)
        rows.append(
            {
                'key': key,
                'site': sites[0]['site'] if sites else None,
                'file_line': sites[0]['file_line'] if sites else None,
                'kind': sites[0]['kind'] if sites else None,
                'flags': sorted({f for s in sites for f in s['flags']}),
                'other_sites': [s['file_line'] for s in sites[1:]],
                'entries': entries,
                'class': letter,
                'plan_tests': sorted(tests.get(key, [])),
                'generic_plan_at_scale': plan.get('generic_plan_at_scale'),
                'pgss': (
                    {
                        k: stats[k]
                        for k in ('calls', 'mean_ms', 'p95_ms', 'temp_blks_written', 'rows')
                    }
                    if stats
                    else None
                ),
                'unresolved': plan.get('unresolved')
                or (None if key in explain else _NOT_EXECUTABLE),
            }
        )
    seen_entries = {e['entry'] for row in rows for e in row['entries']}
    sites_never_run = sorted(
        s['file_line']
        for s in static_doc['sites']
        if s.get('text') and s['file_line'] not in matched_sites
    ) + sorted(s['file_line'] for s in static_doc['sites'] if s['kind'] in {'core', 'call_loop'})
    inventory = {
        'schema': SCHEMA,
        'run': run,
        'statements': rows,
        'entries_unexercised': sorted(set(all_entries or []) - seen_entries),
        'sites_never_run': sites_never_run,
        'unmapped_pgss': sorted(k for k in pgss if k not in exact and k not in captured),
        'coverage_supplied': coverage is not None,
        'breaches': _breaches(rows),
    }
    findings = {
        row['key']: [f'seq scan of {row["generic_plan_at_scale"]["seq_scan_rows"]} rows']
        for row in rows
        if row['generic_plan_at_scale']
        and row['generic_plan_at_scale']['seq_scan_rows'] > SEQ_MIN_ROWS
    }
    verdict, summary = v.db_top_verdict(findings, len(explain))
    inventory['verdict'] = {'verdict': verdict, 'summary': summary, 'seq_min_rows': SEQ_MIN_ROWS}
    return inventory


def _breaches(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Registered budgets (``budgets.py``) that a measured statement breaks."""
    found: list[dict[str, Any]] = []
    for row in rows:
        letter = row['class']
        if letter is None:
            continue
        stats = row['pgss'] or {}
        ms = stats.get('p95_ms') if stats.get('p95_ms') is not None else stats.get('mean_ms')
        why = bud.exceeds(letter, statement_p95_ms=ms)
        if letter in bud.NO_TEMP_BLOCKS_CLASSES and stats.get('temp_blks_written'):
            why.append(f'{stats["temp_blks_written"]} temp blocks written in class {letter}')
        ceiling = bud.STRUCTURAL_CEILINGS.get(letter)
        for entry in row['entries']:
            n = entry['calls_per_request']
            if ceiling is not None and n is not None and n > ceiling:
                why.append(f'{n:.1f} calls per request on {entry["entry"]} > {ceiling}')
        if why:
            found.append({'key': row['key'], 'site': row['site'], 'class': letter, 'why': why})
    return found


def markdown(inv: dict[str, Any], heaviest: list[dict[str, Any]] | None = None) -> str:
    rows = inv['statements']
    out = [
        f'# SQL inventory {inv["run"]}',
        '',
        f'Verdict: **{inv["verdict"]["verdict"]}**, {inv["verdict"]["summary"]} (bar: seq scan above {SEQ_MIN_ROWS} rows).',
        f'{len(rows)} statements; {sum(1 for r in rows if r["unresolved"])} unresolved.',
        '',
        '## Registered budgets (plan 18, 9.1 and 9.3)',
        '',
        '| Class | What | p95 ms | p99 ms | Statement p95 ms | Growth | Calls per request ceiling |',
        '|---|---|---|---|---|---|---|',
    ]
    out += [
        f'| {b.letter} | {b.what} | {b.p95_ms} | {b.p99_ms} | {b.statement_p95_ms} | {b.growth} | '
        f'{bud.STRUCTURAL_CEILINGS.get(b.letter, "constant")} |'
        for b in bud.BUDGETS.values()
    ]
    out += [
        '',
        f'Preamble at most {bud.PREAMBLE_P95_MS} ms p95, {bud.PREAMBLE_CEILING["transactions"]} transaction and '
        f'{bud.PREAMBLE_CEILING["statements"]} statements; pool wait p99 at most {bud.POOL_WAIT_P99_MS} ms; '
        f'no idle in transaction over {bud.IDLE_IN_TRANSACTION_S} s; no temp blocks in classes '
        f'{"".join(sorted(bud.NO_TEMP_BLOCKS_CLASSES))}. Library rows (p95 ms): '
        + ', '.join(f'{k} {int(ms)}' for k, ms in bud.LIBRARY_P95_MS.items())
        + '.',
        '',
        '## Budget breaches',
        '',
    ]
    out += [
        f'- `{b["key"]}` {b["site"]} (class {b["class"]}): {"; ".join(b["why"])}'
        for b in inv['breaches']
    ] or ['None.']
    gaps: list[tuple[str, list[str]]] = [
        (
            'Statements with no plan test'
            + ('' if inv['coverage_supplied'] else ' (coverage not supplied: every statement)'),
            [f'{r["site"] or r["key"]}' for r in rows if not r['plan_tests']],
        ),
        (
            'Statements whose generic plan at scale reads a large table sequentially',
            [
                f'{r["site"] or r["key"]} ({r["generic_plan_at_scale"]["seq_scan_rows"]} rows)'
                for r in rows
                if r['generic_plan_at_scale']
                and r['generic_plan_at_scale']['seq_scan_rows'] > SEQ_MIN_ROWS
            ],
        ),
        (
            'Statements seen under load in no static site',
            [r['key'] for r in rows if r['entries'] and r['site'] is None],
        ),
        ('Routes and tasks never exercised', inv['entries_unexercised']),
        ('Sites never run by tests or load', inv['sites_never_run']),
        ('pg_stat_statements texts mapped to nothing', inv['unmapped_pgss']),
    ]
    for title, items in gaps:
        out += ['', f'## {title}', '', f'{len(items)} found.', '']
        out += [f'- {item}' for item in items[:200]]
    if heaviest:
        out += ['', '## Heaviest statements (the live checks reader)', '']
        out += [
            f'- `{h["queryid"]}` {h["calls"]} calls, mean {h["mean_ms"]:.2f} ms' for h in heaviest
        ]
    return '\n'.join(out) + '\n'


def _load(path: Path | None) -> Any:
    return json.loads(path.read_text(encoding='utf-8')) if path else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='write inventory.json and inventory.md')
    parser.add_argument('--run', required=True)
    parser.add_argument('--static', type=Path, required=True)
    parser.add_argument(
        '--capture',
        type=Path,
        action='append',
        default=[],
        help='a capture_plugin JSON (repeatable)',
    )
    parser.add_argument('--resolved', type=Path, help='the JSON of resolve.py')
    parser.add_argument(
        '--coverage', type=Path, help='the plan-test coverage sink: [{"text":..., "node":...}]'
    )
    parser.add_argument('--classes', type=Path, help='{entry: budget class letter}')
    parser.add_argument('--entries', type=Path, help='every route and task entry, one JSON list')
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    resolved = _load(args.resolved)
    inv = assemble(
        args.run,
        _load(args.static),
        [_load(p) for p in args.capture],
        resolved,
        _load(args.coverage),
        _load(args.classes),
        _load(args.entries),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'inventory.json').write_text(json.dumps(inv, indent=1), encoding='utf-8')
    (args.out_dir / 'inventory.md').write_text(
        markdown(inv, (resolved or {}).get('heaviest')), encoding='utf-8'
    )
    print(json.dumps({'statements': len(inv['statements']), 'verdict': inv['verdict']['verdict']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
