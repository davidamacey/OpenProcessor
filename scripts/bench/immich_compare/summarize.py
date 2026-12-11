#!/usr/bin/env python3
"""Summary tables of the Immich comparison from <report>/runs/rows.jsonl and <report>/runs/q_*.jsonl.

    $PY -m scripts.bench.immich_compare.summarize --report-dir <report folder> [--out <file>]

Speed: one line per run row (app, set, label, run tag, status, N, T1, T2, photos/s, missing, bulk options,
CPU cores mean, RSS peak, GPU use mean, node-0 busy before), then per cell (app, set, label, build) the median and min to
max of the complete runs, with the spread against the median and a flag above 10 %. Warm-ups, refused, invalid and
shakedown rows are listed and never folded into a cell. Quality: the summary row of every q_*.jsonl.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.immich_compare import cmpkit


COUNTED = {'complete'}
SPREAD_FLAG = 0.10


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return '-'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def bulk_label(r: dict[str, Any]) -> str:
    if r.get('app') == 'openprocessor':
        return json.dumps(r.get('bulk_options'))
    return 'defaults' if r.get('rung') in (None, 'default') else f'rung {r.get("rung")}'


def setup_label(r: dict[str, Any]) -> str:
    """What the app ran: the Immich version and its ML settings, or our processing preset and encoder."""
    if r.get('app') == 'immich':
        models = r.get('ml_models') or {}
        return f'{r.get("immich_running", r.get("version", "-"))} clip={models.get("clip", "-")}'
    preset = r.get('processing_preset') or 'default'
    return f'{preset} / {r.get("encoder") or "-"}'


def build_label(r: dict[str, Any]) -> str:
    """The build a row measured: the ``version`` the tool recorded (the Immich tag; for us the image tag and the
    executor). Rows of two builds are two cells, never one median."""
    return str(r.get('version') or '-')


def speed_rows(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        '| app | set | label | setup | run | status | N | T1 s | T2 s | photos/s (T2) | missing | bulk | CPU cores | RSS GiB | GPU % | cpus busy % |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        if r.get('measure') == 'T11':
            continue
        res = r.get('resources') or {}
        gate = r.get('gate_before') or {}
        out.append(
            '| ' + ' | '.join([
                r.get('app', '-'), r.get('set', '-'), r.get('label', '-'), setup_label(r), r.get('run_tag', '-'),
                r.get('status', '-'), fmt(r.get('n')), fmt(r.get('t1_searchable_s')), fmt(r.get('t2_full_s')),
                fmt(r.get('photos_per_s_full'), 2), json.dumps(r.get('missing')) if r.get('missing') else '-',
                bulk_label(r),
                fmt(res.get('cpu_cores_mean'), 2), fmt(res.get('rss_stack_peak_gib'), 1),
                fmt(res.get('gpu_util_mean_pct')), fmt(gate.get('cpus_busy_pct')),
            ]) + ' |'
        )  # fmt: skip
    return out


def cells(rows: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if (
            r.get('status') in COUNTED
            and r.get('label') not in ('warmup',)
            and 'shake' not in str(r.get('label'))
        ):
            if 'precheck' in str(r.get('label')):
                continue
            groups.setdefault((r['app'], r['set'], r['label'], build_label(r)), []).append(r)
    out = [
        '| app | set | label | build | runs | T1 median (min-max) s | T2 median (min-max) s | T2 spread | flag |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for (app, set_name, label, build), members in sorted(groups.items()):
        t1 = [m['t1_searchable_s'] for m in members if m.get('t1_searchable_s') is not None]
        t2 = [m['t2_full_s'] for m in members if m.get('t2_full_s') is not None]
        med2 = statistics.median(t2) if t2 else None
        spread = (max(t2) - min(t2)) / med2 if t2 and med2 else None
        out.append(
            f'| {app} | {set_name} | {label} | {build} | {len(members)} ({", ".join(m["run_tag"] for m in members)}) | '
            f'{fmt(statistics.median(t1)) if t1 else "-"} ({fmt(min(t1)) if t1 else "-"}-{fmt(max(t1)) if t1 else "-"}) | '
            f'{fmt(med2)} ({fmt(min(t2)) if t2 else "-"}-{fmt(max(t2)) if t2 else "-"}) | '
            f'{fmt(None if spread is None else 100 * spread)} % | {"over 10 %" if spread and spread > SPREAD_FLAG else ""} |'
        )
    return out


def quality(runs: Path) -> list[str]:
    out = ['| file | measure | app | set | summary |', '|---|---|---|---|---|']
    for path in sorted(runs.glob('q_*.jsonl')):
        lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        for s in (x for x in lines if x.get('kind') == 'summary'):
            keep = {
                k: v
                for k, v in s.items()
                if k not in ('measure', 'kind', 'app', 'set', 'at', 'project')
            }
            out.append(
                f'| {path.name} | {s.get("measure")} | {s.get("app")} | {s.get("set")} | `{json.dumps(keep)}` |'
            )
    return out


def idle(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        '| app | run | window s | CPU cores mean | RSS GiB peak | GPU own MiB | GPU % mean |',
        '|---|---|---|---|---|---|---|',
    ]
    out.extend(
        f'| {r.get("app")} | {r.get("run_tag")} | {fmt(r.get("window_s"))} | {fmt(r.get("cpu_cores_mean"), 2)} | '
        f'{fmt(r.get("rss_stack_peak_gib"), 2)} | {fmt(r.get("gpu_mem_own_mib"))} | {fmt(r.get("gpu_util_mean_pct"))} |'
        for r in rows
        if r.get('measure') == 'T11'
    )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument('--report-dir', type=Path, default=os.environ.get(cmpkit.ENV_REPORT_DIR),
                        help=f'folder whose runs/ is read (default: ${cmpkit.ENV_REPORT_DIR})')  # fmt: skip
    parser.add_argument('--out', type=Path, help='default: <report>/runs/summary.md')
    args = parser.parse_args(argv)
    runs = cmpkit.location(args.report_dir, '--report-dir') / 'runs'
    rows = [json.loads(x) for x in (runs / 'rows.jsonl').read_text().splitlines() if x.strip()]
    text = '\n'.join([
        '# Immich vs OpenProcessor: summary (generated by summarize.py)', '',
        '## Cells (complete runs only; warm-ups, pre-checks, shakedowns, refused and invalid rows left out)', '',
        *cells(rows), '', '## Every run row', '', *speed_rows(rows), '', '## Quality probes', '', *quality(runs), '',
        '## Idle (T11)', '', *idle(rows), '',
    ])  # fmt: skip
    out = args.out or runs / 'summary.md'
    out.write_text(text)
    print(out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
