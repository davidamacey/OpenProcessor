"""One footprint run: rest samples, a bulk ingest with probes during it, probes at idle, JSON and Markdown.

    .venv/bin/python scripts/bench/footprint/run.py --api http://127.0.0.1:4603 --project fp-small \\
        --folder /data/bench/coco50k --label small-12 --compose-project op-home-small \\
        --footprint small --card 12 --out-dir artifacts_local/footprint

Writes ``<out>/<label>.result.json`` (the metrics ``footprint/gate.py`` compares with
``footprint_bars.tsv``), ``<out>/<label>.footprint.md`` and, from ``scale_run.drive``, the sample series
``<out>/<label>.jsonl``. Latency probes run with the library ingested and the queues idle, and again
during the ingest; only the idle figures are bars. Plan: docs/design/deployment_profiles_plan.md
section 11.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
from pathlib import Path
from typing import Any, Final


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import scale_run
from scripts.bench.baseline_report import percentile
from scripts.bench.footprint import latency
from scripts.bench.footprint.sample import periodic_waits, take_sample
from scripts.curation._project_worker_utils import curation_api_prefix, scoped_url
from scripts.lib import api_auth


GIB: Final = 1024**3
REST_SAMPLES: Final = 10
SAMPLE_S: Final = 1.0
PROBES: Final = 30


def vram_peak_gib(samples: list[dict[str, Any]]) -> float:
    """Peak card memory of the stack's own processes. Where NVML gives no per-process figure (WSL2) the
    peak rise of the busiest card over the first sample is used instead."""
    per_process = [int(sum((s.get('vram_by_container_mib') or {}).values())) for s in samples]
    if any(per_process):
        return max(per_process) / 1024
    cards = [s['gpu_mem_mib'] for s in samples if s.get('gpu_mem_mib')]
    if not cards:
        return 0.0
    first = cards[0]
    rise = max(
        max(int(now) - int(then) for now, then in zip(c, first, strict=False)) for c in cards
    )
    return rise / 1024


def valkey_peak_pct(samples: list[dict[str, Any]]) -> float | None:
    """Peak ``used_memory`` as a percentage of ``maxmemory``; None when Valkey was not read or has no cap."""
    cap = max((int(s.get('valkey_maxmemory') or 0) for s in samples), default=0)
    used = max((int(s.get('valkey_used_memory') or 0) for s in samples), default=0)
    return 100.0 * used / cap if cap and used else None


def build_result(
    *,
    rest: list[dict[str, Any]],
    run: list[dict[str, Any]],
    summary: dict[str, Any],
    idle: dict[str, dict[str, float]],
    busy: dict[str, dict[str, float]],
    every_s: float,
) -> dict[str, Any]:
    """The metrics of one run, named as the ``metric`` column of ``footprint_bars.tsv``."""
    both = [*rest, *run]
    waits = periodic_waits([int(s.get('periodic_queue_len') or 0) for s in run], every_s)
    result: dict[str, Any] = {
        'always_on_containers': max((len(s['containers']) for s in both), default=0),
        'stack_rest_gib': max((s['stack_working_set_bytes'] for s in rest), default=0) / GIB,
        'stack_peak_gib': max((s['stack_working_set_bytes'] for s in run), default=0) / GIB,
        'vm_floor_min_mem_available_mib': min((s['mem_available_mib'] for s in both), default=0),
        'vram_peak_gib': vram_peak_gib(both),
        'library_photos': summary['total'],
        'photos_per_min': summary['images_per_s'] * 60.0,
        'failed_photos': summary['failed'],
        'periodic_wait_p95_s': percentile(waits, 95) if waits else 0.0,
        'valkey_peak_pct_of_max': valkey_peak_pct(both),
        'stack_rest_median_gib': statistics.median(
            [s['stack_working_set_bytes'] for s in rest] or [0]
        )
        / GIB,
    }
    for name, stats in idle.items():
        result[f'{name}_p95_ms'] = stats['p95_ms']
        result[f'{name}_failed'] = stats['failed']
    for name, stats in busy.items():
        result[f'{name}_busy_p95_ms'] = stats['p95_ms']
    return result


def render_markdown(label: str, result: dict[str, Any]) -> str:
    rows = [f'### {label}', '', '| Metric | Value |', '|---|---|']
    rows += [
        f'| {k} | {"not measured" if v is None else f"{v:.2f}" if isinstance(v, float) else v} |'
        for k, v in result.items()
    ]
    return '\n'.join(rows) + '\n'


def read_series(path: Path) -> list[dict[str, Any]]:
    """The ``sample`` rows of a ``scale_run`` series file."""
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return [r for r in rows if r.get('kind') == 'sample']


def read_summary(path: Path) -> dict[str, Any]:
    """The ``summary`` row ``scale_run.drive`` appends at the end of a series file."""
    rows = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return next(r for r in reversed(list(rows)) if r.get('kind') == 'summary')


def take_rest(project: str, count: int, every_s: float) -> list[dict[str, Any]]:
    """``count`` samples before the ingest, ``every_s`` apart."""
    out: list[dict[str, Any]] = []
    prev = None
    gap = threading.Event()
    for _ in range(count):
        sample, prev = take_sample(project, prev)
        out.append(sample)
        gap.wait(every_s)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    scale_run.add_arguments(p)
    p.set_defaults(stop_at=0.0, sample_s=SAMPLE_S)
    p.add_argument('--footprint', required=True, choices=('tiny', 'small', 'standard'))
    p.add_argument('--card', default='-', help='card budget of this row in GB (6, 8, 12) or -')
    p.add_argument('--probes', type=int, default=PROBES, help='GETs per route and probe pass')
    p.add_argument('--search-query', default='dog', help='the q= of the library search probe')
    args = p.parse_args(argv)
    headers = api_auth.headers_for(args.api, args)
    base = scoped_url(args.api.rstrip('/'), curation_api_prefix(), args.project, '')
    fetch = latency.make_fetch(headers)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rest = take_rest(args.compose_project, REST_SAMPLES, args.sample_s)
    busy: dict[str, dict[str, float]] = {}
    probe_done = threading.Event()

    def probe_busy() -> None:
        # Let the ingest start, then probe against the busy library; a library with no dated photo yet
        # has no bucket, so the thread waits for one.
        while not probe_done.wait(60.0):
            try:
                bucket = latency.busiest_bucket(
                    scale_run.call(
                        f'{base}/library/timeline/buckets?granularity=month', headers=headers
                    )
                )
            except (ValueError, OSError):
                continue
            busy.update(
                latency.probe(
                    latency.route_urls(base, bucket, args.search_query), fetch, args.probes
                )
            )
            return

    thread = threading.Thread(target=probe_busy, daemon=True)
    thread.start()
    code = scale_run.drive(args)
    probe_done.set()
    thread.join(timeout=600.0)

    buckets = scale_run.call(f'{base}/library/timeline/buckets?granularity=month', headers=headers)
    urls = latency.route_urls(base, latency.busiest_bucket(buckets), args.search_query)
    idle = latency.probe(urls, fetch, args.probes)
    series = out / f'{args.label}.jsonl'
    summary = read_summary(series)
    result = build_result(
        rest=rest,
        run=read_series(series),
        summary=summary,
        idle=idle,
        busy=busy,
        every_s=args.sample_s,
    )
    (out / f'{args.label}.result.json').write_text(json.dumps(result, indent=2) + '\n')
    md = render_markdown(args.label, result)
    (out / f'{args.label}.footprint.md').write_text(md)
    print(md)
    return code


if __name__ == '__main__':
    sys.exit(main())
