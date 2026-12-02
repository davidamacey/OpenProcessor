"""The read rows of the final benchmark, through the product's public routes (chapter 6 run B1).

    reads.py routes  --api URL --project SLUG --label ROW --column 500k|5m --out-dir DIR
                     [--expect-rows N] [--runs 30] [--repetitions 3]
    reads.py findable --api URL --project SLUG --label ROW --probe-list FILE --out-dir DIR [--count 20]

``routes`` times, over HTTP, the budgeted reads of a library: the timeline's month counts
(``{L}/library/timeline/buckets``) and the first 200 tiles of the library's largest bucket
(``.../timeline/photos``: the busiest month, or the "No date" list when that is larger; one rule on
every install, so two installs time the same kind of list, and the record names it), a text
search with three filters, page 100 (``.../search``), the map cells with a library filter
(``{P}/map/cells``), the people list, and the events list. Each runs ``--runs`` times in each of
``--repetitions`` repetitions (three by default) after one warm-up call. The verdict of a row is the
worst repetition's 95th percentile against its budget; the bars are the constants of
``library_bench_budgets.py`` (chapter 4's budget bench, one copy) in the column ``--column``: ``500k``
for the 100,000 and 500,000 rows, ``5m`` for the replica at 1,000,000 and 5,000,000 rows. The events
list has no budget in chapter 4's table and no bar is added here: its row says "no bar". The times are the
client's wall time over loopback (the budgets are server times, so a pass here is a pass there; an
overrun here is checked against the server's own ``EXPLAIN`` file before it is called an overrun).
The load average is written beside each row. ``--expect-rows`` checks the library really holds that
many rows (within 1 %): the replica at 1,000,000 rows is 2 copies of a 500,000-photo base, the one
at 5,000,000 rows is 10 copies (``library_build_scale_replica.py --copies``).

``findable`` measures the time until a new photo can be found. For each path of ``--probe-list`` (one
path per line, as the API container sees it; public photos that are not in the library) it sends
``POST {P}/ingest/image`` and starts the clock when that answer arrives (the upload has ended and the
photo is stored), then asks until the timeline's ``timeline/locate`` finds the photo, and until the
search accepts it as an example photo (``search?example_image_id=``: answers 409 until its vector is
stored, 404 until it is in the library). It reports p50 and p95 of both times. Waits are bounded by
``--timeout`` and woken by the project's event stream. Output goes to
``<out-dir>/<label>/reads_*.json``. Exit 1 when a row is over its budget or failed, 2 on a usage or
API error. Runbook of the whole benchmark: ``report.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlencode


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / 'scripts' / 'validation'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ch4_live_api import ApiError, LiveApi  # sibling scripts, not packages
from ch4_load_library import project_row

from scripts.bench.baseline_report import percentile
from scripts.bench.library_bench_budgets import BUDGETS
from scripts.lib import api_auth


DEFAULT_API: Final = 'http://127.0.0.1:4603'
COLUMNS: Final = ('500k', '5m')
DEFAULT_RUNS: Final = 30
DEFAULT_REPETITIONS: Final = 3
TILES_PER_MONTH: Final = 200
SEARCH_PAGE: Final = 100
PEOPLE_PAGE: Final = 50
EVENTS_PAGE: Final = 100
MAP_ZOOM: Final = 8
SEARCH_TEXT: Final = 'a person'
ROWS_TOLERANCE: Final = 0.01
FINDABLE_TIMEOUT_S: Final = 120.0
FINDABLE_WAKE_S: Final = 0.5
EXIT_OVER: Final = 1
EXIT_USAGE: Final = 2
BAR_NAMES: Final = {
    'timeline_buckets': 'timeline_buckets',
    'timeline_photos': 'timeline_photos',
    'search': 'search',
    'map_cells': 'map_cells',
    'people': 'people',
    'events': None,
}


class ReadsError(RuntimeError):
    """A read row cannot be measured; the message says why."""


# ---- timing ----------------------------------------------------------------------------------


def time_route(
    fetch: Callable[[], Any], runs: int, clock: Callable[[], float] = time.perf_counter
) -> tuple[list[float], int]:
    """Milliseconds of ``runs`` calls of ``fetch`` and the number that failed (an API error)."""
    millis: list[float] = []
    errors = 0
    for _ in range(runs):
        began = clock()
        try:
            fetch()
        except ApiError:
            errors += 1
            continue
        millis.append((clock() - began) * 1000.0)
    return millis, errors


def row_result(
    name: str,
    path: str,
    bar_ms: float | None,
    repetitions: Sequence[tuple[list[float], int]],
    load_avg: float,
) -> dict[str, Any]:
    """A row from its repetitions: percentiles of each, the worst 95th percentile, the verdict."""
    reps = [
        {
            'p50_ms': percentile(ms, 50),
            'p95_ms': percentile(ms, 95),
            'p99_ms': percentile(ms, 99),
            'calls': len(ms) + errors,
            'errors': errors,
        }
        for ms, errors in repetitions
    ]
    errors = sum(r['errors'] for r in reps)
    worst = max(r['p95_ms'] for r in reps)
    if errors:
        verdict = f'failed, cause: {errors} calls answered an error'
    elif bar_ms is None:
        verdict = 'no bar'
    else:
        verdict = 'pass' if worst <= bar_ms else 'over budget'
    return {
        'row': name,
        'route': path,
        'bar_ms': bar_ms,
        'repetitions': reps,
        'worst_p95_ms': worst,
        'verdict': verdict,
        'load_avg': load_avg,
        'client_timed': True,
    }


def bar_for(name: str, column: str) -> float | None:
    """The budget of the row in chapter 4's table, in ms; None for a row the table has no bar for."""
    key = BAR_NAMES[name]
    if key is None:
        return None
    budget = next((b for b in BUDGETS if b.name == key), None)
    if budget is None:
        raise ReadsError(f'library_bench_budgets.py has no budget named {key!r}')
    return float(budget.budget(column))


# ---- what to ask -----------------------------------------------------------------------------


def discover(api: Any, prefix: str) -> dict[str, Any]:
    """The values the rows need, read from the library itself: its largest bucket and its date range."""
    buckets = api.get(f'{prefix}/library/timeline/buckets?granularity=month')
    listed = [b for b in buckets['buckets'] if b['count'] > 0]
    if not listed:
        raise ReadsError('the library has no photo: nothing to time')
    dated = [b for b in listed if b['first_taken_local'] is not None]
    # the largest bucket, the "No date" list included: picking a month whenever one exists timed a
    # month of 63 photos on one install against a list of 2,000 on an undated one
    busiest = max(listed, key=lambda b: b['count'])
    return {
        # ``total`` sums every bucket, the undated list's included
        'rows': int(buckets['total']),
        'month': busiest['key'],
        'month_count': int(busiest['count']),
        'taken_from': min(b['first_taken_local'] for b in dated) if dated else None,
        'taken_to': max(b['last_taken_local'] for b in dated) if dated else None,
    }


def row_paths(ctx: Mapping[str, Any], search_text: str, zoom: int) -> dict[str, str]:
    """The route and query of each row, as the frontend sends them."""
    query = {
        'q': search_text,
        'limit': SEARCH_PAGE,
        'taken_from': ctx['taken_from'],
        'taken_to': ctx['taken_to'],
        'has_location': 'true',
    }
    search = urlencode({k: v for k, v in query.items() if v is not None})
    return {
        'timeline_buckets': '/library/timeline/buckets?granularity=month',
        'timeline_photos': '/library/timeline/photos?'
        + urlencode({'bucket': ctx['month'], 'limit': TILES_PER_MONTH}),
        'search': f'/library/search?{search}',
        'map_cells': f'/library/map/cells?zoom={zoom}&has_location=true',
        'people': f'/library/people?limit={PEOPLE_PAGE}',
        'events': f'/library/events?limit={EVENTS_PAGE}',
    }


def check_rows(actual: int, expected: int | None) -> None:
    if expected is not None and abs(actual - expected) > expected * ROWS_TOLERANCE:
        raise ReadsError(f'the library holds {actual:,} rows, {expected:,} expected (within 1 %)')


def run_routes(args: argparse.Namespace) -> int:
    api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    row = project_row(api, args.project)
    if row is None:
        raise ReadsError(f'no project {args.project!r}')
    prefix = row['prefix']
    ctx = discover(api, prefix)
    check_rows(ctx['rows'], args.expect_rows)
    rows = []
    for name, path in row_paths(ctx, args.search_text, args.zoom).items():
        api.get(f'{prefix}{path}')  # warm-up: one call, not timed
        reps = [
            time_route(partial(api.get, f'{prefix}{path}'), args.runs)
            for _ in range(args.repetitions)
        ]
        rows.append(row_result(name, path, bar_for(name, args.column), reps, os.getloadavg()[0]))
    record = {
        'label': args.label,
        'kind': 'routes',
        'column': args.column,
        'library_rows': ctx['rows'],
        'timeline_bucket': {'key': ctx['month'], 'photos': ctx['month_count']},
        'runs': args.runs,
        'rows': rows,
    }
    write(args, 'routes', record)
    return EXIT_OVER if any(r['verdict'] not in ('pass', 'no bar') for r in rows) else 0


# ---- time until a photo is findable ----------------------------------------------------------


def first_seen(
    probes: Mapping[str, Callable[[], bool]],
    pause: Callable[[float], Any],
    clock: Callable[[], float],
    began: float,
    timeout_s: float,
) -> dict[str, float | None]:
    """Seconds from ``began`` to the first true answer of each probe; None for one that never was.

    All probes are asked together after each wake, so one slow route does not delay the reading of
    another. Ends when every probe has been seen or ``timeout_s`` has passed.
    """
    seen: dict[str, float | None] = dict.fromkeys(probes)
    while True:
        for key, probe in probes.items():
            if seen[key] is None and probe():
                seen[key] = clock() - began
        if all(v is not None for v in seen.values()) or clock() - began >= timeout_s:
            return seen
        pause(FINDABLE_WAKE_S)


def _answers_ok(api: Any, path: str) -> bool:
    try:
        api.get(path)
    except ApiError as exc:
        if exc.status in (404, 409):
            return False
        raise
    return True


def probe_one(
    api: Any,
    prefix: str,
    photo: str,
    pause: Callable[[float], Any],
    clock: Callable[[], float],
    timeout_s: float,
) -> dict[str, Any]:
    """Send one photo; seconds from the end of the send to its first appearance in each route."""
    answer = api.post(f'{prefix}/ingest/image', {'path': photo})
    began = clock()
    if answer['status'] == 'failed' or not answer.get('image_id'):
        return {'status': answer['status'], 'error': answer.get('error')}
    image_id = answer['image_id']
    probes = {
        'timeline_s': lambda: _answers_ok(
            api, f'{prefix}/library/timeline/locate?image_id={image_id}'
        ),
        'search_s': lambda: _answers_ok(
            api, f'{prefix}/library/search?example_image_id={image_id}&limit=1'
        ),
    }
    return {'status': answer['status'], **first_seen(probes, pause, clock, began, timeout_s)}


def run_findable(args: argparse.Namespace) -> int:
    api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    row = project_row(api, args.project)
    if row is None:
        raise ReadsError(f'no project {args.project!r}')
    prefix = row['prefix']
    photos = [ln.strip() for ln in Path(args.probe_list).read_text().splitlines() if ln.strip()]
    if len(photos) < args.count:
        raise ReadsError(f'{args.probe_list} lists {len(photos)} photos, {args.count} asked')

    def pause(wake_s: float) -> bool:
        return bool(api.wait_event(f'{prefix}/events', wake_s))

    probes = [
        probe_one(api, prefix, photo, pause, time.monotonic, args.timeout)
        for photo in photos[: args.count]
    ]
    record = summarize_findable(args.label, probes, os.getloadavg()[0])
    write(args, 'findable', record)
    return 0 if record['verdict'] == 'ok' else EXIT_OVER


def summarize_findable(
    label: str, probes: Sequence[Mapping[str, Any]], load_avg: float
) -> dict[str, Any]:
    """p50 and p95 of the seconds to appear in the timeline and in the search."""
    summary: dict[str, Any] = {'label': label, 'kind': 'findable', 'probes': list(probes)}
    bad = [
        p
        for p in probes
        if p.get('status') == 'failed' or p.get('timeline_s') is None or p.get('search_s') is None
    ]
    for key in ('timeline_s', 'search_s'):
        seen = [float(p[key]) for p in probes if p.get(key) is not None]
        summary[key.replace('_s', '')] = {
            'p50_s': percentile(seen, 50),
            'p95_s': percentile(seen, 95),
            'found': len(seen),
        }
    summary['photos'] = len(probes)
    summary['not_found'] = len(bad)
    summary['load_avg'] = load_avg
    summary['verdict'] = 'ok' if not bad else f'failed, cause: {len(bad)} photos not found in time'
    return summary


# ---- command line ----------------------------------------------------------------------------


def write(args: argparse.Namespace, kind: str, record: Mapping[str, Any]) -> None:
    folder = Path(args.out_dir) / args.label
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=2) + '\n'
    (folder / f'reads_{kind}.json').write_text(text)
    sys.stdout.write(text)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--api', default=os.environ.get('OP_API', DEFAULT_API))
    api_auth.add_api_key_argument(parser)
    sub = parser.add_subparsers(dest='command', required=True)
    routes = sub.add_parser('routes', help='time the budgeted library reads over HTTP')
    routes.add_argument('--project', required=True)
    routes.add_argument('--label', required=True)
    routes.add_argument('--out-dir', required=True)
    routes.add_argument('--column', choices=COLUMNS, required=True, help='which budget column')
    routes.add_argument('--expect-rows', type=int, default=None)
    routes.add_argument('--runs', type=int, default=DEFAULT_RUNS)
    routes.add_argument('--repetitions', type=int, default=DEFAULT_REPETITIONS)
    routes.add_argument('--search-text', default=SEARCH_TEXT)
    routes.add_argument('--zoom', type=int, default=MAP_ZOOM)
    findable = sub.add_parser('findable', help='time from upload end to findable in two routes')
    findable.add_argument('--project', required=True)
    findable.add_argument('--label', required=True)
    findable.add_argument('--out-dir', required=True)
    findable.add_argument('--probe-list', required=True, help='one photo path per line')
    findable.add_argument('--count', type=int, default=20)
    findable.add_argument('--timeout', type=float, default=FINDABLE_TIMEOUT_S)
    args = parser.parse_args(argv)
    if args.command == 'routes' and (args.runs < 1 or args.repetitions < 1):
        parser.error('--runs and --repetitions must be at least 1')
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_routes(args) if args.command == 'routes' else run_findable(args)
    except (ApiError, ReadsError, OSError) as exc:
        sys.stderr.write(f'reads: {exc}\n')
        return EXIT_USAGE


if __name__ == '__main__':
    sys.exit(main())
