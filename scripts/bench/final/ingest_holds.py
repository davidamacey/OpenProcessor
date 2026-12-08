"""Run one hold of a bulk ingest and record it; record the end of a row (final benchmark, run B1).

A long ingest is run in holds so that no hold keeps the host lock longer than 10 minutes. ``hold``
starts or resumes the source's ingest through the product's routes, lets it run for
``--hold-seconds`` (at most 540), cancels it, waits for it to stop and writes
``<out-dir>/<label>/hold_<NN>.json`` (the record ``stitch.py`` reads) and
``hold_<NN>.samples.jsonl`` (the sampler's time series). Starting the same source again resumes it:
files already stored are skipped, so the next hold goes on where the last stopped.

    ingest_holds.py hold --api http://127.0.0.1:4603 --project bench-100k \\
        --folder /data/source/coco_train2017_100k --label coco100k --out-dir DIR \\
        --stack-prefix op-bench --cards 1 --gpus 0

Exit codes of ``hold``: 0 the hold is recorded and the ingest has more to do; 20 the ingest ran to
its end inside this hold (the row is complete: run ``finish``); 1 the run failed or a hold
did not stop; 2 a usage or API error. The coordinator's loop repeats ``hold`` (each under the host
lock) while the exit code is 0.

What a hold records: photos newly stored (``progress.ingested``), byte copies (``duplicates``),
files already stored (``skipped``), failures, the seconds from the start request to the stopped
run, the busy cores of the watched services (``--cpu-services``, docker stats), peak card memory per
service (nvidia-smi compute apps mapped to containers through ``docker top``) and the load average.
A hold in which a process outside the stack used one of the chosen cards (``--gpus``) is marked
``discarded`` and must be run again; the photos it stored stay stored.

``finish`` records what only the end of the row can say: the library's photo count, the project's
jobs with their start and finish times (the vector-index build time is the job whose kind names
the index), the data folder's size (``--data-dir``, ``du -sb``) and the PostgreSQL database size
(``--pg-container``), and the bytes per photo. Everything goes to the API's public routes; nothing
reads or writes a database directly. Runbook of the whole benchmark: ``report.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / 'scripts' / 'validation'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from ch4_live_api import ApiError, LiveApi  # sibling scripts, not packages
from ch4_load_library import ensure_source, project_row

from scripts.bench.final.stitch import MAX_HOLD_S, mean_cores
from scripts.bench.footprint.sample import take_sample
from scripts.lib import api_auth


DEFAULT_API: Final = 'http://127.0.0.1:4603'
DEFAULT_HOLD_S: Final = MAX_HOLD_S
SAMPLE_S: Final = 15.0
EVENT_WAIT_S: Final = 10.0
CANCEL_WAIT_S: Final = 120.0
DONE: Final = frozenset({'completed', 'completed_with_errors', 'failed'})
STOPPED: Final = frozenset({'cancelled', 'interrupted'})
EXIT_MORE: Final = 0
EXIT_FAILED: Final = 1
EXIT_USAGE: Final = 2
EXIT_FINISHED: Final = 20
JOB_PAGE: Final = 200
JOB_PAGES: Final = 25
DU_TIMEOUT_S: Final = 3600
TOOL_TIMEOUT_S: Final = 60


class HoldError(RuntimeError):
    """A hold could not be run or recorded; the message says why."""


# ---- the hold itself -------------------------------------------------------------------------


def drive_hold(
    api: Any,
    prefix: str,
    source_id: str,
    hold_s: float,
    clock: Callable[[], float] = time.monotonic,
    cancel_wait_s: float = CANCEL_WAIT_S,
) -> dict[str, Any]:
    """Start (or resume) the source's ingest, cancel it after ``hold_s`` and wait until it stops.

    Returns the last read of the run, the seconds from the start request to that read, whether this
    hold cancelled the run, and the seconds before the first photo was handled (``lead_in_s``: the
    discovery and skipping of files already stored, which the seconds of the hold include).
    """
    if not 0 < hold_s <= MAX_HOLD_S:
        raise HoldError(f'--hold-seconds must be within 0..{MAX_HOLD_S:.0f}')
    t0 = clock()
    started = api.post(f'{prefix}/ingest/sources/{source_id}/run')
    run_id = started['run_id']
    cancelled_at: float | None = None
    lead_in: float | None = None
    while True:
        run = api.get(f'{prefix}/ingest/bulk/{run_id}')
        elapsed = clock() - t0
        progress = run['progress']
        if lead_in is None and any(progress.get(k) for k in ('ingested', 'failed', 'duplicates')):
            lead_in = elapsed
        if run['status'] in DONE or run['status'] in STOPPED:
            return {
                'run': run,
                'seconds': elapsed,
                'cancelled': cancelled_at is not None,
                'lead_in_s': lead_in,
            }
        if cancelled_at is None and elapsed >= hold_s:
            api.post(f'{prefix}/ingest/bulk/{run_id}/cancel')
            cancelled_at = elapsed
        elif cancelled_at is not None and elapsed - cancelled_at > cancel_wait_s:
            raise HoldError(f'run {run_id} did not stop {cancel_wait_s:.0f} s after the cancel')
        wait = hold_s - elapsed if cancelled_at is None else cancel_wait_s
        api.wait_event(f'{prefix}/events', max(0.5, min(EVENT_WAIT_S, wait)))


# ---- who uses the cards ----------------------------------------------------------------------


def parse_compute_apps(text: str) -> list[dict[str, Any]]:
    """Rows of ``nvidia-smi --query-compute-apps=pid,used_memory,gpu_uuid`` (csv, no header)."""
    apps = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(',')]
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            apps.append({'pid': int(parts[0]), 'mem_mib': int(parts[1]), 'uuid': parts[2]})
    return apps


def parse_gpu_index(text: str) -> dict[str, int]:
    """``index, uuid`` rows of ``nvidia-smi --query-gpu=index,uuid`` as uuid -> index."""
    out: dict[str, int] = {}
    for line in text.strip().splitlines():
        index, _, uuid = (p.strip() for p in line.partition(','))
        if index.isdigit() and uuid:
            out[uuid] = int(index)
    return out


def classify_apps(
    apps: Sequence[Mapping[str, Any]],
    uuid_index: Mapping[str, int],
    service_pids: Mapping[str, set[int]],
    gpus: Sequence[int],
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Card memory (MiB) per stack container on the chosen cards, and the processes that are not the
    stack's. A process whose card is not in ``gpus`` is ignored."""
    by_service: dict[str, int] = {}
    foreign: list[dict[str, Any]] = []
    for app in apps:
        card = uuid_index.get(str(app['uuid']))
        if card is None or card not in gpus:
            continue
        owner = next((name for name, pids in service_pids.items() if app['pid'] in pids), None)
        if owner is None:
            foreign.append({'pid': app['pid'], 'gpu': card, 'mem_mib': app['mem_mib']})
        else:
            by_service[owner] = by_service.get(owner, 0) + int(app['mem_mib'])
    return by_service, foreign


def _tool(argv: list[str]) -> str:
    try:
        return subprocess.run(  # nosec B603 B607  fixed argv, no shell
            argv, capture_output=True, text=True, timeout=TOOL_TIMEOUT_S, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ''


def stack_service_pids(prefix: str) -> dict[str, set[int]]:
    """Host process ids of every container whose name starts with ``prefix`` (``docker top``)."""
    pids: dict[str, set[int]] = {}
    for name in _tool(['docker', 'ps', '--format', '{{.Names}}']).split():
        if not name.startswith(prefix):
            continue
        rows = _tool(['docker', 'top', name, '-eo', 'pid']).splitlines()[1:]
        pids[name] = {int(r.strip()) for r in rows if r.strip().isdigit()}
    return pids


def gpu_use(prefix: str, gpus: Sequence[int]) -> dict[str, Any]:
    """One look at who holds memory on the chosen cards."""
    apps = parse_compute_apps(
        _tool(
            [
                'nvidia-smi',
                '--query-compute-apps=pid,used_memory,gpu_uuid',
                '--format=csv,noheader,nounits',
            ]
        )
    )
    uuids = parse_gpu_index(
        _tool(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'])
    )
    by_service, foreign = classify_apps(apps, uuids, stack_service_pids(prefix), gpus)
    return {'gpu_mem_by_service_mib': by_service, 'foreign': foreign}


# ---- the sampler -----------------------------------------------------------------------------


class HoldSampler(threading.Thread):
    """Samples the host, the cards and the stack's containers every ``every`` seconds while a hold
    runs: ``take_sample`` of ``scripts/bench/footprint/sample.py`` (NVML, /proc, cgroups) plus who
    uses the chosen cards."""

    def __init__(
        self, path: Path, prefix: str, gpus: Sequence[int], every: float = SAMPLE_S
    ) -> None:
        super().__init__(daemon=True)
        self.path, self.prefix, self.gpus, self.every = path, prefix, list(gpus), every
        self.samples: list[dict[str, Any]] = []
        self._halt = threading.Event()

    def run(self) -> None:
        previous = None
        with self.path.open('a') as out:
            while True:
                sample, previous = take_sample(self.prefix, previous)
                sample.update(gpu_use(self.prefix, self.gpus))
                self.samples.append(sample)
                out.write(json.dumps(sample) + '\n')
                out.flush()
                if self._halt.wait(self.every):
                    return

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=self.every + TOOL_TIMEOUT_S * 3)


def peak_gpu_by_service(samples: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Highest card memory (MiB) each container held in any sample."""
    peak: dict[str, int] = {}
    for sample in samples:
        for name, mib in (sample.get('gpu_mem_by_service_mib') or {}).items():
            peak[name] = max(peak.get(name, 0), int(mib))
    return peak


def foreign_users(samples: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[int, int], dict[str, Any]] = {}
    for sample in samples:
        for app in sample.get('foreign') or []:
            seen[(app['pid'], app['gpu'])] = dict(app)
    return list(seen.values())


# ---- the record ------------------------------------------------------------------------------


def library_count(api: Any, prefix: str) -> int | None:
    """Photos the library's timeline holds (dated and undated), or None when it cannot be read."""
    try:
        buckets = api.get(f'{prefix}/library/timeline/buckets?granularity=year')
    except ApiError:
        return None
    return int(buckets['total']) + int(buckets['undated_count'])


def build_record(
    *,
    index: int,
    label: str,
    driven: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    cpu_services: Sequence[str],
    cards: int,
    gpus_checked: bool,
    count_before: int | None,
    count_after: int | None,
    load_start: float,
    load_end: float,
    started_at: str,
) -> dict[str, Any]:
    run = driven['run']
    progress = run['progress']
    foreign = foreign_users(samples)
    photos = int(progress.get('ingested') or 0)
    delta = None if count_before is None or count_after is None else count_after - count_before
    return {
        'label': label,
        'index': index,
        'started_at': started_at,
        'run_id': run['run_id'],
        'status': run['status'],
        'finished': run['status'] in DONE,
        'seconds': driven['seconds'],
        'lead_in_s': driven['lead_in_s'],
        'photos': photos,
        'failed': int(progress.get('failed') or 0),
        'duplicates': int(progress.get('duplicates') or 0),
        'skipped': int(progress.get('skipped') or 0),
        'discovered': int(progress.get('discovered') or 0),
        'cards': cards,
        'cpu_services': list(cpu_services),
        'cpu_cores': mean_cores(samples, cpu_services),
        'gpu_peak_mib_by_service': peak_gpu_by_service(samples),
        'gpus_checked': gpus_checked,
        'foreign_gpu_users': foreign,
        'discarded': bool(foreign),
        'discard_reason': 'a process outside the stack used a chosen card' if foreign else '',
        'library_count_before': count_before,
        'library_count_after': count_after,
        'library_count_matches': None if delta is None else delta == photos,
        'load_avg': load_end,
        'load_avg_start': load_start,
        'samples': len(samples),
    }


def next_index(folder: Path) -> int:
    return 1 + max(
        (int(p.stem.split('_')[1]) for p in folder.glob('hold_[0-9][0-9].json')), default=0
    )


def run_hold_command(args: argparse.Namespace) -> int:
    api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    row = project_row(api, args.project)
    if row is None:
        raise HoldError(f'no project {args.project!r}')
    if row['status'] != 'active':
        raise HoldError(f'project {args.project!r} is {row["status"]!r}, not active')
    prefix = row['prefix']
    name = args.name or Path(args.folder).name
    source = ensure_source(api, prefix, name, args.folder, args.extensions)
    folder = Path(args.out_dir) / args.label
    folder.mkdir(parents=True, exist_ok=True)
    index = next_index(folder)
    sampler = HoldSampler(folder / f'hold_{index:02d}.samples.jsonl', args.stack_prefix, args.gpus)
    count_before = library_count(api, prefix)
    started_at = datetime.now().astimezone().isoformat(timespec='seconds')
    load_start = os.getloadavg()[0]
    sampler.start()
    try:
        driven = drive_hold(api, prefix, source['source_id'], args.hold_seconds)
    finally:
        sampler.stop()
    record = build_record(
        index=index,
        label=args.label,
        driven=driven,
        samples=sampler.samples,
        cpu_services=args.cpu_services,
        cards=args.cards,
        gpus_checked=bool(args.gpus),
        count_before=count_before,
        count_after=library_count(api, prefix),
        load_start=load_start,
        load_end=os.getloadavg()[0],
        started_at=started_at,
    )
    (folder / f'hold_{index:02d}.json').write_text(json.dumps(record, indent=2) + '\n')
    sys.stdout.write(json.dumps(record, indent=2) + '\n')
    if record['status'] == 'failed':
        return EXIT_FAILED
    return EXIT_FINISHED if record['finished'] else EXIT_MORE


# ---- the end of a row ------------------------------------------------------------------------


def job_rows(jobs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Kind, status and seconds from start to finish of each job (None while it has not finished)."""
    rows = []
    for job in jobs:
        began, ended = job.get('started_at'), job.get('finished_at')
        seconds = None
        if began and ended:
            seconds = (
                datetime.fromisoformat(ended) - datetime.fromisoformat(began)
            ).total_seconds()
        rows.append(
            {'id': job['id'], 'kind': job['kind'], 'status': job['status'], 'seconds': seconds}
        )
    return rows


def project_jobs(api: Any, prefix: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    cursor: str | None = None
    for _ in range(JOB_PAGES):
        page = api.get(f'{prefix}/jobs?limit={JOB_PAGE}' + (f'&cursor={cursor}' if cursor else ''))
        found += page['items']
        cursor = page.get('next_cursor')
        if not cursor:
            break
    return job_rows(found)


DATABASE_FOLDER: Final = 'postgres'
"""The install's database folder: readable by the PostgreSQL user only (the server refuses a data
folder others can read, https://www.postgresql.org/docs/18/creating-cluster.html), and measured
inside its container by ``database_bytes``, so the folder size leaves it out."""


def data_dir_bytes(path: Path) -> int:
    out = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        ['du', '-sb', f'--exclude=./{DATABASE_FOLDER}', '.'],
        capture_output=True,
        text=True,
        timeout=DU_TIMEOUT_S,
        check=True,
        cwd=path,
    ).stdout
    return int(out.split()[0])


def container_env(container: str, name: str) -> str:
    """One variable of the container's own environment (the install's PostgreSQL role and database)."""
    out = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        ['docker', 'exec', container, 'printenv', name],
        capture_output=True,
        text=True,
        timeout=TOOL_TIMEOUT_S,
        check=True,
    ).stdout
    return out.strip()


def database_bytes(container: str, user: str | None, database: str | None) -> int:
    user = user or container_env(container, 'POSTGRES_USER')
    database = database or container_env(container, 'POSTGRES_DB')
    out = subprocess.run(  # nosec B603 B607  fixed argv, no shell
        [
            'docker',
            'exec',
            container,
            'psql',
            '-U',
            user,
            '-d',
            database,
            '-Atc',
            'SELECT pg_database_size(current_database())',
        ],
        capture_output=True,
        text=True,
        timeout=TOOL_TIMEOUT_S,
        check=True,
    ).stdout
    return int(out.strip())


def bytes_per_photo(total_bytes: int | None, photos: int | None) -> float | None:
    return None if not total_bytes or not photos else total_bytes / photos


def run_finish_command(args: argparse.Namespace) -> int:
    api = LiveApi(args.api, headers=api_auth.headers_for(args.api, args))
    row = project_row(api, args.project)
    if row is None:
        raise HoldError(f'no project {args.project!r}')
    photos = library_count(api, row['prefix'])
    data = data_dir_bytes(Path(args.data_dir)) if args.data_dir else None
    db = database_bytes(args.pg_container, args.pg_user, args.pg_db) if args.pg_container else None
    record = {
        'label': args.label,
        'photos': photos,
        'jobs': project_jobs(api, row['prefix']),
        'data_dir_bytes': data,
        'data_dir_bytes_per_photo': bytes_per_photo(data, photos),
        'database_bytes': db,
        'database_bytes_per_photo': bytes_per_photo(db, photos),
    }
    folder = Path(args.out_dir) / args.label
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'finish.json').write_text(json.dumps(record, indent=2) + '\n')
    sys.stdout.write(json.dumps(record, indent=2) + '\n')
    return 0


# ---- command line ----------------------------------------------------------------------------


def _csv(text: str) -> list[str]:
    return [part for part in text.split(',') if part]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--api', default=os.environ.get('OP_API', DEFAULT_API))
    api_auth.add_api_key_argument(parser)
    sub = parser.add_subparsers(dest='command', required=True)
    hold = sub.add_parser('hold', help='run one hold of the ingest of a folder and record it')
    hold.add_argument('--project', required=True)
    hold.add_argument('--folder', required=True, help='a folder as the API container sees it')
    hold.add_argument('--name', help='the source name (default: the folder name)')
    hold.add_argument('--extensions', type=_csv, default=None)
    hold.add_argument('--label', required=True, help='the row: names the output folder')
    hold.add_argument('--out-dir', required=True)
    hold.add_argument('--hold-seconds', type=float, default=DEFAULT_HOLD_S)
    hold.add_argument('--stack-prefix', required=True, help='compose project name of the stack')
    hold.add_argument('--cards', type=int, default=1, help='cards the stack uses for this row')
    hold.add_argument(
        '--gpus',
        type=lambda t: [int(x) for x in _csv(t)],
        default=[],
        help='card indexes to watch for outside users, e.g. 0 or 0,2',
    )
    hold.add_argument(
        '--cpu-services',
        type=_csv,
        default=['api', 'cropwright'],
        help='container-name parts whose cores are counted (default api,cropwright)',
    )
    finish = sub.add_parser('finish', help='record the end of a row: jobs, sizes, photo count')
    finish.add_argument('--project', required=True)
    finish.add_argument('--label', required=True)
    finish.add_argument('--out-dir', required=True)
    finish.add_argument('--data-dir', help='the install data folder, sized with du -sb')
    finish.add_argument('--pg-container', help='the PostgreSQL container, for the database size')
    finish.add_argument('--pg-user', help='default: POSTGRES_USER of the container')
    finish.add_argument('--pg-db', help='default: POSTGRES_DB of the container')
    args = parser.parse_args(argv)
    if args.command == 'hold' and args.cards < 1:
        parser.error('--cards must be at least 1')
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == 'hold':
            return run_hold_command(args)
        return run_finish_command(args)
    except (ApiError, HoldError, OSError, subprocess.SubprocessError) as exc:
        sys.stderr.write(f'ingest_holds: {exc}\n')
        return EXIT_USAGE


if __name__ == '__main__':
    sys.exit(main())
