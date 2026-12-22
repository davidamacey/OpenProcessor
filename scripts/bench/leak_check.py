"""Bounded memory leak check of a running stack: repeat one cycle of work and judge the memory series.

    OP_API_KEY=... leak_check.py --project-name NAME --metrics-url http://127.0.0.1:4613/metrics \\
        --folder /data/source/coco500 --on-demand NAME,NAME [--cycles 8] [--promoted NAME \\
        --detect-photo PHOTO.jpg] [--gpu UUID_OR_INDEX] [--out REPORT.json]

One cycle: create a throwaway project, ingest the photos of ``--folder`` / ``--manifest`` (a path inside
the API container; 500 public COCO photos) with the ``full`` preset through the bulk ingest route, wait
for the run on the project's event stream, delete the project; unload and load every ``--on-demand``
model; one text search; one ``/detect`` on ``--promoted`` when given; unload the on-demand models again,
sleep past the engine's idle trim (35 s), sample. Every wait of a cycle ends within ``--cycle-timeout``.

A sample holds the engine's own MiB on the card and its gauges (``gpu_memory_budget.py``), its host RSS,
the demand-driven model loads (the explicit load of the model routes is not counted), and the RSS of every
process of ``api-py`` and each worker (``docker top``). Celery and uvicorn processes that went away between
two samples are reported as recycles: a recycle hides a leak.

Bars (cycles 1 and 2 are warm-up, except bar 6):
  1. engine card MiB, cycles 3 to N: range at most 64 MiB, least-squares slope at most 8 MiB a cycle;
  2. after the unload, ``ledger_bytes`` equals cycle 2's and the frame pool reserves 0 after the trim;
  3. engine host RSS slope at most 16 MiB a cycle;
  4. each API and worker process alive through cycles 3 to N: slope at most 8 MiB a cycle;
  5. each model is loaded on demand at most once a cycle;
  6. no video slot is busy at any sample.

Exit codes: 0 all bars pass; 1 a bar failed (named with its numbers); 2 the run could not be made.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
import subprocess
import sys
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import httpx


_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench import gpu_memory_budget as gmb
from scripts.lib import api_auth
from src.config.curation import CURATION_PREFIX


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

EXIT_FAILED: Final = 1
EXIT_UNUSABLE: Final = 2

WARMUP_CYCLES: Final = 2
MIN_CYCLES: Final = 4
MAX_CARD_RANGE_MIB: Final = 64
MAX_CARD_SLOPE_MIB: Final = 8.0
MAX_ENGINE_RSS_SLOPE_MIB: Final = 16.0
MAX_PROCESS_SLOPE_MIB: Final = 8.0
TRIM_WAIT_S: Final = 35.0

_MIB: Final = 1024 * 1024
_REQUEST_TIMEOUT_S: Final = 300.0
_PING_TIMEOUT_S: Final = 60.0
_DOCKER_TIMEOUT_S: Final = 30
_RUN_TERMINAL: Final = frozenset(
    {'completed', 'completed_with_errors', 'failed', 'cancelled', 'interrupted'}
)
_LONG_LIVED: Final = ('celery', 'uvicorn')
_LOADS: Final = 'op_frame_engine_model_loads_total'
_UNLOADS: Final = 'op_frame_engine_model_unloads_total'
_TRIMS: Final = 'op_frame_engine_frame_pool_trims_total'


class LeakCheckError(Exception):
    """The run cannot be made or finished: no verdict."""


@dataclass(frozen=True)
class Proc:
    rss_kib: int
    args: str


@dataclass(frozen=True)
class Sample:
    cycle: int
    engine_pid: int
    engine_mib: int
    ledger_bytes: float
    pool_reserved_bytes: float
    engine_rss_bytes: float
    video_slots_busy: float | None
    processes: dict[tuple[str, int], Proc]
    demand_loads: dict[str, float]
    loads: dict[str, float] | None = None
    unloads: dict[str, float] | None = None
    trims: float = 0.0
    gauges: dict[str, float] | None = None
    model_device_bytes: dict[str, float] | None = None


@dataclass(frozen=True)
class Stack:
    """The doors to the running stack; tests replace them."""

    client: httpx.Client
    run: Callable[[Sequence[str]], str]
    read_metrics: Callable[[str], str]
    read_smi: Callable[[str | None], str]
    sleep: Callable[[float], None]


def _slope(cycles: Sequence[int], values: Sequence[float]) -> float:
    return statistics.linear_regression(cycles, values).slope


def recycles(samples: Sequence[Sample]) -> dict[str, int]:
    """Celery and uvicorn processes that were gone at the next sample, by container."""
    gone: Counter[str] = Counter()
    for before, after in itertools.pairwise(samples):
        for key, proc in before.processes.items():
            if key not in after.processes and any(word in proc.args for word in _LONG_LIVED):
                gone[key[0]] += 1
    return dict(gone)


def _card_bar(steady: Sequence[Sample]) -> list[str]:
    cycles = [s.cycle for s in steady]
    mib = [s.engine_mib for s in steady]
    out = []
    if max(mib) - min(mib) > MAX_CARD_RANGE_MIB:
        out.append(
            f'bar 1: engine card memory ranges {max(mib) - min(mib)} MiB over cycles '
            f'{cycles[0]} to {cycles[-1]} (at most {MAX_CARD_RANGE_MIB}): {mib}'
        )
    slope = _slope(cycles, mib)
    if slope > MAX_CARD_SLOPE_MIB:
        out.append(
            f'bar 1: engine card memory slope {slope:.1f} MiB a cycle (at most {MAX_CARD_SLOPE_MIB})'
        )
    return out


def _unload_bar(steady: Sequence[Sample], reference: Sample) -> list[str]:
    out = []
    for s in steady:
        if s.ledger_bytes != reference.ledger_bytes:
            out.append(
                f'bar 2: cycle {s.cycle} ledger_bytes {s.ledger_bytes:.0f} differs from cycle '
                f'{reference.cycle} ({reference.ledger_bytes:.0f}) after unload'
            )
        if s.pool_reserved_bytes != 0:
            out.append(
                f'bar 2: cycle {s.cycle} frame pool reserves {s.pool_reserved_bytes:.0f} bytes '
                'after the trim'
            )
    return out


def _engine_rss_bar(steady: Sequence[Sample]) -> list[str]:
    slope = _slope([s.cycle for s in steady], [s.engine_rss_bytes / _MIB for s in steady])
    if slope <= MAX_ENGINE_RSS_SLOPE_MIB:
        return []
    return [
        f'bar 3: engine host RSS slope {slope:.1f} MiB a cycle (at most {MAX_ENGINE_RSS_SLOPE_MIB})'
    ]


def _process_bar(steady: Sequence[Sample]) -> list[str]:
    cycles = [s.cycle for s in steady]
    alive = set(steady[0].processes)
    for s in steady[1:]:
        alive &= set(s.processes)
    out = [
        f'bar 4: {name} has no process alive through cycles {cycles[0]} to {cycles[-1]}'
        for name in sorted({c for s in steady for c, _ in s.processes} - {c for c, _ in alive})
    ]
    for key in sorted(alive):
        slope = _slope(cycles, [s.processes[key].rss_kib / 1024 for s in steady])
        if slope > MAX_PROCESS_SLOPE_MIB:
            out.append(
                f'bar 4: {key[0]} pid {key[1]} RSS slope {slope:.1f} MiB a cycle (at most '
                f'{MAX_PROCESS_SLOPE_MIB}): {steady[-1].processes[key].args[:80]}'
            )
    return out


def _thrash_bar(steady: Sequence[Sample]) -> list[str]:
    return [
        f'bar 5: cycle {s.cycle} loaded {model} {count:.0f} times'
        for s in steady
        for model, count in sorted(s.demand_loads.items())
        if count > 1
    ]


def _video_bar(samples: Sequence[Sample]) -> list[str]:
    out = []
    for s in samples:
        if s.video_slots_busy is None:
            out.append(f'bar 6: cycle {s.cycle} has no video_slots_busy gauge')
        elif s.video_slots_busy:
            out.append(f'bar 6: cycle {s.cycle} has {s.video_slots_busy:.0f} busy video slot(s)')
    return out


def judge(samples: Sequence[Sample]) -> list[str]:
    """Every failed bar with its numbers; empty when the run passes."""
    if len(samples) < MIN_CYCLES:
        raise LeakCheckError(f'the bars need at least {MIN_CYCLES} cycles, got {len(samples)}')
    steady = samples[WARMUP_CYCLES:]
    restarted = len({s.engine_pid for s in samples}) > 1
    return [
        *(['engine: the engine process changed during the run (restart)'] if restarted else []),
        *_card_bar(steady),
        *_unload_bar(steady, samples[WARMUP_CYCLES - 1]),
        *_engine_rss_bar(steady),
        *_process_bar(steady),
        *_thrash_bar(steady),
        *_video_bar(samples),
    ]


def parse_top(text: str) -> dict[int, Proc]:
    """``docker top NAME -eo pid,rss,args``: a header line, then PID, RSS in KiB and the command."""
    rows = {}
    for line in text.splitlines()[1:]:
        if line.strip():
            pid, rss, args = line.split(None, 2)
            rows[int(pid)] = Proc(int(rss), args)
    return rows


def _containers(stack: Stack, project_name: str) -> tuple[list[tuple[str, str]], str]:
    """``(service, container)`` of api-py and every worker, and the frame engine's container."""
    listed = stack.run(
        [
            'docker',
            'ps',
            '--filter',
            f'label=com.docker.compose.project={project_name}',
            '--format',
            '{{.Label "com.docker.compose.service"}}\t{{.Names}}',
        ]
    )
    rows = [line.split('\t') for line in listed.splitlines() if line.strip()]
    watched = [(svc, name) for svc, name in rows if svc == 'api-py' or 'worker' in svc]
    engine = next((name for svc, name in rows if svc == 'frame-engine'), None)
    if engine is None or not any(svc == 'api-py' for svc, _ in watched):
        raise LeakCheckError(
            f'compose project {project_name} has no running api-py and frame-engine'
        )
    return watched, engine


def _by_model(samples: list[tuple[str, dict[str, str], float]], name: str) -> dict[str, float]:
    return {labels['model']: v for n, labels, v in samples if n == name and 'model' in labels}


def _delta(after: dict[str, float], before: dict[str, float]) -> dict[str, float]:
    return {m: v - before.get(m, 0.0) for m, v in after.items() if v != before.get(m, 0.0)}


def _counters(stack: Stack, url: str) -> list[tuple[str, dict[str, str], float]]:
    return gmb.parse_metrics(stack.read_metrics(url))


def take_sample(
    stack: Stack, args: argparse.Namespace, cycle: int, demand_loads: dict[str, float]
) -> Sample:
    watched, engine = _containers(stack, args.project_name)
    pid = int(stack.run(['docker', 'inspect', '-f', '{{.State.Pid}}', engine]).strip())
    metrics = _counters(stack, args.metrics_url)
    plain = {n: v for n, labels, v in metrics if not labels}
    try:
        row = gmb.build_row(metrics, gmb.parse_smi(stack.read_smi(args.gpu)), pid)
        pool = row['gauges']['op_frame_engine_frame_pool_reserved_bytes']
        rss = plain['process_resident_memory_bytes']
    except KeyError as e:
        raise LeakCheckError(f'the engine sample lacks {e.args[0]!r}') from e
    processes = {
        (service, p): proc
        for service, name in watched
        for p, proc in parse_top(stack.run(['docker', 'top', name, '-eo', 'pid,rss,args'])).items()
    }
    return Sample(
        cycle=cycle,
        engine_pid=pid,
        engine_mib=row['own_mib'],
        ledger_bytes=sum(row['ledger_bytes'].values()),
        pool_reserved_bytes=pool,
        engine_rss_bytes=rss,
        video_slots_busy=row['gauges'].get('op_frame_engine_video_slots_busy'),
        processes=processes,
        demand_loads=demand_loads,
        loads=_by_model(metrics, _LOADS),
        unloads=_by_model(metrics, _UNLOADS),
        trims=plain.get(_TRIMS, 0.0),
        gauges=row['gauges'],
        model_device_bytes=row['model_device_bytes'],
    )


def _call(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    reply = client.request(method, path, **kwargs)
    if reply.is_error:
        raise LeakCheckError(f'{method} {path}: {reply.status_code} {reply.text[:300]}')
    return reply.json() if reply.content else None


def _events(lines: Iterator[str], deadline: float) -> Iterator[tuple[str, dict[str, Any]]]:
    """``(event, data)`` of a server-sent event stream; the server's pings keep the deadline checked."""
    event = 'message'
    for line in lines:
        if time.monotonic() > deadline:
            raise LeakCheckError('the wait on the event stream passed --cycle-timeout')
        if line.startswith('event:'):
            event = line[6:].strip()
        elif line.startswith('data:'):
            yield event, json.loads(line[5:])
            event = 'message'


def wait_event[T](
    client: httpx.Client,
    path: str,
    relevant: Callable[[str, dict[str, Any]], bool],
    check: Callable[[], T | None],
    timeout: float,
) -> T:
    """The first non-``None`` answer of ``check``, asked once the stream of ``path`` is open and again at
    every relevant event (so an event sent before the stream opened is not missed)."""
    deadline = time.monotonic() + timeout
    while True:
        left = max(deadline - time.monotonic(), 1.0)
        timeouts = httpx.Timeout(_PING_TIMEOUT_S, read=min(left, _PING_TIMEOUT_S))
        with client.stream('GET', path, timeout=timeouts) as reply:
            reply.raise_for_status()
            done = check()
            if done is not None:
                return done
            for event, data in _events(reply.iter_lines(), deadline):
                if event in ('reconnect', 'reset') or relevant(event, data):
                    done = check()
                    if done is not None:
                        return done
                if event == 'reconnect':
                    break
            else:
                raise LeakCheckError(f'the event stream ended before the wait did: {path}')


def _project_gone(client: httpx.Client, path: str) -> bool | None:
    reply = client.get(path)
    if reply.status_code == httpx.codes.NOT_FOUND:
        return True
    if reply.is_error or reply.json()['status'] == 'failed':
        raise LeakCheckError(f'the delete of {path} failed: {reply.text[:300]}')
    return None


def _delete_project(stack: Stack, slug: str, left: float) -> None:
    path = f'{CURATION_PREFIX}/projects/{slug}'
    _call(stack.client, 'DELETE', path, params={'confirm': slug, 'force': 'true'})
    wait_event(
        stack.client,
        f'{CURATION_PREFIX}/events',
        lambda _event, data: data.get('target') == slug,
        lambda: _project_gone(stack.client, path),
        left,
    )


def _ingest(stack: Stack, args: argparse.Namespace, slug: str, deadline: float) -> None:
    project = f'{CURATION_PREFIX}/projects/{slug}'

    def status() -> bool | None:
        state = _call(stack.client, 'GET', project)['status']
        if state == 'failed':
            raise LeakCheckError(f'the create of project {slug} failed')
        return True if state == 'active' else None

    wait_event(
        stack.client,
        f'{CURATION_PREFIX}/events',
        lambda _event, data: data.get('target') == slug,
        status,
        deadline - time.monotonic(),
    )
    revision = _call(stack.client, 'GET', f'{project}/processing')['revision']
    choice = {'preset': 'full', 'expected_revision': revision}
    _call(stack.client, 'PUT', f'{project}/processing', json=choice)
    source = {'folder': args.folder} if args.folder else {'manifest': args.manifest}
    started = _call(
        stack.client, 'POST', f'{project}/ingest/bulk', json={**source, 'source': 'leak_check'}
    )
    run_id = started['run_id']

    def ended() -> dict[str, Any] | None:
        run = _call(stack.client, 'GET', f'{project}/ingest/bulk/{run_id}')
        return run if run['status'] in _RUN_TERMINAL else None

    run = wait_event(
        stack.client,
        f'{project}/events',
        lambda event, data: event == 'job.state' and data.get('job_id') == run_id,
        ended,
        deadline - time.monotonic(),
    )
    progress = run['progress']
    if run['status'] != 'completed' or progress['failed'] or progress['discovered'] != args.photos:
        raise LeakCheckError(
            f'the ingest ended {run["status"]}: {progress["discovered"]} discovered (expected '
            f'{args.photos}), {progress["failed"]} failed'
        )


def _throwaway_project(stack: Stack, args: argparse.Namespace, cycle: int, deadline: float) -> None:
    slug = f'leakck-{uuid.uuid4().hex[:8]}-{cycle}'
    body = {'slug': slug, 'display_name': slug, 'kind': args.kind}
    _call(stack.client, 'POST', f'{CURATION_PREFIX}/projects', json=body)
    try:
        _ingest(stack, args, slug, deadline)
    except BaseException:
        try:
            _delete_project(stack, slug, args.cycle_timeout)
        except (LeakCheckError, httpx.HTTPError) as e:
            print(f'project {slug} is left behind: {e}', file=sys.stderr)
        raise
    _delete_project(stack, slug, deadline - time.monotonic())


def _unload(stack: Stack, model: str) -> None:
    _call(stack.client, 'POST', f'/models/{model}/unload', params={'force': 'true'})


def run_cycle(stack: Stack, args: argparse.Namespace, cycle: int) -> Sample:
    deadline = time.monotonic() + args.cycle_timeout
    start = _by_model(_counters(stack, args.metrics_url), _LOADS)
    _throwaway_project(stack, args, cycle, deadline)
    ingested = _by_model(_counters(stack, args.metrics_url), _LOADS)
    for model in args.on_demand:
        _unload(stack, model)
        _call(stack.client, 'POST', f'/models/{model}/load')
    toggled = _by_model(_counters(stack, args.metrics_url), _LOADS)
    # use_cache=false: a cached answer would not touch the text encoder after the first cycle
    query = {'text': 'a dog on a beach', 'top_k': 5, 'use_cache': 'false'}
    _call(stack.client, 'POST', '/search/text', params=query)
    if args.promoted:
        photo = args.detect_photo.read_bytes()
        _call(
            stack.client,
            'POST',
            '/detect',
            params={'model_name': args.promoted},
            files={'image': (args.detect_photo.name, photo, 'image/jpeg')},
        )
    used = _by_model(_counters(stack, args.metrics_url), _LOADS)
    for model in [*args.on_demand, *([args.promoted] if args.promoted else [])]:
        _unload(stack, model)
    stack.sleep(TRIM_WAIT_S)
    demand = Counter(_delta(ingested, start))
    demand.update(_delta(used, toggled))
    return take_sample(stack, args, cycle, dict(demand))


def _report(samples: Sequence[Sample], failures: list[str]) -> dict[str, Any]:
    rows = []
    for s in samples:
        row = asdict(s)
        row['processes'] = [
            {'container': c, 'pid': p, 'rss_kib': proc.rss_kib, 'args': proc.args}
            for (c, p), proc in sorted(s.processes.items())
        ]
        rows.append(row)
    return {'failures': failures, 'recycles': recycles(samples), 'samples': rows}


def _names(text: str) -> list[str]:
    names = [n.strip() for n in text.split(',') if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError('name at least one model')
    return names


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument('--project-name', required=True, help='compose project name of the stack')
    p.add_argument(
        '--api-base', default='http://localhost:4603', help='the API (no trailing slash)'
    )
    p.add_argument('--metrics-url', required=True, help="the frame engine's /metrics URL")
    p.add_argument('--gpu', help='nvidia-smi --id value (index or UUID) of the engine card')
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument('--folder', help='photo folder inside the API container')
    what.add_argument('--manifest', help='photo list inside the API container')
    p.add_argument('--photos', type=int, default=500, help='photos the source holds (default 500)')
    p.add_argument('--kind', choices=('workspace', 'library'), default='workspace')
    p.add_argument(
        '--on-demand', type=_names, required=True, help='comma list of the on-demand models'
    )
    p.add_argument('--promoted', help='served name of a promoted detector for one /detect')
    p.add_argument('--detect-photo', type=Path, help='the photo --promoted detects (a local file)')
    p.add_argument('--cycles', type=int, default=8, help=f'at least {MIN_CYCLES} (default 8)')
    p.add_argument('--cycle-timeout', type=float, default=1800.0, help='seconds (default 1800)')
    p.add_argument('--out', type=Path, help='write the report (samples, recycles, failures) here')
    api_auth.add_api_key_argument(p)
    return p


def _docker(cmd: Sequence[str]) -> str:
    return subprocess.run(  # nosec B603  argv list built here, no shell
        list(cmd), check=True, capture_output=True, text=True, timeout=_DOCKER_TIMEOUT_S
    ).stdout


def main(
    argv: Sequence[str] | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
    run: Callable[[Sequence[str]], str] = _docker,
    read_metrics: Callable[[str], str] = gmb._read_metrics,
    read_smi: Callable[[str | None], str] = gmb._read_smi,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.cycles < MIN_CYCLES:
        parser.error(f'--cycles must be at least {MIN_CYCLES}')
    if args.promoted and not args.detect_photo:
        parser.error('--promoted needs --detect-photo')
    samples: list[Sample] = []
    try:
        headers = api_auth.headers_for(args.api_base, args)
        with httpx.Client(
            base_url=args.api_base,
            headers=headers,
            timeout=_REQUEST_TIMEOUT_S,
            transport=transport,
        ) as client:
            stack = Stack(client, run, read_metrics, read_smi, sleep)
            for cycle in range(1, args.cycles + 1):
                samples.append(run_cycle(stack, args, cycle))
                last = samples[-1]
                print(
                    f'cycle {cycle}/{args.cycles}: engine {last.engine_mib} MiB, ledger '
                    f'{last.ledger_bytes:.0f} B, engine RSS {last.engine_rss_bytes / _MIB:.0f} MiB',
                    flush=True,
                )
        failures = judge(samples)
    except (LeakCheckError, OSError, ValueError, subprocess.SubprocessError, httpx.HTTPError) as e:
        print(f'leak check could not run: {e}', file=sys.stderr)
        if args.out and samples:
            args.out.write_text(json.dumps(_report(samples, []) | {'error': str(e)}, indent=2))
        return EXIT_UNUSABLE
    if args.out:
        args.out.write_text(json.dumps(_report(samples, failures), indent=2), encoding='utf-8')
    print(f'process recycles in the window: {recycles(samples) or "none"}')
    for failure in failures:
        print(f'FAIL {failure}', file=sys.stderr)
    return EXIT_FAILED if failures else 0


if __name__ == '__main__':
    sys.exit(main())
