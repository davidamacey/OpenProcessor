"""leak_check.py: the pass bars on synthetic series, the docker-top parser and one cycle against a fake stack."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.bench import leak_check as lc


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


MIB = 1024 * 1024
API = ('api-py', 10)
WORKER = ('jobs-worker', 20)


def sample(cycle: int, **changes: Any) -> lc.Sample:
    base = lc.Sample(
        cycle=cycle,
        engine_pid=4242,
        engine_mib=3000,
        ledger_bytes=5000.0,
        pool_reserved_bytes=0.0,
        engine_rss_bytes=900.0 * MIB,
        video_slots_busy=0.0,
        processes={
            API: lc.Proc(400_000, 'uvicorn src.main:app'),
            WORKER: lc.Proc(300_000, 'celery worker'),
        },
        demand_loads={'det': 1.0},
    )
    return replace(base, **changes)


def flat(count: int = 6) -> list[lc.Sample]:
    return [sample(n) for n in range(1, count + 1)]


def test_a_flat_run_passes() -> None:
    assert lc.judge(flat()) == []


def test_the_warm_up_cycles_are_not_judged() -> None:
    run = flat()
    run[0] = sample(1, engine_mib=100, ledger_bytes=1.0, demand_loads={'det': 4.0})
    assert lc.judge(run) == []


def test_20_mib_a_cycle_fails_bar_1() -> None:
    failures = lc.judge([sample(n, engine_mib=3000 + 20 * n) for n in range(1, 9)])
    assert [f.split(':')[0] for f in failures] == ['bar 1', 'bar 1']
    assert '100 MiB' in failures[0]
    assert '20.0 MiB' in failures[1]


def test_a_ledger_one_byte_off_fails_bar_2() -> None:
    run = flat()
    run[4] = sample(5, ledger_bytes=5001.0)
    assert lc.judge(run) == [
        'bar 2: cycle 5 ledger_bytes 5001 differs from cycle 2 (5000) after unload'
    ]


def test_a_frame_pool_that_keeps_memory_fails_bar_2() -> None:
    run = flat()
    run[3] = sample(4, pool_reserved_bytes=4096.0)
    assert lc.judge(run) == ['bar 2: cycle 4 frame pool reserves 4096 bytes after the trim']


def test_engine_host_rss_growth_fails_bar_3() -> None:
    run = [sample(n, engine_rss_bytes=(900 + 17 * n) * MIB) for n in range(1, 7)]
    (failure,) = lc.judge(run)
    assert failure.startswith('bar 3: engine host RSS slope 17.0 MiB')


def test_one_worker_process_growing_fails_bar_4() -> None:
    run = flat()
    for i, s in enumerate(run):
        procs = dict(s.processes) | {WORKER: lc.Proc(300_000 + 9 * 1024 * i, 'celery worker')}
        run[i] = replace(s, processes=procs)
    (failure,) = lc.judge(run)
    assert failure.startswith('bar 4: jobs-worker pid 20 RSS slope 9.0 MiB')


def test_a_container_with_no_steady_process_fails_bar_4() -> None:
    run = [
        sample(
            n,
            processes={API: lc.Proc(1, 'uvicorn'), ('jobs-worker', 100 + n): lc.Proc(1, 'celery')},
        )
        for n in range(1, 6)
    ]
    assert lc.judge(run) == ['bar 4: jobs-worker has no process alive through cycles 3 to 5']


def test_a_recycle_is_reported_and_does_not_fail() -> None:
    run = flat()
    child = ('jobs-worker', 21)
    run[0] = replace(run[0], processes={**run[0].processes, child: lc.Proc(1, 'celery worker')})
    assert lc.recycles(run) == {'jobs-worker': 1}
    assert lc.judge(run) == []


def test_a_short_lived_tool_is_not_a_recycle() -> None:
    run = flat()
    run[0] = replace(
        run[0], processes={**run[0].processes, ('jobs-worker', 99): lc.Proc(1, 'exiftool -j')}
    )
    assert lc.recycles(run) == {}


def test_a_model_loaded_twice_in_a_cycle_fails_bar_5() -> None:
    run = flat()
    run[3] = sample(4, demand_loads={'det': 2.0})
    assert lc.judge(run) == ['bar 5: cycle 4 loaded det 2 times']


def test_a_busy_video_slot_or_a_missing_gauge_fails_bar_6() -> None:
    run = flat()
    run[0] = sample(1, video_slots_busy=1.0)
    run[5] = sample(6, video_slots_busy=None)
    assert lc.judge(run) == [
        'bar 6: cycle 1 has 1 busy video slot(s)',
        'bar 6: cycle 6 has no video_slots_busy gauge',
    ]


def test_an_engine_restart_fails() -> None:
    run = flat()
    run[5] = sample(6, engine_pid=5000)
    assert lc.judge(run)[0] == 'engine: the engine process changed during the run (restart)'


def test_docker_top_rows() -> None:
    text = 'PID                 RSS                 COMMAND\n12 2048 celery -A x worker\n'
    assert lc.parse_top(text) == {12: lc.Proc(2048, 'celery -A x worker')}


class FakeStack:
    """The API, the engine and docker as one cycle of the script sees them."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.loads = {'face': 0}
        self.loaded = False
        self.deleted: set[str] = set()
        self.ledger_step = 0
        self.ledger = 100
        self.failed_photos = 0

    def api(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith('/events'):
            done = 'event: job.state\ndata: {"job_id": "run-1", "target": null}\n\n'
            return httpx.Response(200, content=done.encode())
        self.calls.append(f'{request.method} {path}')
        if path == '/curation/projects':
            return httpx.Response(202, json={'project': {}, 'job_id': 'j'})
        slug = path.split('/')[3] if path.startswith('/curation/projects/') else ''
        if path == f'/curation/projects/{slug}':
            if request.method == 'DELETE':
                self.deleted.add(slug)
                return httpx.Response(202, json={'project': {}})
            if slug in self.deleted:
                return httpx.Response(404, json={})
            return httpx.Response(200, json={'status': 'active'})
        if '/ingest/bulk' in path or path.endswith('/processing'):
            return self.project_routes(path)
        if path == '/models/face/unload':
            self.loaded = False
        if path == '/models/face/load':
            self.load()
        return httpx.Response(200, json={})

    def project_routes(self, path: str) -> httpx.Response:
        if path.endswith('/processing'):
            return httpx.Response(200, json={'revision': 7})
        if path.endswith('/ingest/bulk'):
            self.load()
            self.ledger += self.ledger_step
            return httpx.Response(202, json={'run_id': 'run-1'})
        progress = {'discovered': 500, 'failed': self.failed_photos}
        return httpx.Response(200, json={'status': 'completed', 'progress': progress})

    def load(self) -> None:
        if not self.loaded:
            self.loaded = True
            self.loads['face'] += 1

    def metrics(self, _url: str) -> str:
        return (
            f'op_frame_engine_ledger_bytes{{kind="weights"}} {self.ledger}\n'
            'op_frame_engine_frame_pool_reserved_bytes 0\n'
            'op_frame_engine_video_slots_busy 0\n'
            'process_resident_memory_bytes 5000\n'
            f'op_frame_engine_model_loads_total{{model="face"}} {self.loads["face"]}\n'
        )

    def docker(self, cmd: Sequence[str]) -> str:
        if cmd[1] == 'ps':
            return 'api-py\tp-api-py-1\njobs-worker\tp-jobs-worker-1\nframe-engine\tp-fe-1\n'
        if cmd[1] == 'inspect':
            return '4242\n'
        return 'PID RSS COMMAND\n7 1000 celery worker\n'


def run_main(stack: FakeStack, out: Path, slept: list[float], *extra: str) -> int:
    return lc.main(
        [
            '--project-name', 'p', '--folder', '/data/source/coco', '--on-demand', 'face',
            '--metrics-url', 'http://e/metrics', '--api-base', 'http://127.0.0.1:4603',
            '--cycles', '4', '--out', str(out), *extra,
        ],
        transport=httpx.MockTransport(stack.api),
        run=stack.docker,
        read_metrics=stack.metrics,
        read_smi=lambda _gpu: '4242, 3000\n',
        sleep=slept.append,
    )  # fmt: skip


def test_the_cycles_drive_the_stack_and_report(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    stack = FakeStack()
    slept: list[float] = []
    out = tmp_path / 'report.json'
    photo = tmp_path / 'p.jpg'
    photo.write_bytes(b'jpeg')
    code = run_main(stack, out, slept, '--promoted', 'car__det', '--detect-photo', str(photo))
    assert code == 0, capsys.readouterr().err
    assert slept == [35.0] * 4
    report = json.loads(out.read_text(encoding='utf-8'))
    assert report['failures'] == []
    assert [s['demand_loads'] for s in report['samples']] == [{'face': 1.0}] * 4
    writes = [c for c in stack.calls if not c.startswith('GET')]
    slug = writes[1].split('/')[3]
    assert writes[:10] == [
        'POST /curation/projects',
        f'PUT /curation/projects/{slug}/processing',
        f'POST /curation/projects/{slug}/ingest/bulk',
        f'DELETE /curation/projects/{slug}',
        'POST /models/face/unload',
        'POST /models/face/load',
        'POST /search/text',
        'POST /detect',
        'POST /models/face/unload',
        'POST /models/car__det/unload',
    ]
    assert stack.deleted == {c.split('/')[3] for c in writes if c.startswith('DELETE')}


def test_a_bar_that_fails_exits_1_and_names_it(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    stack = FakeStack()
    stack.ledger_step = 1
    assert run_main(stack, tmp_path / 'r.json', []) == lc.EXIT_FAILED
    assert 'bar 2: cycle 3 ledger_bytes' in capsys.readouterr().err


def test_failed_photos_stop_the_run_and_delete_the_project(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    stack = FakeStack()
    stack.failed_photos = 3
    assert run_main(stack, tmp_path / 'r.json', []) == lc.EXIT_UNUSABLE
    assert '3 failed' in capsys.readouterr().err
    assert len(stack.deleted) == 1


def test_wait_reads_events_until_the_state_is_there() -> None:
    frames = (
        ': ping\n\n'
        'event: job.state\ndata: {"job_id": "other"}\n\n'
        'event: job.state\ndata: {"job_id": "run-1"}\n\n'
    )
    client = httpx.Client(
        base_url='http://a',
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=frames.encode())),
    )
    answers = iter([None, 'done'])
    relevant: list[str] = []

    def is_mine(_event: str, data: dict[str, Any]) -> bool:
        relevant.append(data['job_id'])
        return data['job_id'] == 'run-1'

    assert lc.wait_event(client, '/events', is_mine, lambda: next(answers), 30.0) == 'done'
    assert relevant == ['other', 'run-1']


def test_wait_fails_when_the_stream_ends_first() -> None:
    client = httpx.Client(
        base_url='http://a',
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=b'')),
    )
    with pytest.raises(lc.LeakCheckError, match='event stream ended'):
        lc.wait_event(client, '/events', lambda _e, _d: True, lambda: None, 30.0)
