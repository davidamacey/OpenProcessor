"""scripts/bench/engine_speed/fairness_row: the dry run of the script, the senders of the two apps against a
stand-in client, and the bars of the verdict against made-up row files."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.bench.engine_speed import fairness_row


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'bench' / 'engine_speed' / 'fairness_row.sh'


@pytest.fixture
def files(tmp_path: Path) -> Path:
    (tmp_path / 'lists').mkdir()
    (tmp_path / 'plans').mkdir()
    (tmp_path / 'lists' / 'coco_0.3mp.txt').write_text('/nowhere.jpg\n')
    (tmp_path / 'plans' / 'library_full.json').write_text('{}')
    return tmp_path


def dry_run(results: Path, *options: str, tools: Path) -> subprocess.CompletedProcess[str]:
    for name in ('docker', 'loadgen'):
        tool = tools / name
        tool.write_text(f'#!/bin/bash\necho ran >> "{tools}/{name}.log"\nexit 1\n')
        tool.chmod(0o755)
    path = f'{tools}:{os.environ["PATH"]}'
    env = {**os.environ, 'PATH': path, 'PYTHON': sys.executable}
    command = [str(SCRIPT), '--gpu', '0', '--loadgen', str(tools / 'loadgen'), '--dry-run']
    return subprocess.run(
        [*command, '--results', str(results), *options],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_the_dry_run_prints_the_rows_and_runs_nothing(files: Path) -> None:
    done = dry_run(files, tools=files)
    assert done.returncode == 0, done.stderr
    steps = done.stdout.splitlines()
    assert steps[0] == 'engine_up.sh up --gpu 0'
    assert steps[1].startswith('fairness_row.py alone ')
    runs = [line.split('--label ')[1].split()[0].rstrip(',') for line in steps[2:7]]
    assert runs == ['ingest#1', 'ingest+app#1', 'ingest+app#2', 'ingest#2', 'reverse']
    assert ['fairness_row.py app' in line for line in steps[2:6]] == [False, True, True, False]
    assert all('fairness_row.py person' in line for line in steps[2:7])
    assert '--timeout-s 60' in steps[6]
    assert '--in-flight 4' in steps[6]
    assert steps[-1] == 'engine_up.sh down'
    assert not list(files.glob('*.log')), 'a dry run ran a tool'


@pytest.mark.parametrize(
    ('missing', 'word'),
    [('lists/coco_0.3mp.txt', 'no photo list'), ('plans/library_full.json', 'no plan file')],
)
def test_a_missing_file_stops_the_row_by_name(files: Path, missing: str, word: str) -> None:
    (files / missing).unlink()
    done = dry_run(files, tools=files)
    assert done.returncode == 1
    assert word in done.stderr


def test_the_row_names_its_card(files: Path) -> None:
    done = subprocess.run(
        [str(SCRIPT), '--loadgen', 'x', '--results', str(files), '--dry-run'],
        env={key: value for key, value in os.environ.items() if key != 'BENCH_GPU'},
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 1
    assert '--gpu' in done.stderr


class FakeClient:
    """``AsyncVisionClient`` with an ``Analyze`` that counts, and fails from call ``fail_from`` on."""

    def __init__(self, fail_from: int = 10**9) -> None:
        self.calls = 0
        self.most_at_once = 0
        self.at_once = 0
        self.fail_from = fail_from
        self.stub = SimpleNamespace(Analyze=self.analyze)

    async def __aenter__(self) -> FakeClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def analyze(self, request: Any, timeout: float) -> None:
        assert request.image.content
        assert timeout == fairness_row.DEADLINE_S
        self.calls += 1
        number = self.calls
        self.at_once += 1
        self.most_at_once = max(self.most_at_once, self.at_once)
        await asyncio.sleep(0)
        self.at_once -= 1
        if number >= self.fail_from:
            msg = 'DEADLINE_EXCEEDED'
            raise RuntimeError(msg)


@pytest.fixture
def photos(tmp_path: Path) -> Path:
    (tmp_path / 'one.jpg').write_bytes(b'jpeg')
    listed = tmp_path / 'list.txt'
    listed.write_text(f'{tmp_path / "one.jpg"}\n')
    return listed


def send(monkeypatch: pytest.MonkeyPatch, client: FakeClient, *argv: str) -> int:
    monkeypatch.setattr(fairness_row, 'vision', lambda _url, _who: client)
    return fairness_row.main(['person', '--url', '127.0.0.1:1', *argv])


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_a_person_sends_the_count_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch, photos: Path, tmp_path: Path
) -> None:
    client, out = FakeClient(), tmp_path / 'person.jsonl'
    assert send(monkeypatch, client, '--list', str(photos), '--out', str(out), '--count', '7') == 0
    assert (client.calls, client.most_at_once) == (7, 1)
    assert [line['ok'] for line in lines(out)] == [True] * 7


def test_a_person_in_the_reverse_row_keeps_four_in_flight_until_the_stop_file(
    monkeypatch: pytest.MonkeyPatch, photos: Path, tmp_path: Path
) -> None:
    client, out, stop = FakeClient(), tmp_path / 'person.jsonl', tmp_path / 'stop'
    real = client.analyze

    async def analyze(request: Any, timeout: float) -> None:
        await real(request, timeout)
        if client.calls >= 20:
            stop.touch()

    client.stub.Analyze = analyze
    argv = ['--list', str(photos), '--out', str(out), '--in-flight', '4', '--stop-file', str(stop)]
    assert send(monkeypatch, client, *argv) == 0
    assert client.most_at_once == 4
    assert 20 <= len(lines(out)) <= 24


def test_a_failed_call_is_a_line_and_fails_the_sender(
    monkeypatch: pytest.MonkeyPatch, photos: Path, tmp_path: Path
) -> None:
    client, out = FakeClient(fail_from=3), tmp_path / 'person.jsonl'
    assert send(monkeypatch, client, '--list', str(photos), '--out', str(out), '--count', '4') == 1
    assert [line['ok'] for line in lines(out)] == [True, True, False, False]
    assert 'DEADLINE_EXCEEDED' in lines(out)[2]['error']


def test_the_percentile_is_the_nearest_rank() -> None:
    values = [float(v) for v in range(1, 101)]
    assert fairness_row.percentile(values[::-1], 0.95) == 95.0
    assert fairness_row.percentile([3.0], 0.95) == 3.0


class Run:
    """The files of one fairness row: the bar is 100 + 2 x 300 = 700 ms."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.count = 20
        self.alone = {
            'person_ms': [100.0] * 20,
            'bulk_photo_ms': [300.0] * 20,
            'detect_ms': [20.0] * 20,
            'tensor_ms': [10.0] * 20,
        }
        self.rows = {
            label: {'photos_per_s': 50.0, 'photos': 500, 'failed': 0}
            for label in ('ingest#1', 'ingest+app#1', 'reverse')
        }
        self.person = {label: [(1500, 400.0)] * 20 for label in self.rows}
        self.app = {'ingest+app#1': [(1500, 50.0)] * 30}

    def verdict(self) -> tuple[int, str]:
        (self.folder / 'alone.json').write_text(json.dumps(self.alone))
        window = {'window_start_unix_ms': 1000, 'window_end_unix_ms': 3000}
        (self.folder / 'rows.jsonl').write_text(
            ''.join(
                json.dumps({'label': label, **window, **row}) + '\n'
                for label, row in self.rows.items()
            )
        )
        argv = ['verdict', '--alone', str(self.folder / 'alone.json')]
        argv += ['--rows', str(self.folder / 'rows.jsonl'), '--count', str(self.count)]
        for flag, made in (('--person', self.person), ('--app', self.app)):
            for label, calls in made.items():
                path = self.folder / f'{flag}-{label}.jsonl'
                path.write_text(
                    ''.join(
                        json.dumps({'end_unix_ms': end, 'ms': ms, 'ok': ms >= 0, 'error': 'lost'})
                        + '\n'
                        for end, ms in calls
                    )
                )
                name = '--reverse' if label == 'reverse' and flag == '--person' else flag
                argv += [name, f'{label}={path}']
        argv += ['--out', str(self.folder / 'out')]
        code = fairness_row.main(argv)
        return code, (self.folder / 'out' / 'fairness_row.md').read_text()


@pytest.fixture
def run(tmp_path: Path) -> Run:
    return Run(tmp_path)


def test_a_row_inside_every_bar_is_met(run: Run) -> None:
    code, table = run.verdict()
    assert code == 0, table
    assert 'at most 700.0 ms' in table
    assert '| ingest+app#1 | 50.0 | 0 | 15.0 | 20 | 400.0 | 400.0 |' in table
    assert table.rstrip().endswith('Met.')


def test_a_person_waiting_over_the_bar_fails(run: Run) -> None:
    run.person['ingest+app#1'] = [(1500, 400.0)] * 18 + [(1500, 701.0)] * 2
    code, table = run.verdict()
    assert code == 1
    assert 'ingest+app#1: the person waits 701 ms at p95, over 700' in table


def test_the_reverse_row_has_no_wait_bar(run: Run) -> None:
    run.person['reverse'] = [(1500, 5000.0)] * 8
    assert run.verdict()[0] == 0


def test_a_row_is_judged_on_the_first_count_photos_inside_the_window(run: Run) -> None:
    run.person['ingest#1'] = [(999, 9000.0)] * 5 + [(1500, 400.0)] * 20 + [(2500, 9000.0)] * 5
    code, table = run.verdict()
    assert code == 0, table
    assert '| ingest#1 | 50.0 | 0 |  | 20 | 400.0 | 400.0 |' in table


def test_photos_of_the_person_outside_the_window_do_not_count(run: Run) -> None:
    run.person['ingest#1'] = [(1500, 400.0)] * 19 + [(3001, 400.0)]
    code, table = run.verdict()
    assert code == 1
    assert 'ingest#1: 19 of 20 photos of the person inside the window' in table


@pytest.mark.parametrize(
    ('label', 'change', 'why'),
    [
        ('reverse', {'failed': 1}, 'reverse: ingest 1 failed photos'),
        ('ingest#1', {'photos': 0}, 'ingest#1: ingest 0 failed photos, 0 answered'),
    ],
)
def test_a_failed_ingest_photo_fails_the_row(
    run: Run, label: str, change: dict[str, int], why: str
) -> None:
    run.rows[label].update(change)
    code, table = run.verdict()
    assert code == 1
    assert why in table


def test_a_failed_call_of_either_app_fails_the_row(run: Run) -> None:
    run.person['reverse'] = [(1500, 400.0), (1500, -1.0)]
    run.app['ingest+app#1'] = [(1500, -1.0)]
    code, table = run.verdict()
    assert code == 1
    assert 'reverse: 1 calls of the person failed: lost' in table
    assert 'ingest+app#1: 1 calls of the app failed' in table
    assert 'ingest+app#1: the app had no call inside the window' in table


def test_a_run_the_load_client_wrote_no_row_for_fails(run: Run) -> None:
    del run.rows['ingest#1']
    code, table = run.verdict()
    assert code == 1
    assert 'ingest#1: the load client wrote no row' in table
