"""The video speed passes: the hold loop of `run_hold` over one pipeline (fake host, fake client values)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from scripts.bench.immich_compare import cmpkit
from scripts.research.bench3 import rules, run_hold, video_hold


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class FakeHost:
    """A quiet card: no throttle, a value per slot count, foreign processes where a pass number names them."""

    def __init__(self, foreign: dict[int, list[str]] | None = None) -> None:
        self.foreign = foreign or {}
        self.measured = 0
        self.warmups = 0
        self.commands: list[list[str]] = []

    def load1(self) -> float:
        return 1.0

    def counters(self) -> dict[str, int]:
        return dict.fromkeys(rules.COUNTERS, 0)

    def gpu_bus_id(self, index: int) -> str:
        return '00000000:01:00.0'

    def foreign_gpu_processes(self, bus_id: str) -> list[str]:
        return self.foreign.get(self.measured - 1, [])

    def container_device_problems(self, gpu_index: int) -> list[str]:
        raise AssertionError('the video passes do not run on the three-stack bed')

    def start_clock_sampler(self) -> None:
        pass

    def stop_clock_sampler(self) -> list[float]:
        return [1800.0]

    def monotonic(self) -> float:
        return float(self.measured)

    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> run_hold.RunResult:
        if warmup:
            self.warmups += 1
        else:
            self.measured += 1
            self.commands.append(argv)
        slots = argv[argv.index('--slots') + 1]
        row = {'value': 10.0 * int(slots), 'unit': video_hold.UNIT, 'raw': {'slots': int(slots)}}
        return run_hold.RunResult(0, json.dumps(row) + '\n')


def clips_file(tmp_path: Path) -> Path:
    clips = tmp_path / 'clips' / 'clips.json'
    clips.parent.mkdir()
    clips.write_text(json.dumps([{'path': '/bench-data/a.mp4', 'duration_s': 10.0}]))
    return clips


def hold(tmp_path: Path, host: FakeHost) -> tuple[int, Path]:
    out = tmp_path / 'artifacts_local' / 'video'
    plan = video_hold.build_plan(
        url='127.0.0.1:4719',
        clips=clips_file(tmp_path),
        slots=[1, 6, 16],
        python='py',
        gpu_index=2,
        bus_id=host.gpu_bus_id(2),
    )
    return video_hold.run_passes(host, plan, out, passes=3, hold_id='v1'), out


def test_every_slot_count_runs_one_warm_up_and_three_passes(tmp_path: Path) -> None:
    host = FakeHost()
    code, out = hold(tmp_path, host)
    assert code == 0
    assert host.warmups == 3
    assert [c[c.index('--slots') + 1] for c in host.commands] == ['1'] * 3 + ['6'] * 3 + ['16'] * 3
    summary = json.loads((out / 'video_summary_v1.json').read_text())
    rows = summary['rows']
    assert {r: rows[r]['stacks']['C']['median'] for r in rows} == {
        'video-1': 10.0,
        'video-6': 60.0,
        'video-16': 160.0,
    }
    assert len((out / 'rows.jsonl').read_text().splitlines()) == 9


def test_the_client_command_runs_the_committed_video_client(tmp_path: Path) -> None:
    host = FakeHost()
    hold(tmp_path, host)
    argv = host.commands[0]
    assert argv[:3] == ['py', '-m', 'scripts.research.bench3.clients.video']
    assert argv[argv.index('--url') + 1] == '127.0.0.1:4719'


def test_a_slot_count_without_valid_passes_fails_the_run(tmp_path: Path) -> None:
    """A process of another project on the card voids every pass: the run is red, never a number."""
    host = FakeHost(foreign={n: ['pid 1 (900 MiB)'] for n in range(9)})
    code, out = hold(tmp_path, host)
    assert code == 1
    summary = json.loads((out / 'video_summary_v1.json').read_text())
    assert summary['rows']['video-1']['stacks']['C']['void']


def test_the_engine_of_the_install_is_not_a_foreign_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cmpkit, 'run', lambda argv, **kw: '11, 900, 00000000:01:00.0\n22, 500, 00000000:01:00.0\n'
    )
    monkeypatch.setattr(cmpkit, 'project_container_ids', lambda project: [f'{project}-id'])
    monkeypatch.setattr(cmpkit, 'pid_container', lambda pid, ids: pid == '11' and ids == ['p-id'])
    host = video_hold.InstallHost(2, 'p')
    assert host.foreign_gpu_processes('00000000:01:00.0') == ['pid 22 (500 MiB)']
