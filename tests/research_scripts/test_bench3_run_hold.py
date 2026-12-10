"""The hold driver: order, warm-up, rerun of void passes, evidence rows and the output directory (fake host)."""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest

from scripts.research.bench3 import paths, run_hold


if TYPE_CHECKING:
    from pathlib import Path


_QUIET = 'SW Power Cap : Not Active\nHW Slowdown : Not Active\n'
_HOT = 'SW Power Cap : Active\n'


class FakeHost:
    """Scripted host: a queue of loads, a value per stack, a log of commands, a clock that moves on sleep and run."""

    def __init__(
        self,
        values: dict[str, list[float]],
        loads: list[float] | None = None,
        hot_calls: set[int] | None = None,
    ) -> None:
        self.values = {k: list(v) for k, v in values.items()}
        self.loads = list(loads or [])
        self.hot_calls = hot_calls or set()
        self.log: list[list[str]] = []
        self.clock_calls = 0
        self.t = 0.0

    def load1(self) -> float:
        return self.loads.pop(0) if self.loads else 1.0

    def clocks(self) -> str:
        self.clock_calls += 1
        return _HOT if self.clock_calls in self.hot_calls else _QUIET

    def gpu_bus_id(self, index: int) -> str:
        return '00000000:01:00.0'

    def monotonic(self) -> float:
        return self.t

    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> tuple[int, str]:
        stack = argv[0]
        self.log.append([stack, 'warm' if warmup else argv[1]])
        self.t += 10.0
        if warmup:
            return 0, 'ignored'
        return 0, f'noise\n{json.dumps({"value": self.values[stack].pop(0), "unit": "images/s"})}\n'


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / 'artifacts_local' / 'bench3'


def _plan(kind: str = 'photo', stacks: str = 'ABC') -> run_hold.Plan:
    return run_hold.Plan(
        date='2026-12-12',
        gpu_index=0,
        gpu_bus_id='00000000:01:00.0',
        evidence={'driver': 'x'},
        rows=[
            run_hold.RowSpec(
                row_id='l1_pin2000',
                kind=kind,
                level='L1',
                set_name='coco_val2017_2000',
                set_sha256_list='ab' * 32,
                unit='images/s',
                warmup_s=30,
                timeout_s=600,
                commands={s: [s, 'go'] for s in stacks},
            )
        ],
    )


def _values(n: int = 4) -> dict[str, list[float]]:
    return {s: [100.0 + i for i in range(n + 1)] for s in 'ABC'}


def test_passes_run_in_a_b_c_c_b_a_order_twice(out: Path) -> None:
    host = FakeHost(_values())
    run_hold.run_plan(_plan(), host, out=out)
    measured = [c[0] for c in host.log if c[1] != 'warm']
    assert measured == list('ABCCBA') * 2


def test_each_stack_is_warmed_once_before_its_first_pass(out: Path) -> None:
    host = FakeHost(_values())
    run_hold.run_plan(_plan(), host, out=out)
    firsts = []
    seen: set[str] = set()
    for c in host.log:
        if c[0] not in seen:
            seen.add(c[0])
            firsts.append(c[1])
    assert firsts == ['warm', 'warm', 'warm']


def test_rows_are_written_with_evidence(out: Path) -> None:
    host = FakeHost(_values())
    run_hold.run_plan(_plan(), host, out=out)
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    assert len(rows) == 12
    first = rows[0]
    assert first['stack'] == 'A'
    assert first['pass_index'] == 0
    assert first['void'] is None
    assert first['command'] == ['A', 'go']
    assert first['set_sha256_list'] == 'ab' * 32
    assert first['load_start'] == 1.0
    assert 'clocks_before' in first
    assert first['unit'] == 'images/s'
    summary = json.loads((out / 'hold_summary.json').read_text())
    assert summary['evidence'] == {'driver': 'x'}
    assert summary['gpu_index'] == 0


def test_a_pass_above_load_eight_is_void_and_rerun(out: Path) -> None:
    # the first pass sees load 9 at its start: void, then the rerun is clean
    host = FakeHost(_values(), loads=[9.0, 9.0])
    run_hold.run_plan(_plan(), host, out=out)
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    voids = [r for r in rows if r['void']]
    assert len(voids) == 1
    assert voids[0]['void'].startswith('load')
    ok_a = [r for r in rows if r['stack'] == 'A' and not r['void']]
    assert len(ok_a) == 4


def test_a_throttled_pass_is_void(out: Path) -> None:
    host = FakeHost(_values(), hot_calls={2})  # the "after" clocks read of the first measured pass
    run_hold.run_plan(_plan(), host, out=out)
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    assert any(r['void'] and 'throttle' in r['void'] for r in rows)


def test_a_spread_above_ten_percent_voids_the_stack_in_the_summary(out: Path) -> None:
    vals = _values()
    vals['B'] = [100.0, 100.0, 140.0, 100.0, 100.0]
    host = FakeHost(vals)
    run_hold.run_plan(_plan(), host, out=out)
    summary = json.loads((out / 'hold_summary.json').read_text())
    row = summary['rows']['l1_pin2000']
    assert row['stacks']['B']['void'] is not None
    assert row['stacks']['A']['void'] is None
    assert len(row['stacks']['A']['values']) == 4


def test_a_command_that_fails_raises_and_names_the_stack(out: Path) -> None:
    host = FakeHost(_values())
    original = host.run

    def failing(argv: list[str], timeout_s: float, warmup: bool = False) -> tuple[int, str]:
        if argv[0] == 'C' and not warmup:
            return 3, ''
        return original(argv, timeout_s, warmup)

    host.run = failing  # type: ignore[method-assign]
    with pytest.raises(run_hold.PassFailedError, match='stack C'):
        run_hold.run_plan(_plan(), host, out=out)


def test_a_card_at_the_wrong_bus_id_stops_everything(out: Path) -> None:
    host = FakeHost(_values())
    host.gpu_bus_id = lambda index: '00000000:99:00.0'  # type: ignore[method-assign]
    with pytest.raises(run_hold.PassFailedError, match='bus id'):
        run_hold.run_plan(_plan(), host, out=out)
    assert host.log == []


def test_video_rows_mark_stack_b_private(out: Path) -> None:
    plan = _plan(kind='video', stacks='BC')
    host = FakeHost(_values())
    run_hold.run_plan(plan, host, out=out)
    rows = [json.loads(line) for line in (out / 'rows.jsonl').read_text().splitlines()]
    assert {r['stack']: r['private'] for r in rows} == {'B': True, 'C': False}
    assert [r['stack'] for r in rows] == list('BCCB') * 2


def test_plan_loader_rejects_an_unknown_stack(tmp_path: Path) -> None:
    f = tmp_path / 'plan.json'
    f.write_text(
        json.dumps(
            {
                'date': 'd',
                'gpu_index': 0,
                'gpu_bus_id': 'x',
                'rows': [
                    {
                        'row_id': 'r',
                        'kind': 'photo',
                        'level': 'L1',
                        'unit': 'u',
                        'commands': {'Z': ['x']},
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match='unknown stack'):
        run_hold.load_plan(f)


def test_default_out_is_in_the_main_checkout_even_from_a_worktree(tmp_path: Path) -> None:
    main = tmp_path / 'main'
    main.mkdir()
    env = {
        'GIT_AUTHOR_NAME': 't',
        'GIT_AUTHOR_EMAIL': 't@t',
        'GIT_COMMITTER_NAME': 't',
        'GIT_COMMITTER_EMAIL': 't@t',
        'PATH': '/usr/bin:/bin',
    }
    for cmd in (
        ['init', '-q'],
        ['commit', '-q', '--allow-empty', '-m', 'x'],
        ['worktree', 'add', '-q', str(tmp_path / 'wt')],
    ):
        subprocess.run(['git', '-C', str(main), *cmd], check=True, env=env)
    out = paths.default_out('2026-12-12', cwd=tmp_path / 'wt')
    assert out == main.resolve() / 'artifacts_local' / 'native_runtime' / 'bench3' / '2026-12-12'


def test_an_output_directory_outside_artifacts_local_is_refused(tmp_path: Path) -> None:
    with pytest.raises(paths.NotPrivatePathError):
        run_hold.run_plan(_plan(), FakeHost(_values()), out=tmp_path / 'docs')
