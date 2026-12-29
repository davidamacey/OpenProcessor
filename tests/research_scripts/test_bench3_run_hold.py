"""The hold driver: plan schema, order, warm-up, counter-delta throttling, evidence, summaries (fake host)."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from scripts.research.bench3 import paths, rules, run_hold


if TYPE_CHECKING:
    from pathlib import Path


US = 1_000_000
EVIDENCE = {
    'gpu_name': 'RTX A6000',
    'driver': '620.70',
    'cuda': '13.5',
    'image_digests': {'A': 'x'},
    'commits': {'C': 'abc'},
    'models_manifest_sha256': {'A': 'y'},
    'tuning': {'workers': 16},
}


class FakeHost:
    """Scripted host: loads, throttle counters that move per pass, a value per stack, a clock that moves on run."""

    def __init__(
        self,
        values: dict[str, list[float]],
        loads: list[float] | None = None,
        thermal_us: dict[int, int] | None = None,
        foreign: dict[int, list[str]] | None = None,
        unit: str = 'images/s',
    ) -> None:
        self.values = {k: list(v) for k, v in values.items()}
        self.loads = list(loads or [])
        self.thermal_us = thermal_us or {}
        self.foreign = foreign or {}
        self.unit = unit
        self.log: list[list[str]] = []
        self.t = 0.0
        self.measured = 0
        self.counter_state = dict.fromkeys(rules.COUNTERS, 0)
        self.device_problems: list[str] = []

    def load1(self) -> float:
        return self.loads.pop(0) if self.loads else 1.0

    def counters(self) -> dict[str, int]:
        return dict(self.counter_state)

    def gpu_bus_id(self, index: int) -> str:
        return '00000000:01:00.0'

    def foreign_gpu_processes(self, bus_id: str) -> list[str]:
        return self.foreign.get(self.measured - 1, [])

    def container_device_problems(self, gpu_index: int) -> list[str]:
        return self.device_problems

    def start_clock_sampler(self) -> None:
        pass

    def stop_clock_sampler(self) -> list[float]:
        return [1700.0, 1800.0]

    def monotonic(self) -> float:
        return self.t

    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> run_hold.RunResult:
        stack = 'ABC'[
            int(argv[2].split(':')[1]) // 100 - 67
        ]  # the endpoint's port block names the stack
        self.log.append([stack, 'warm' if warmup else argv[1]])
        self.t += 10.0
        if warmup:
            return run_hold.RunResult(0, 'ignored')
        index = self.measured
        self.measured += 1
        self.counter_state['sw_power_cap'] += 4 * US  # the power cap is held 40 % of every pass
        self.counter_state['hw_thermal_slowdown'] += self.thermal_us.get(index, 0)
        row = {'value': self.values[stack].pop(0), 'unit': self.unit, 'raw': {'photos': 2000}}
        return run_hold.RunResult(0, f'noise\n{json.dumps(row)}\n', 'a warning')


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / 'artifacts_local' / 'bench3'


def _row_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'row_id': 'l1_pin2000',
        'kind': 'photo',
        'level': 'L1',
        'unit': 'images/s',
        'set_name': 'coco_val2017_2000',
        'set_sha256_list': 'ab' * 32,
        'precision': {'A': 'fp16', 'B': 'fp16', 'C': 'fp16'},
        'in_flight': 8,
        'batch': 8,
        'warmup_s': 30,
        'pass_s': 20,
        'timeout_s': 600,
        'commands': {
            s: ['client', 'go', f'127.0.0.1:{6700 + 100 * i}'] for i, s in enumerate('ABC')
        },
    }
    return {**base, **kw}


def _plan_dict(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'date': '2026-12-12',
        'gpu_index': 0,
        'gpu_bus_id': '00000000:01:00.0',
        'evidence': dict(EVIDENCE),
        'rows': [_row_dict()],
    }
    return {**base, **kw}


def _plan(tmp_path: Path, **kw: Any) -> run_hold.Plan:
    f = tmp_path / 'plan.json'
    f.write_text(json.dumps(_plan_dict(**kw)))
    return run_hold.load_plan(f)


def _values(n: int = 6) -> dict[str, list[float]]:
    return {s: [100.0 + i for i in range(n + 3)] for s in 'ABC'}


def _run(plan: run_hold.Plan, host: FakeHost, out: Path, **kw: Any) -> dict[str, Any]:
    return run_hold.run_plan(plan, host, out, hold_id=kw.pop('hold_id', 'h1'), **kw)


def _records(out: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (out / 'rows.jsonl').read_text().splitlines()]


def test_passes_run_in_a_b_c_c_b_a_order_repeats_times(tmp_path: Path, out: Path) -> None:
    host = FakeHost(_values())
    _run(_plan(tmp_path), host, out, repeats=2)
    assert [c[0] for c in host.log if c[1] != 'warm'] == list('ABCCBA') * 2


def test_the_default_is_three_blocks_so_a_ci_has_something_to_stand_on(
    tmp_path: Path, out: Path
) -> None:
    host = FakeHost(_values(12))
    summary = _run(_plan(tmp_path), host, out)
    assert summary['repeats'] == 3
    assert len(summary['rows']['l1_pin2000']['stacks']['A']['passes']) == 6


def test_each_stack_is_warmed_once_before_its_first_pass(tmp_path: Path, out: Path) -> None:
    host = FakeHost(_values())
    _run(_plan(tmp_path), host, out, repeats=1)
    seen: set[str] = set()
    firsts = []
    for c in host.log:
        if c[0] not in seen:
            seen.add(c[0])
            firsts.append(c[1])
    assert firsts == ['warm', 'warm', 'warm']


def test_a_record_keeps_the_whole_client_row_and_the_stderr(tmp_path: Path, out: Path) -> None:
    _run(_plan(tmp_path), FakeHost(_values()), out, repeats=1)
    first = _records(out)[0]
    assert first['raw'] == {'photos': 2000}
    assert first['stderr_tail'] == 'a warning'
    assert first['hold_id'] == 'h1'
    assert first['mean_sm_clock_mhz'] == 1750.0
    assert first['throttle_fractions']['sw_power_cap'] == pytest.approx(0.4)
    assert first['precision'] == 'fp16'
    assert first['in_flight'] == 8
    assert first['void'] is None


def test_the_power_cap_at_forty_percent_does_not_void_a_pass(tmp_path: Path, out: Path) -> None:
    summary = _run(_plan(tmp_path), FakeHost(_values()), out, repeats=1)
    assert summary['rows']['l1_pin2000']['stacks']['A']['void'] is None
    assert all(r['void'] is None for r in _records(out))


def test_thermal_slowdown_during_a_pass_voids_it_and_the_pass_is_rerun(
    tmp_path: Path, out: Path
) -> None:
    host = FakeHost(_values(), thermal_us={0: 3 * US})  # 3 s of 10 s
    _run(_plan(tmp_path), host, out, repeats=1)
    records = _records(out)
    voids = [r for r in records if r['void']]
    assert len(voids) == 1
    assert 'hw_thermal_slowdown' in voids[0]['void']
    assert len([r for r in records if r['stack'] == 'A' and not r['void']]) == 2


def test_a_pass_above_load_eight_at_its_start_is_void_and_rerun(tmp_path: Path, out: Path) -> None:
    host = FakeHost(_values(), loads=[9.0, 9.0])
    _run(_plan(tmp_path), host, out, repeats=1)
    voids = [r for r in _records(out) if r['void']]
    assert len(voids) == 1
    assert voids[0]['void'].startswith('load')


def test_a_foreign_gpu_process_voids_the_pass(tmp_path: Path, out: Path) -> None:
    host = FakeHost(_values(), foreign={1: ['pid 7 (900 MiB)']})
    _run(_plan(tmp_path), host, out, repeats=1)
    voids = [r for r in _records(out) if r['void']]
    assert len(voids) == 1
    assert 'foreign' in voids[0]['void']


def test_a_spread_above_ten_percent_voids_the_stack_in_the_summary(
    tmp_path: Path, out: Path
) -> None:
    vals = _values()
    vals['B'] = [100.0, 140.0, 100.0, 100.0, 100.0, 100.0]
    row = _run(_plan(tmp_path), FakeHost(vals), out, repeats=1)['rows']['l1_pin2000']
    assert row['stacks']['B']['void'] is not None
    assert row['stacks']['A']['void'] is None


def test_the_stack_summary_has_median_interval_and_clock(tmp_path: Path, out: Path) -> None:
    row = _run(_plan(tmp_path), FakeHost(_values()), out, repeats=1)['rows']['l1_pin2000']
    a = row['stacks']['A']
    assert a['median'] == 100.5
    assert a['lo'] == 100.0
    assert a['mean_sm_clock_mhz'] == 1750.0
    assert row['reference'] == ''
    assert row['set_name'] == 'coco_val2017_2000'


def test_a_command_that_fails_raises_and_names_the_stack_and_stderr(
    tmp_path: Path, out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FakeHost(_values())
    original = host.run

    def failing(argv: list[str], timeout_s: float, warmup: bool = False) -> run_hold.RunResult:
        if argv[2].endswith(':6900') and not warmup:
            return run_hold.RunResult(3, '', 'boom: model missing')
        return original(argv, timeout_s, warmup)

    monkeypatch.setattr(host, 'run', failing)
    with pytest.raises(run_hold.PassFailedError, match=r'stack C.*boom'):
        _run(_plan(tmp_path), host, out)


def test_the_last_line_decides_and_its_unit_must_be_the_rows() -> None:
    ok = 'junk\n{"value": 1}\n{"value": 2.5, "unit": "ms", "raw": {}}\n'
    assert run_hold.parse_result(ok, 'ms', 'A')[0] == 2.5
    with pytest.raises(run_hold.PassFailedError, match='unit'):
        run_hold.parse_result(ok, 'images/s', 'A')
    with pytest.raises(run_hold.PassFailedError, match='last line'):
        run_hold.parse_result('{"value": 2, "unit": "ms"}\nlog line after\n', 'ms', 'A')
    with pytest.raises(run_hold.PassFailedError, match='printed nothing'):
        run_hold.parse_result('\n', 'ms', 'A')


def test_a_card_at_the_wrong_bus_id_stops_everything(
    tmp_path: Path, out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FakeHost(_values())
    monkeypatch.setattr(host, 'gpu_bus_id', lambda index: '00000000:99:00.0')
    with pytest.raises(run_hold.PassFailedError, match='bus id'):
        _run(_plan(tmp_path), host, out)
    assert host.log == []


def test_containers_not_pinned_to_the_card_stop_everything(tmp_path: Path, out: Path) -> None:
    host = FakeHost(_values())
    host.device_problems = ['opbench-a-triton-server-1: DeviceIDs [2]']
    with pytest.raises(run_hold.PassFailedError, match='not pinned'):
        _run(_plan(tmp_path), host, out)
    assert host.log == []


def test_device_problems_read_docker_inspect() -> None:
    good = {
        'Name': '/opbench-a-triton-1',
        'HostConfig': {'DeviceRequests': [{'Count': 0, 'DeviceIDs': ['0']}]},
    }
    wrong = {
        'Name': '/opbench-b-frame-engine-1',
        'HostConfig': {'DeviceRequests': [{'DeviceIDs': ['2']}]},
    }
    every = {
        'Name': '/opbench-c-x',
        'HostConfig': {'DeviceRequests': [{'Count': -1, 'DeviceIDs': None}]},
    }
    cpu = {'Name': '/opbench-a-postgres-1', 'HostConfig': {'DeviceRequests': None}}
    assert run_hold.device_problems([good, cpu], 0) == []
    assert 'DeviceIDs' in run_hold.device_problems([good, wrong], 0)[0]
    assert 'every GPU' in run_hold.device_problems([every], 0)[0]
    assert 'not up' in run_hold.device_problems([cpu], 0)[0]


def test_compute_apps_are_filtered_by_card_and_bed_containers_are_told_apart() -> None:
    csv = '11, 900, 00000000:03:00.0\n12, 100, 00000000:41:00.0\n'
    assert run_hold.parse_compute_apps(csv, '00000000:03:00.0') == [(11, 900)]
    cid = 'a' * 64
    assert run_hold.container_id_of(f'0::/system.slice/docker-{cid}.scope\n') == cid
    assert run_hold.container_id_of('0::/user.slice/session-1.scope\n') is None
    assert run_hold.is_bed_container('/opbench-a-triton-server-1', '')
    assert run_hold.is_bed_container('/x', 'opbench-c')
    assert not run_hold.is_bed_container('/openprocessor-api-1', 'openprocessor')


def test_counters_are_parsed_in_the_order_of_the_rules() -> None:
    got = run_hold.parse_counters('5, 6, 7, 8\n')
    assert got == dict(zip(rules.COUNTERS, [5, 6, 7, 8], strict=True))
    with pytest.raises(run_hold.PassFailedError):
        run_hold.parse_counters('1, 2\n')


def test_video_rows_of_stack_b_are_private_in_the_record(tmp_path: Path, out: Path) -> None:
    plan = _plan(
        tmp_path,
        rows=[
            _row_dict(
                kind='video', level='L4', set_name='video_set_v', unit='video hours per wall hour',
                commands={s: ['client', 'go', f'127.0.0.1:{p}'] for s, p in (('B', 6806), ('C', 6906))},
            )
        ],
    )  # fmt: skip
    host = FakeHost(_values(), unit='video hours per wall hour')
    _run(plan, host, out, repeats=1)
    assert {r['stack']: r['private'] for r in _records(out)} == {'B': True, 'C': False}


def test_summary_is_per_hold_and_never_overwritten(tmp_path: Path, out: Path) -> None:
    plan = _plan(tmp_path)
    _run(plan, FakeHost(_values()), out, hold_id='h1', restart_id='w1')
    _run(plan, FakeHost(_values()), out, hold_id='h2', restart_id='w1')
    first = json.loads((out / 'hold_summary_h1.json').read_text())
    assert (first['hold_id'], first['restart_id']) == ('h1', 'w1')
    assert (out / 'hold_summary_h2.json').is_file()
    with pytest.raises(run_hold.PlanError, match='never overwritten'):
        _run(plan, FakeHost(_values()), out, hold_id='h1')
    assert (
        len(_records(out)) == 2 * 6 * 3
    )  # rows.jsonl appended: two holds of 18 passes at 3 repeats?


def test_a_partial_rerun_does_not_drop_the_other_rows_of_the_first_hold(
    tmp_path: Path, out: Path
) -> None:
    plan = _plan(tmp_path, rows=[_row_dict(), _row_dict(row_id='second')])
    _run(plan, FakeHost(_values(40)), out, hold_id='full', repeats=1)
    _run(plan, FakeHost(_values(40)), out, hold_id='again', repeats=1, only={'second'})
    assert set(json.loads((out / 'hold_summary_full.json').read_text())['rows']) == {
        'l1_pin2000',
        'second',
    }
    assert set(json.loads((out / 'hold_summary_again.json').read_text())['rows']) == {'second'}


def test_a_plan_over_the_hold_budget_is_refused_before_anything_runs(
    tmp_path: Path, out: Path
) -> None:
    plan = _plan(tmp_path, hold_budget_s=100, rows=[_row_dict(pass_s=60)])
    host = FakeHost(_values())
    with pytest.raises(run_hold.PlanError, match='budget'):
        _run(plan, host, out)
    assert host.log == []


def test_the_estimate_counts_warmups_and_timed_passes(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    # three stacks: 3 * 30 s warm-up and 3 * 6 * 20 s of passes at repeats=3
    assert run_hold.estimate_hold_s(plan, 3) == 3 * 30 + 3 * 2 * 3 * 20


@pytest.mark.parametrize('missing', list(run_hold.REQUIRED_EVIDENCE))
def test_a_plan_without_required_evidence_is_refused(tmp_path: Path, missing: str) -> None:
    evidence = {k: v for k, v in EVIDENCE.items() if k != missing}
    with pytest.raises(run_hold.PlanError, match=missing):
        _plan(tmp_path, evidence=evidence)


@pytest.mark.parametrize(
    'missing', ['set_name', 'set_sha256_list', 'precision', 'in_flight', 'batch']
)
def test_a_row_without_its_equal_work_fields_is_refused(tmp_path: Path, missing: str) -> None:
    row = {k: v for k, v in _row_dict().items() if k != missing}
    with pytest.raises(run_hold.PlanError, match=missing):
        _plan(tmp_path, rows=[row])


def test_a_row_label_outside_the_vocabulary_is_refused_at_load(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='unknown row kind'):
        _plan(tmp_path, rows=[_row_dict(kind='Video')])


def test_commands_may_differ_only_in_the_endpoint(tmp_path: Path) -> None:
    unequal = {
        'A': ['A', 'go', '127.0.0.1:1', '--in-flight', '8'],
        'B': ['A', 'go', '127.0.0.1:2', '--in-flight', '64'],
    }
    with pytest.raises(run_hold.PlanError, match='differ beyond the endpoint'):
        _plan(tmp_path, rows=[_row_dict(commands=unequal, precision={'A': 'fp16', 'B': 'fp16'})])


def test_declared_stack_flags_may_differ(tmp_path: Path) -> None:
    cmds = {
        'A': ['x', 'engine', '127.0.0.1:1', '--stats-url', '127.0.0.1:9'],
        'C': ['x', 'engine', '127.0.0.1:3', '--no-stats'],
    }
    row = _row_dict(
        commands=cmds,
        stack_flags=['--stats-url', '--no-stats'],
        precision={'A': 'fp16', 'C': 'fp16'},
    )
    assert _plan(tmp_path, rows=[row]).rows[0].commands['C'][-1] == '--no-stats'


def test_a_row_needs_a_precision_for_every_stack_it_runs(tmp_path: Path) -> None:
    with pytest.raises(run_hold.PlanError, match='no precision'):
        _plan(tmp_path, rows=[_row_dict(precision={'A': 'fp16'})])


def test_plan_loader_rejects_an_unknown_stack(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='unknown stack'):
        _plan(tmp_path, rows=[_row_dict(commands={'Z': ['x']}, precision={'Z': 'fp16'})])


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
        _run(_plan(tmp_path), FakeHost(_values()), tmp_path / 'docs')


def test_a_client_gets_the_sign_in_of_the_engine_and_nothing_else_of_this_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OP_FRAME_ENGINE_CLIENT_SECRET_FILE', '/run/secrets/a-client')
    monkeypatch.setenv('OP_SOMETHING_ELSE', '1')
    monkeypatch.delenv('OP_FRAME_ENGINE_CLIENT', raising=False)
    show = [sys.executable, '-c', 'import json, os; print(json.dumps(dict(os.environ)))']
    seen = json.loads(run_hold.RealHost(0).run(show, 30).stdout)
    assert seen['OP_FRAME_ENGINE_CLIENT_SECRET_FILE'] == '/run/secrets/a-client'
    assert 'OP_FRAME_ENGINE_CLIENT' not in seen
    assert 'OP_SOMETHING_ELSE' not in seen
