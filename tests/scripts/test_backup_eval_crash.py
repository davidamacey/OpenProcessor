"""Chapter 11 evaluation kit (lane EK11): the crash row (the swap killed at each journal step) and the xid row, against fakes."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from fake_clock import ManualClock

from scripts.bench._eval_api import EXIT_PRECONDITION
from scripts.bench.backup_eval_rows import crash_coverage, rows_crash, stack as stk, wire
from src.services.backup import swap
from tests.scripts._backup_eval_fakes import (
    LIVE,
    POINT,
    CrashWatch,
    FakeRunner,
    clean_step,
    crash_world,
    make_ctx,
    make_stack,
    state,
    watch_ctx,
    xid_papi,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


@pytest.mark.parametrize(
    ('names', 'steps', 'wrong'),
    [
        (['openprocessor'], [3, 3], False),
        (
            ['openprocessor', 'openprocessor_before_x', 'openprocessor_restore_x'],
            [None, None],
            False,
        ),
        (['openprocessor', 'openprocessor'], [3, 3], True),  # two of the live name
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [4, 4],
            False,
        ),  # between the two renames
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [3, 4],
            False,
        ),  # a journal read on either side
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [3, 5],
            False,
        ),  # the poll jumped across the rename pair: the read fell between the renames
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [1, 2],
            True,
        ),  # the pair is not inside the window
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [5, 5],
            True,
        ),  # step 5 is done: the restored one is the live name
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [3, 3],
            True,
        ),  # none before step 4 is done
        (
            ['openprocessor_before_x', 'openprocessor_restore_x'],
            [None, None],
            True,
        ),  # none after it closed
        (['openprocessor_restore_x'], [4, 4], True),  # none and the kept one is missing too
        ([], [4], True),
    ],
)
def test_the_database_names_are_judged_by_the_journal(
    names: list[str], steps: list[int | None], wrong: bool
) -> None:
    assert (rows_crash.judge_databases(names, steps) is not None) is wrong


def test_the_journal_step_is_read_from_the_maintenance_file() -> None:
    assert rows_crash.journal_step(None) is None
    assert rows_crash.journal_step(state(None)) is None
    assert rows_crash.journal_step(state(7)) == 7


def test_the_worker_is_killed_once_at_the_step_and_the_watch_runs_until_the_journal_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [state(0), state(1), state(2), state(3), None]
    watch = CrashWatch(files, [LIVE] * 4)
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert watch.kills == 1
    assert (got.polls, got.violations, got.off_open) == (4, 0, 0)
    assert got.finished == 1
    assert got.detail.killed_at == 2
    assert got.detail.resumed
    assert got.detail.names_seen == set(LIVE)
    assert got.detail.kill_seconds is not None


def test_one_cheap_journal_read_per_poll(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    watch = CrashWatch([state(0), state(1), state(2), state(3), None], [LIVE] * 4)
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert (
        watch.reads == 5
    )  # one per poll: the next poll's read is the "after" of the names just read
    assert got.polls == 4  # every names read was judged against the reads on both sides of it


def test_no_maintenance_file_yet_is_not_the_end_of_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [None, None, None, None, state(0), state(1), state(2), state(3), None]
    watch = CrashWatch(files, [LIVE] * 8)
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert watch.kills == 1
    assert got.finished == 1


def test_a_kill_after_the_step_was_passed_is_not_a_kill_at_the_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(1), state(3), None], [LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert got.finished == 1
    assert got.detail.killed_at == 3  # reported, so the late kill is visible


def test_two_names_or_none_outside_the_renames_count_as_violations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(2), state(2), state(2), None], [['openprocessor_x'], LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 2, 't1', POINT)
    assert got.violations == 1


def test_a_poll_that_jumps_across_the_rename_pair_is_not_a_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    between = ['openprocessor_before_x', 'openprocessor_restore_x']
    watch = CrashWatch([state(3), state(5), None], [between, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 9, 't1', POINT)
    assert got.violations == 0


def test_maintenance_off_while_the_journal_is_open_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(1, 'off'), state(1, 'off'), state(2), None], [LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 9, 't1', POINT)
    assert got.off_open == 2


def test_a_journal_that_never_closes_ends_at_the_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(2)] * 4000, [LIVE] * 2000)
    ctx = watch_ctx(tmp_path, monkeypatch, watch, seconds=3)
    got = rows_crash.crash_once(ctx, 2, 't1', POINT)
    assert got.finished == 0
    assert isinstance(ctx.stack.clock, ManualClock)
    assert ctx.stack.clock.now <= 3.5


def test_all_eleven_steps_killed_and_finished_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, clean_step))
    assert {v['bar']: v['verdict'] for v in got} == {
        'crash_database_state_violations': 'pass',
        'crash_steps_killed_at_their_step': 'pass',
        'crash_steps_finished': 'pass',
        'crash_maintenance_off_with_open_journal': 'pass',
    }


@pytest.mark.parametrize(
    ('bar', 'fault'),
    [
        ('crash_database_state_violations', {'violations': 1}),
        ('crash_steps_finished', {'finished': 0}),
        ('crash_maintenance_off_with_open_journal', {'off_open': 1}),
    ],
)
def test_one_bad_step_fails_its_bar(
    bar: str, fault: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def per_step(step: int) -> rows_crash.StepResult:
        return dataclasses.replace(clean_step(step), **(fault if step == 7 else {}))

    got = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, per_step))
    assert [v['bar'] for v in got if v['verdict'] == 'fail'] == [bar]


def test_two_live_names_after_the_journal_closed_is_a_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = crash_world(tmp_path, monkeypatch, clean_step)
    monkeypatch.setattr(
        rows_crash, 'databases', lambda c: []
    )  # no database of the live name at the end
    got = {v['bar']: v['verdict'] for v in rows_crash.row_crash(ctx)}
    assert got['crash_database_state_violations'] == 'fail'


def test_a_rule_that_acts_on_the_restored_photos_passes_and_is_switched_off_after(
    tmp_path: Path,
) -> None:
    ctx = make_ctx(
        make_stack(tmp_path), tmp_path, papi=xid_papi(40, [[], [], [12]]), xid_tick_seconds=600
    )
    got = rows_crash.row_xid(ctx)
    assert [(v['bar'], v['verdict']) for v in got] == [('xid_rule_acted_within_tick', 'pass')]
    puts = [b for m, p, b in ctx.papi.calls if m == 'PUT']
    assert puts[0]['trigger'] == {'kind': 'ingested'}
    assert puts[0]['enabled'] is True
    assert puts[-1]['enabled'] is False


def test_a_second_run_on_the_same_library_adds_a_keyword_no_photo_carries_yet(
    tmp_path: Path,
) -> None:
    taken: set[str] = set()
    keywords = []
    for stamp in (1_000_000, 1_000_001):
        ctx = make_ctx(
            make_stack(tmp_path),
            tmp_path,
            papi=xid_papi(40, [[12]], taken),
            xid_tick_seconds=600,
        )
        ctx.run_stamp = stamp
        got = rows_crash.row_xid(ctx)
        assert [v['verdict'] for v in got] == ['pass']
        keywords.append(got[0]['keyword'])
    assert len(set(keywords)) == 2
    assert all(k.startswith('ek11-restored-') for k in keywords)


def test_a_rule_that_never_acts_within_the_tick_fails(tmp_path: Path) -> None:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, papi=xid_papi(40, []), xid_tick_seconds=60)
    assert rows_crash.row_xid(ctx)[0]['verdict'] == 'fail'
    assert [b['enabled'] for m, p, b in ctx.papi.calls if m == 'PUT'][-1] is False


def test_a_filter_that_matches_nothing_is_a_precondition(tmp_path: Path) -> None:
    ctx = make_ctx(make_stack(tmp_path), tmp_path, papi=xid_papi(0, []))
    with pytest.raises(SystemExit) as exc:
        rows_crash.row_xid(ctx)
    assert exc.value.code == EXIT_PRECONDITION


def test_a_worker_is_killed_by_container_id_never_by_name(tmp_path: Path) -> None:
    def answer(argv: Sequence[str]) -> stk.Result | None:
        return stk.Result(0, 'c0ffee\n') if 'ps' in argv else None

    runner = FakeRunner(answer)
    make_stack(tmp_path, runner).kill_worker()
    assert ['docker', 'kill', 'c0ffee'] in runner.calls
    assert runner.calls[-1] == ['docker', 'compose', '-p', 'op-test', 'start', 'backup-worker']


def test_a_restore_that_ends_before_the_step_was_not_crash_tested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    watch = CrashWatch([state(0), state(1), None], [LIVE, LIVE])
    got = rows_crash.crash_once(watch_ctx(tmp_path, monkeypatch, watch), 9, 't1', POINT)
    assert (watch.kills, got.finished) == (0, 0)
    assert got.detail.killed_at is None
    assert not got.detail.resumed


def unreached(*steps: int) -> Callable[[int], rows_crash.StepResult]:
    """Steps the poll did not land on: a kill at step 7 for 5, the restore already over for the others."""

    def per_step(step: int) -> rows_crash.StepResult:
        clean = clean_step(step)
        if step not in steps:
            return clean
        late = dataclasses.replace(clean.detail, killed_at=None, kill_seconds=None)
        if step == 5:  # landed at 7 and finished there
            late = dataclasses.replace(clean.detail, killed_at=7)
            return dataclasses.replace(clean, detail=late)
        return dataclasses.replace(clean, finished=0, detail=late)

    return per_step


def test_the_killed_at_line_names_each_step_and_which_ones_were_not_reached_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = {
        v['bar']: v
        for v in rows_crash.row_crash(crash_world(tmp_path, monkeypatch, unreached(5, 9, 10, 11)))
    }
    killed, finished = got['crash_steps_killed_at_their_step'], got['crash_steps_finished']
    assert (killed['k'], killed['n'], killed['verdict']) == (7, 7, 'pass')
    assert (finished['k'], finished['n'], finished['verdict']) == (7, 7, 'pass')
    assert killed['listed'] == [
        '5 (killed at step 7)',
        '9 (not killed: the restore ended first)',
        '10 (not killed: the restore ended first)',
        '11 (not killed: the restore ended first)',
    ]
    assert [(d['step'], d['name']) for d in killed['not_reached']] == [
        (5, 'switch'),
        (9, 'files'),
        (10, 'off'),
        (11, 'health'),
    ]
    assert killed['not_reached'][0]['covered_by'] == [
        'tests/backup/test_restore_swap.py::test_a_kill_at_each_journal_step_is_finished_by_the_next_executor_with_the_live_name_never_gone',
        'tests/backup/test_restore_swap_resume_db.py::test_a_worker_killed_at_any_step_restarts_and_the_swap_finishes_with_no_hand_on_the_database',
    ]
    assert finished['not_reached'] == killed['not_reached']
    off, health = killed['not_reached'][2], killed['not_reached'][3]
    assert off['reason'] == 'terminal, nothing to resume'
    assert off['covered_by'] == [
        'tests/backup/test_restore_swap.py::test_a_crash_after_any_statement_then_a_second_run_ends_like_an_uninterrupted_run'
    ]
    assert health == {
        'step': 11,
        'name': 'health',
        'covered_by': [],
        'reason': 'nightly health tick, not a resume point',
    }
    assert 'reason' not in killed['not_reached'][1]
    assert [d['step'] for d in killed['steps']] == list(range(1, 12))
    assert killed['steps'][4]['killed_at'] == 7


def test_fewer_than_six_steps_reached_report_too_few_not_a_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = {
        v['bar']: v['verdict']
        for v in rows_crash.row_crash(
            crash_world(tmp_path, monkeypatch, unreached(1, 2, 3, 4, 5, 9))
        )
    }
    assert got['crash_steps_killed_at_their_step'] == 'too_few'
    assert got['crash_steps_finished'] == 'too_few'
    reached_six = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, unreached(1, 2, 3, 4, 5)))
    assert {v['verdict'] for v in reached_six if v['bar'].startswith('crash_steps')} == {'pass'}


def test_a_reached_step_that_did_not_finish_fails_but_an_unreached_one_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def per_step(step: int) -> rows_crash.StepResult:
        clean = clean_step(step)
        return dataclasses.replace(clean, finished=0) if step == 3 else clean

    got = rows_crash.row_crash(crash_world(tmp_path, monkeypatch, per_step))
    finished = next(v for v in got if v['bar'] == 'crash_steps_finished')
    assert (finished['k'], finished['n'], finished['verdict']) == (10, 11, 'fail')


def test_the_step_names_are_the_products_and_each_step_has_a_covering_test_that_exists() -> None:
    assert set(crash_coverage.STEP_NAMES) == set(wire.SWAP_STEPS)
    assert set(crash_coverage.STEP_NAMES) == set(crash_coverage.COVERED_BY) | set(
        crash_coverage.NOT_A_RESUME_POINT
    )
    table = ' '.join(
        (swap.__doc__ or '').split()
    )  # the swap's own table states why 10 and 11 are no resume points
    assert 'nothing: the journal left with the file' in table
    assert 'the health reports of 11 come with the nightly tick' in table
    assert crash_coverage.STEP_NAMES[4] == 'set_aside'
    root = Path(__file__).resolve().parents[2]
    for nodes in crash_coverage.COVERED_BY.values():
        for node in nodes:
            path, name = node.split('::')
            assert f'def {name}(' in (root / path).read_text(encoding='utf-8'), node


def test_the_watch_pins_the_two_containers_it_polls_and_unpins_after(tmp_path: Path) -> None:
    def answer(argv: Sequence[str]) -> stk.Result | None:
        return stk.Result(0, f'{argv[-1]}-id\n') if 'ps' in argv else None

    runner = FakeRunner(answer)
    stack = make_stack(tmp_path, runner)
    with stack.pinned(wire.WORKER_SERVICE, wire.DB_SERVICE):
        stack.read_maintenance_file()
        stack.psql('SELECT 1', database='postgres')
        stack.kill_worker()
    stack.read_maintenance_file()
    states = [c for c in runner.calls if wire.STATE_FILE in ' '.join(c)]
    assert states[0][:3] == ['docker', 'exec', 'backup-worker-id']  # by id: no compose start-up
    assert states[1][:4] == ['docker', 'compose', '-p', 'op-test']  # unpinned again
    psql = next(c for c in runner.calls if 'psql' in c)
    assert psql[:3] == ['docker', 'exec', 'postgres-id']
    assert ['docker', 'kill', 'backup-worker-id'] in runner.calls
    pins = [c for c in runner.calls if 'ps' in c]
    assert len(pins) == 2  # one lookup per service for the whole watch, none for the kill


RUN_8 = {1: 1, 2: 2, 3: 4, 4: 5, 5: 5, 6: 7, 7: 7, 8: 8, 9: None, 10: None, 11: None}


def landing(
    landed: dict[int, int | None], unfinished: tuple[int, ...] = ()
) -> Callable[[int], rows_crash.StepResult]:
    """Per aimed step: where the kill landed (``None``: not killed) and whether the restore finished after it."""

    def per_step(step: int) -> rows_crash.StepResult:
        at = landed[step]
        detail = dataclasses.replace(
            clean_step(step).detail,
            killed_at=at,
            finished=at is not None and step not in unfinished,
        )
        done = int(at is not None and step not in unfinished)
        return dataclasses.replace(clean_step(step), finished=done, detail=detail)

    return per_step


def crash_bars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    per_step: Callable[[int], rows_crash.StepResult],
) -> dict[str, Any]:
    return {v['bar']: v for v in rows_crash.row_crash(crash_world(tmp_path, monkeypatch, per_step))}


def test_a_kill_aimed_at_one_step_that_lands_at_the_next_counts_for_the_step_it_landed_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = crash_bars(tmp_path, monkeypatch, landing(RUN_8))
    killed, finished = got['crash_steps_killed_at_their_step'], got['crash_steps_finished']
    assert (killed['k'], killed['n'], killed['verdict']) == (6, 6, 'pass')
    assert (finished['k'], finished['n'], finished['verdict']) == (6, 6, 'pass')
    assert [d['step'] for d in killed['not_reached']] == [3, 6, 9, 10, 11]


def test_a_landed_step_whose_only_kill_did_not_finish_is_not_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = crash_bars(tmp_path, monkeypatch, landing(RUN_8, unfinished=(3,)))
    finished = got['crash_steps_finished']
    assert (finished['k'], finished['n'], finished['verdict']) == (5, 6, 'fail')


def test_two_kills_at_one_step_where_one_did_not_finish_count_as_not_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = crash_bars(tmp_path, monkeypatch, landing(RUN_8, unfinished=(5,)))
    finished = got['crash_steps_finished']
    assert (finished['k'], finished['n'], finished['verdict']) == (5, 6, 'fail')
