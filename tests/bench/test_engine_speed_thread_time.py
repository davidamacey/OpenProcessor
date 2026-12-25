"""scripts/bench/engine_speed/thread_time.py: the /proc parsing and the time arithmetic, on canned text."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.bench.engine_speed import thread_time as tt


if TYPE_CHECKING:
    from pathlib import Path


def stat_line(tid: int, comm: str, ppid: int = 1, start: int = 500) -> str:
    before = f'{tid} ({comm}) S {ppid} '  # proc(5): fields 1 to 4
    return before + ' '.join(['0'] * 17) + f' {start} 0 0\n'  # fields 5 to 21, then starttime


def thread(root: Path, pid: int, tid: int, comm: str, run_ns: int, wait_ns: int) -> None:
    task = root / str(pid) / 'task' / str(tid)
    task.mkdir(parents=True, exist_ok=True)
    (task / 'stat').write_text(stat_line(tid, comm))
    (task / 'schedstat').write_text(f'{run_ns} {wait_ns} 7\n')


def process(root: Path, pid: int, ppid: int) -> None:
    (root / str(pid)).mkdir(parents=True, exist_ok=True)
    (root / str(pid) / 'stat').write_text(stat_line(pid, 'p', ppid))


def snap(seconds: float, *threads: tuple[int, str, float, float]) -> tt.Snapshot:
    return tt.Snapshot(
        unix_ms=int(seconds * 1000),
        mono_ns=int(seconds * 1e9),
        threads=[
            tt.Thread(tid, 1, name, int(run * 1e9), int(wait * 1e9))
            for tid, name, run, wait in threads
        ],
    )


def test_stat_keeps_a_name_with_spaces_and_parentheses() -> None:
    assert tt.parse_stat(stat_line(5, 'a ) (b', ppid=3, start=42)) == ('a ) (b', 3, 42)


def test_schedstat_gives_the_running_and_waiting_nanoseconds() -> None:
    assert tt.parse_schedstat('1016032 250 1\n') == (1016032, 250)


def test_a_snapshot_reads_the_threads_of_the_process_and_of_its_children(tmp_path: Path) -> None:
    process(tmp_path, 10, ppid=1)
    process(tmp_path, 11, ppid=10)
    process(tmp_path, 99, ppid=1)
    thread(tmp_path, 10, 10, 'init', 1, 2)
    thread(tmp_path, 11, 11, 'engine', 3, 4)
    thread(tmp_path, 11, 12, 'm00-model_x', 5, 6)
    thread(tmp_path, 99, 99, 'other', 7, 8)
    pids = tt.process_tree(tmp_path, 10)
    assert pids == [10, 11]
    found = tt.read_snapshot(tmp_path, pids)
    assert [(t.tid, t.name, t.run_ns, t.wait_ns) for t in found.threads] == [
        (10, 'init', 1, 2),
        (11, 'engine', 3, 4),
        (12, 'm00-model_x', 5, 6),
    ]


def test_a_missing_process_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match='no process 5'):
        tt.process_tree(tmp_path, 5)


def test_threads_of_one_name_are_summed_and_the_rest_of_the_window_is_blocked() -> None:
    report = tt.summarize(
        [
            snap(0, (1, 'worker', 5.0, 1.0), (2, 'worker', 0.0, 0.0), (3, 'idle', 0.0, 0.0)),
            snap(10, (1, 'worker', 11.0, 2.0), (2, 'worker', 4.0, 3.0), (3, 'idle', 0.0, 0.0)),
        ]
    )
    assert report['window_s'] == 10.0
    worker, idle = report['threads']
    assert (worker['name'], worker['count']) == ('worker', 2)
    assert (worker['running_s'], worker['waiting_s'], worker['blocked_s']) == (10.0, 4.0, 6.0)
    assert (worker['running_share'], worker['waiting_share'], worker['blocked_share']) == (
        0.5,
        0.2,
        0.3,
    )
    assert (idle['name'], idle['blocked_share']) == ('idle', 1.0)
    # of the time the threads wanted a CPU, the part spent waiting for one
    assert report['cpu_wait_share'] == pytest.approx(4 / 14, abs=1e-4)


def test_a_thread_is_counted_only_while_it_was_seen() -> None:
    report = tt.summarize(
        [
            snap(0, (1, 'a', 0.0, 0.0)),
            snap(1, (1, 'a', 1.0, 0.0), (2, 'new', 50.0, 0.0)),
            snap(2, (2, 'new', 50.5, 0.0)),
        ]
    )
    new = next(t for t in report['threads'] if t['name'] == 'new')
    assert (new['running_s'], new['blocked_s'], new['running_share']) == (0.5, 0.5, 0.5)


def test_only_the_samples_inside_the_row_window_count(tmp_path: Path) -> None:
    samples = tmp_path / 's.jsonl'
    samples.write_text(''.join(tt.dump(snap(t, (1, 'a', t, 0.0))) + '\n' for t in (1, 2, 3, 9)))
    rows = tmp_path / 'rows.jsonl'
    rows.write_text('{"label": "x", "window_start_unix_ms": 1500, "window_end_unix_ms": 3500}\n')
    inside = tt.window_of(tt.load(samples), *tt.row_window(rows, 'x'))
    assert [s.unix_ms for s in inside] == [2000, 3000]


def test_one_sample_is_not_a_window() -> None:
    with pytest.raises(ValueError, match='two samples'):
        tt.summarize([snap(0, (1, 'a', 0.0, 0.0))])


def test_the_table_is_sorted_by_running_time() -> None:
    report = tt.summarize(
        [
            snap(0, (1, 'slow', 0.0, 0.0), (2, 'busy', 0.0, 0.0)),
            snap(10, (1, 'slow', 1.0, 0.0), (2, 'busy', 9.0, 0.0)),
        ]
    )
    lines = tt.table(report)
    assert [line.split()[0] for line in lines[1:3]] == ['busy', 'slow']
    assert len(tt.table(report, top=1)) == len(lines) - 1
