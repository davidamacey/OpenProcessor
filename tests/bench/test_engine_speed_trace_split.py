"""scripts/bench/engine_speed/trace_split.py: the split of a model call, on small exports with known gaps.

The tables and columns are those of the Nsight Systems Analysis Guide, "SQLite Schema Reference"
(https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html#sqlite-schema-reference). Every time
below is in milliseconds, written to the database in nanoseconds, so the expected split can be read off.
"""

from __future__ import annotations

import json
import sqlite3
import stat
from typing import TYPE_CHECKING, Any

import pytest

from scripts.bench.engine_speed import trace_split as ts


if TYPE_CHECKING:
    from pathlib import Path


PID = 4242
MS = 1_000_000
SCHEMA = {
    'META_DATA_EXPORT': 'name TEXT, value TEXT',
    'StringIds': 'id INTEGER, value TEXT',
    'ThreadNames': 'nameId INTEGER, priority INTEGER, globalTid INTEGER',
    'CUPTI_ACTIVITY_KIND_RUNTIME': (
        'start INTEGER, "end" INTEGER, globalTid INTEGER, correlationId INTEGER, nameId INTEGER'
    ),
    'CUPTI_ACTIVITY_KIND_KERNEL': (
        'start INTEGER, "end" INTEGER, deviceId INTEGER, contextId INTEGER, streamId INTEGER, '
        'correlationId INTEGER, globalPid INTEGER, graphNodeId INTEGER'
    ),
    'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION': (
        'deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER, '
        'globalPid INTEGER, eventSyncId INTEGER'
    ),
    'CUPTI_ACTIVITY_KIND_CUDA_EVENT': (
        'deviceId INTEGER, contextId INTEGER, streamId INTEGER, correlationId INTEGER, '
        'globalPid INTEGER, eventSyncId INTEGER'
    ),
}
THREADS = {101: 'gpu-model-a', 102: 'gpu-model-b', 103: 'tokio-runtime-w'}
NAMES = [
    'cuGraphLaunch',
    'cuEventSynchronize',
    'cuStreamSynchronize_ptsz',
    'cuLaunchKernel',
    'cuEventRecord',
]


def global_tid(tid: int) -> int:
    """The serialized id: hardware 8 bits, VM 8, process 24, thread 24."""
    return (1 << 56) + PID * 0x1000000 + tid


class Trace:
    def __init__(self) -> None:
        self.runtime: list[tuple[int, int, int, int, int]] = []
        self.kernels: list[tuple[int, int, int, int, int, int, int, int | None]] = []
        self.events: list[tuple[int, ...]] = []
        self.syncs: list[tuple[int | None, ...]] = []

    def call(self, tid: int, name: str, start: int, end: int, correlation: int) -> None:
        name_id = 100 + NAMES.index(name)
        self.runtime.append((start * MS, end * MS, global_tid(tid), correlation, name_id))

    def record(self, tid: int, at: int, stream: int, event: int) -> None:
        """A ``cuEventRecord`` of ``tid`` on ``stream``; ``event`` is its sync id."""
        correlation = 1000 + event
        self.call(tid, 'cuEventRecord', at, at, correlation)
        self.events.append((0, 1, stream, correlation, global_tid(0), event))

    def wait(
        self, tid: int, span: tuple[int, int], correlation: int, stream: int, event: int
    ) -> None:
        """A ``cuEventSynchronize`` on the event recorded with sync id ``event``."""
        self.call(tid, 'cuEventSynchronize', span[0], span[1], correlation)
        self.syncs.append((0, 1, stream, correlation, global_tid(0), event))

    def kernel(
        self, stream: int, correlation: int, start: int, end: int, node: int | None = 1
    ) -> None:
        row = (start * MS, end * MS, 0, 1, stream, correlation, global_tid(0), node)
        self.kernels.append(row)

    def write(self, path: Path, *, drop: str = '', version: str = '3.29.0') -> Path:
        db = sqlite3.connect(path)
        for table, columns in SCHEMA.items():
            if table != drop:
                db.execute(f'CREATE TABLE {table} ({columns})')
        strings = [(100 + i, name) for i, name in enumerate(NAMES)]
        strings += [(200 + tid, name) for tid, name in THREADS.items()]
        rows: dict[str, list[Any]] = {
            'META_DATA_EXPORT': [('EXPORT_SCHEMA_VERSION', version)],
            'StringIds': strings,
            'ThreadNames': [(200 + tid, 0, global_tid(tid)) for tid in THREADS],
            'CUPTI_ACTIVITY_KIND_RUNTIME': self.runtime,
            'CUPTI_ACTIVITY_KIND_KERNEL': self.kernels,
            'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION': self.syncs,
            'CUPTI_ACTIVITY_KIND_CUDA_EVENT': self.events,
        }
        for table, values in rows.items():
            if table != drop and values:
                marks = ','.join('?' * len(values[0]))
                db.executemany(f'INSERT INTO {table} VALUES ({marks})', values)
        db.commit()
        db.close()
        return path


def two_streams() -> Trace:
    """Thread 101 has two replays in flight on stream 7; thread 102 has one on stream 9."""
    trace = Trace()
    trace.call(101, 'cuGraphLaunch', 1000, 1100, 1)
    trace.record(101, 1110, 7, 1)
    trace.call(101, 'cuGraphLaunch', 1200, 1250, 2)
    trace.record(101, 1260, 7, 2)
    trace.wait(101, (1300, 2700), 3, 7, 1)
    trace.wait(101, (2750, 3400), 4, 7, 2)
    trace.kernel(7, 1, 1500, 2000)
    trace.kernel(7, 1, 2300, 2500)
    trace.kernel(7, 2, 2600, 3000)
    trace.call(102, 'cuGraphLaunch', 5000, 5010, 5)
    trace.call(102, 'cuStreamSynchronize_ptsz', 5020, 5500, 6)
    trace.syncs.append((0, 1, 9, 6, global_tid(0), None))
    trace.kernel(9, 5, 5100, 5200)
    trace.kernel(9, 5, 5250, 5300)
    return trace


def split(path: Path, prefix: str = 'gpu-model-', *, by_order: bool = False) -> ts.Report:
    return ts.split(ts.read_export(path, prefix, by_order=by_order), prefix)


def parts(row: ts.Report) -> tuple[float, ...]:
    keys = ('wall_ms', 'queued_ms', 'start_ms', 'kernel_ms', 'gap_ms', 'tail_ms')
    return tuple(row[key] for key in keys)


def test_two_streams_with_known_gaps_give_the_known_split(tmp_path: Path) -> None:
    report = split(two_streams().write(tmp_path / 't.sqlite'))

    rows = {(row['thread'], row['stream']): row for row in report['rows']}
    assert set(rows) == {('gpu-model-a', 7), ('gpu-model-b', 9)}
    a = rows['gpu-model-a', 7]
    assert (a['calls'], a['replays']) == (2, 2)
    # first replay: wall 1700 = start 500 + kernels 700 + gaps 300 + tail 200
    # second: wall 2200 = queued 700 (behind the first) + start 700 + kernels 400 + tail 400
    assert parts(a) == (3900, 700, 1200, 1100, 300, 600)
    assert parts(rows['gpu-model-b', 9]) == (500, 0, 100, 150, 50, 200)
    assert report['outside_graphs'] == []
    assert report['skipped'] == {'no_launch_call': 0, 'no_wait': 0}


def pipelined_with_a_staging_wait() -> Trace:
    """While batch 2 is launched, after batch 1's kernels, the thread waits for an old upload."""
    trace = Trace()
    trace.record(101, 0, 7, 9)  # the upload block's event, recorded before batch 1
    trace.call(101, 'cuGraphLaunch', 10, 15, 1)
    trace.record(101, 16, 7, 1)
    trace.wait(101, (60, 61), 3, 7, 9)
    trace.call(101, 'cuGraphLaunch', 70, 75, 2)
    trace.record(101, 76, 7, 2)
    trace.wait(101, (80, 100), 4, 7, 1)
    trace.wait(101, (101, 200), 5, 7, 2)
    trace.kernel(7, 1, 20, 40)
    trace.kernel(7, 2, 120, 150)
    return trace


def test_a_wait_on_an_event_recorded_before_the_launch_is_not_its_wait(tmp_path: Path) -> None:
    path = pipelined_with_a_staging_wait().write(tmp_path / 't.sqlite')

    (row,) = split(path)['rows']

    # batch 1: 10..100 (tail 60), batch 2: 70..200 (start 50, kernels 30, tail 50)
    assert (row['calls'], row['wall_ms'], row['tail_ms']) == (2, 220, 110)
    # by order alone the staging wait is taken for batch 1's, which the event link rules out
    assert split(path, by_order=True)['rows'][0]['tail_ms'] == 71


@pytest.mark.parametrize(
    'table', ['CUPTI_ACTIVITY_KIND_SYNCHRONIZATION', 'CUPTI_ACTIVITY_KIND_CUDA_EVENT']
)
def test_without_the_event_link_only_pairing_by_order_works(tmp_path: Path, table: str) -> None:
    path = two_streams().write(tmp_path / 't.sqlite', drop=table)

    with pytest.raises(ts.TraceError, match=f'no table {table}.*--pair-by-order'):
        split(path)
    report = split(path, by_order=True)
    assert (report['pairing'], parts(report['rows'][0])[0]) == ('order', 3900)


def test_replays_that_one_wait_ends_are_one_call(tmp_path: Path) -> None:
    trace = Trace()
    trace.call(101, 'cuGraphLaunch', 0, 5, 1)
    trace.call(101, 'cuGraphLaunch', 10, 15, 2)
    trace.record(101, 16, 7, 1)
    trace.wait(101, (20, 100), 3, 7, 1)
    trace.kernel(7, 1, 30, 40)
    trace.kernel(7, 2, 50, 80)

    (row,) = split(trace.write(tmp_path / 't.sqlite'))['rows']

    # One call: the second replay's kernels are not the first one's host tail.
    assert (row['calls'], row['replays']) == (1, 2)
    assert parts(row) == (100, 0, 30, 40, 10, 20)


def test_kernels_that_overlap_in_one_replay_are_counted_once(tmp_path: Path) -> None:
    trace = Trace()
    trace.call(101, 'cuGraphLaunch', 0, 5, 1)
    trace.record(101, 5, 7, 1)
    trace.wait(101, (6, 50), 2, 7, 1)
    trace.kernel(7, 1, 10, 30)
    trace.kernel(8, 1, 20, 40)

    (row,) = split(trace.write(tmp_path / 't.sqlite'))['rows']

    assert parts(row) == (50, 0, 10, 30, 0, 10)


@pytest.mark.parametrize('node', [None, 0])
def test_a_kernel_outside_a_graph_is_reported_apart(tmp_path: Path, node: int | None) -> None:
    trace = two_streams()
    trace.call(102, 'cuLaunchKernel', 6000, 6001, 9)
    trace.kernel(9, 9, 6010, 6050, node=node)

    report = split(trace.write(tmp_path / 't.sqlite'))

    assert report['outside_graphs'] == [
        {'thread': 'gpu-model-b', 'tid': 102, 'stream': 9, 'kernels': 1, 'kernel_ms': 40}
    ]
    assert [parts(row)[0] for row in report['rows']] == [3900, 500]


def test_a_replay_without_a_wait_or_a_launch_call_is_counted_not_split(tmp_path: Path) -> None:
    trace = two_streams()
    trace.call(101, 'cuGraphLaunch', 4000, 4001, 7)  # the trace ends before its wait
    trace.kernel(7, 7, 4100, 4200)
    trace.kernel(7, 99, 4300, 4400)  # launched before the trace began

    report = split(trace.write(tmp_path / 't.sqlite'))

    assert report['skipped'] == {'no_launch_call': 1, 'no_wait': 1}
    assert parts(report['rows'][0]) == (3900, 700, 1200, 1100, 300, 600)


def test_the_thread_prefix_selects_by_name(tmp_path: Path) -> None:
    path = two_streams().write(tmp_path / 't.sqlite')

    assert [row['thread'] for row in split(path, 'gpu-model-b')['rows']] == ['gpu-model-b']
    with pytest.raises(ts.TraceError, match=r"no thread named 'fe-' has.*gpu-model-a"):
        split(path, 'fe-')


def test_without_the_thread_names_only_an_empty_prefix_works(tmp_path: Path) -> None:
    path = two_streams().write(tmp_path / 't.sqlite', drop='ThreadNames')

    with pytest.raises(ts.TraceError, match='ThreadNames'):
        split(path)
    assert [row['thread'] for row in split(path, '')['rows']] == ['', '']


@pytest.mark.parametrize(
    'table', ['CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_RUNTIME', 'StringIds']
)
def test_a_missing_table_is_an_error_that_names_it(tmp_path: Path, table: str) -> None:
    path = two_streams().write(tmp_path / 't.sqlite', drop=table)

    with pytest.raises(ts.TraceError, match=f'no table {table}'):
        split(path)


def test_a_missing_column_is_an_error_that_names_it(tmp_path: Path) -> None:
    path = two_streams().write(tmp_path / 't.sqlite')
    with sqlite3.connect(path) as db:
        db.execute('ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL RENAME COLUMN graphNodeId TO nodeId')

    with pytest.raises(ts.TraceError, match='CUPTI_ACTIVITY_KIND_KERNEL has no column graphNodeId'):
        split(path)


def test_another_major_schema_version_is_refused(tmp_path: Path) -> None:
    path = two_streams().write(tmp_path / 't.sqlite', version='4.0.0')

    with pytest.raises(ts.TraceError, match=r'export schema 4\.0\.0'):
        split(path)


def test_an_nsys_report_is_exported_first(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    two_streams().write(tmp_path / 'prepared.sqlite')
    report = tmp_path / 'run.nsys-rep'
    report.write_bytes(b'')
    nsys = tmp_path / 'nsys'
    nsys.write_text(
        '#!/bin/sh\n'
        f'echo "$@" > {tmp_path}/argv\n'
        f'cp {tmp_path}/prepared.sqlite {tmp_path}/run.sqlite\n'
    )
    nsys.chmod(nsys.stat().st_mode | stat.S_IXUSR)

    assert ts.main([str(report), '--nsys', str(nsys)]) == 0

    assert (tmp_path / 'argv').read_text().split() == [
        'export', '--type', 'sqlite', '--force-overwrite', 'true',
        '--output', str(tmp_path / 'run.sqlite'), str(report),
    ]  # fmt: skip
    assert json.loads(capsys.readouterr().out)['schema_version'] == '3.29.0'


def test_the_table_gives_milliseconds_a_call_and_shares(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    path = two_streams().write(tmp_path / 't.sqlite')

    assert ts.main([str(path), '--table']) == 0

    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith('gpu-model-a'))
    # 2 calls: wall 3900 / 2 ms, then queued, start, kernels, gaps and tail as shares of the wall
    assert line.split()[1:] == ['7', '2', '2', '1950.000', '17.9', '30.8', '28.2', '7.7', '15.4']


def test_a_failed_export_says_what_nsys_said(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    nsys = tmp_path / 'nsys'
    nsys.write_text('#!/bin/sh\necho "cannot read the report"\nexit 3\n')
    nsys.chmod(nsys.stat().st_mode | stat.S_IXUSR)
    report = tmp_path / 'run.nsys-rep'
    report.write_bytes(b'')

    assert ts.main([str(report), '--nsys', str(nsys)]) == 1

    assert 'cannot read the report' in capsys.readouterr().err


def test_a_failure_is_one_line_on_stderr(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert ts.main([str(tmp_path / 'absent.sqlite')]) == 1

    assert capsys.readouterr().err.startswith('trace_split: ')
