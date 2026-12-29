"""Where the wall time of a model call goes, from a traced run: card work, gaps between kernels, host time.

    trace_split.py REPORT [--thread-prefix P] [--table] [--pair-by-order] [--nsys PATH]

REPORT is the ``.nsys-rep`` that ``scripts/bench/nsys_photo.py`` leaves (it must be traced with
``--cuda-graph-trace=node``), or an SQLite export of it. A report is exported next to itself first
(``nsys export``, Nsight Systems User Guide, "CLI Export Command Switch Options"). No card is used.

A call is what one thread waits for at once: the graph replays on one stream that the same wait ends.
The wait of a replay is the first synchronize call of the thread that launched it which returns after
the replay's last kernel and *follows* the replay: a ``cuEventSynchronize`` on an event that thread
recorded on the replay's stream after the launch (the export links the two by ``eventSyncId``), a
``cuStreamSynchronize`` of that stream, or a ``cuCtxSynchronize``. ``--pair-by-order`` drops the
"follows" condition, for an export without the event tables; a short unrelated wait can then be taken
for a replay's own. Per thread and stream the calls' wall time, from the first launch call to
the return of the wait, is split into parts that add up to it:

* ``queued``: before the first kernel, while the stream still ran earlier work (card time);
* ``start``: the rest of the time before the first kernel (the launch and the card's pick-up);
* ``kernels``: at least one kernel of the call ran;
* ``gaps``: between the call's first and last kernel with none of them running (copy and memory set
  nodes count here, and so does time the card gave to another stream);
* ``tail``: after the last kernel, to the return of the wait (copies out, the wake of the thread).

With two batches in flight the walls of two calls overlap, so they do not add up to the run's time.
Kernels that no graph launched (TensorRT's, for one) are only summed, under "outside graphs".
Node tracing adds time to each node: use the shares, not the totals. Warm-up replays are included.

Tables and columns: Nsight Systems Analysis Guide, "SQLite Schema Reference" and "Serialized Process
and Thread Identifiers" (https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html). The
correlation id of a kernel is that of the driver call that launched it (CUPTI, CUpti_ActivityKernel9,
https://docs.nvidia.com/cupti/api/structCUpti__ActivityKernel9.html).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from bisect import bisect_left, bisect_right
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Iterable


Report = dict[str, Any]
Interval = tuple[int, int]
Stream = tuple[int, int, int]  # device, context, stream
SCHEMA_MAJOR = '3'
DEFAULT_PREFIX = 'm'  # the engine's model runner threads, m<NN>-<model> (gpu_runtime/src/runner.rs)
TRACE_DUMP_SECONDS = 900
WAITS = frozenset({'cuEventSynchronize', 'cuStreamSynchronize', 'cuCtxSynchronize'})
# the driver's symbol variants of one function: per-thread default stream, versioned
API_SUFFIX = re.compile(r'(_ptsz|_ptds|_v\d+)+$')
EVENT_QUERIES = {
    'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION': (
        'SELECT deviceId, contextId, streamId, correlationId, globalPid, eventSyncId '
        'FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION'
    ),
    'CUPTI_ACTIVITY_KIND_CUDA_EVENT': (
        'SELECT deviceId, contextId, streamId, correlationId, globalPid, eventSyncId '
        'FROM CUPTI_ACTIVITY_KIND_CUDA_EVENT'
    ),
}
EVENT_TABLES = tuple(EVENT_QUERIES)
EVENT_COLUMNS = ('deviceId', 'contextId', 'streamId', 'correlationId', 'globalPid', 'eventSyncId')
PARTS = ('queued_ms', 'start_ms', 'kernel_ms', 'gap_ms', 'tail_ms')
COLUMNS = {
    'META_DATA_EXPORT': ('name', 'value'),
    'StringIds': ('id', 'value'),
    'CUPTI_ACTIVITY_KIND_RUNTIME': ('start', 'end', 'globalTid', 'correlationId', 'nameId'),
    'CUPTI_ACTIVITY_KIND_KERNEL': (
        'start', 'end', 'deviceId', 'contextId', 'streamId', 'correlationId', 'globalPid',
        'graphNodeId',
    ),
    'ThreadNames': ('nameId', 'globalTid'),
    **dict.fromkeys(EVENT_TABLES, EVENT_COLUMNS),
}  # fmt: skip


class TraceError(ValueError):
    """The export cannot be read, or holds nothing to split."""


@dataclass(frozen=True)
class Call:
    """One driver API call on the host."""

    pid: int
    tid: int
    correlation: int
    name: str
    start: int
    end: int


@dataclass(frozen=True)
class Kernel:
    pid: int
    correlation: int
    stream: Stream
    start: int
    end: int
    in_graph: bool


@dataclass(frozen=True)
class EventRow:
    """A row of the synchronization or of the event record table."""

    stream: Stream
    correlation: int
    sync_id: int | None


@dataclass(frozen=True)
class Export:
    version: str
    calls: list[Call]
    kernels: list[Kernel]
    threads: dict[tuple[int, int], str]
    # by (pid, correlation id of the wait) and (pid, event sync id); None when pairing by order
    syncs: dict[tuple[int, int], EventRow] | None
    records: dict[tuple[int, int], EventRow]


def process_and_thread(global_id: int) -> tuple[int, int]:
    """``(pid, tid)`` of a serialized ``globalTid`` or ``globalPid``."""
    return global_id // 0x1000000 % 0x1000000, global_id % 0x1000000


def check_tables(db: sqlite3.Connection, tables: Iterable[str]) -> None:
    for table in tables:
        have = {row[1] for row in db.execute('SELECT * FROM pragma_table_info(?)', (table,))}
        if not have:
            msg = f'no table {table} in the export'
            raise TraceError(msg)
        for column in COLUMNS[table]:
            if column not in have:
                msg = f'table {table} has no column {column}'
                raise TraceError(msg)


def schema_version(db: sqlite3.Connection) -> str:
    """The export's schema version; another major version changes what the queries mean."""
    query = "SELECT value FROM META_DATA_EXPORT WHERE name = 'EXPORT_SCHEMA_VERSION'"
    found = db.execute(query).fetchone()
    version = str(found[0]) if found else 'unknown'
    if version.split('.')[0] != SCHEMA_MAJOR:
        msg = f'export schema {version}, this reads major version {SCHEMA_MAJOR}'
        raise TraceError(msg)
    return version


def read_calls(db: sqlite3.Connection) -> list[Call]:
    query = (
        'SELECT r.globalTid, r.correlationId, s.value, r.start, r."end" '
        'FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId '
        'WHERE r.correlationId IS NOT NULL AND r.globalTid IS NOT NULL ORDER BY r.start'
    )
    return [
        Call(*process_and_thread(gtid), corr, API_SUFFIX.sub('', name), start, end)
        for gtid, corr, name, start, end in db.execute(query)
    ]


def read_kernels(db: sqlite3.Connection) -> list[Kernel]:
    query = (
        'SELECT globalPid, correlationId, deviceId, contextId, streamId, start, "end", graphNodeId '
        'FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start'
    )
    return [
        Kernel(process_and_thread(gpid or 0)[0], corr, (dev, ctx, stream), start, end, bool(node))
        for gpid, corr, dev, ctx, stream, start, end, node in db.execute(query)
    ]


def read_events(db: sqlite3.Connection, table: str) -> list[tuple[int, EventRow]]:
    """``(pid, row)`` of one of the two event tables."""
    return [
        (process_and_thread(gpid or 0)[0], EventRow((dev, ctx, stream), corr, sync_id))
        for dev, ctx, stream, corr, gpid, sync_id in db.execute(EVENT_QUERIES[table])
    ]


def read_threads(db: sqlite3.Connection, *, required: bool) -> dict[tuple[int, int], str]:
    if (
        not required
        and not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'ThreadNames'").fetchone()
    ):
        return {}
    check_tables(db, ['ThreadNames'])
    query = 'SELECT t.globalTid, s.value FROM ThreadNames t JOIN StringIds s ON s.id = t.nameId'
    return {process_and_thread(gtid): name for gtid, name in db.execute(query)}


def read_export(path: Path, prefix: str, *, by_order: bool = False) -> Export:
    """The rows the split needs. Thread names are needed only to select by ``prefix``."""
    if not path.is_file():
        msg = f'no file {path}'
        raise TraceError(msg)
    with closing(sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True)) as db:
        check_tables(db, [t for t in COLUMNS if t not in ('ThreadNames', *EVENT_TABLES)])
        version = schema_version(db)
        syncs = None
        records: dict[tuple[int, int], EventRow] = {}
        if not by_order:
            try:
                check_tables(db, EVENT_TABLES)
            except TraceError as exc:
                msg = f'{exc}; trace with --cuda-event-trace=true, or use --pair-by-order'
                raise TraceError(msg) from exc
            waited, recorded = (read_events(db, table) for table in EVENT_TABLES)
            syncs = {(pid, row.correlation): row for pid, row in waited}
            records = {(pid, row.sync_id): row for pid, row in recorded if row.sync_id}
        threads = read_threads(db, required=bool(prefix))
        return Export(version, read_calls(db), read_kernels(db), threads, syncs, records)


def merged(intervals: Iterable[Interval]) -> list[Interval]:
    """The union of the intervals, as disjoint intervals in order."""
    out: list[Interval] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def covered(union: list[Interval], start: int, end: int) -> int:
    """How much of ``start..end`` the disjoint intervals cover."""
    first = bisect_right(union, start, key=lambda i: i[1])
    last = bisect_left(union, end, key=lambda i: i[0])
    return sum(max(min(b, end) - max(a, start), 0) for a, b in union[first:last])


@dataclass(frozen=True)
class Replay:
    launch: Call
    wait: Call
    kernels: list[Kernel]


def waits_by_thread(calls: list[Call]) -> dict[tuple[int, int], list[Call]]:
    out: dict[tuple[int, int], list[Call]] = {}
    for call in calls:
        if call.name in WAITS:
            out.setdefault((call.pid, call.tid), []).append(call)
    for waits in out.values():
        waits.sort(key=lambda w: w.end)
    return out


def follows(
    export: Export,
    calls: dict[tuple[int, int], Call],
    wait: Call,
    launch: Call,
    streams: set[Stream],
) -> bool:
    """Whether ``wait`` waits for work queued after ``launch``, on the replay's stream."""
    if export.syncs is None or wait.name == 'cuCtxSynchronize':
        return True
    sync = export.syncs.get((wait.pid, wait.correlation))
    if sync is None:
        return False
    if wait.name == 'cuStreamSynchronize':
        return sync.stream in streams
    record = export.records.get((wait.pid, sync.sync_id or 0))
    if record is None or record.stream not in streams:
        return False
    recorded = calls.get((wait.pid, record.correlation))
    return recorded is not None and recorded.tid == launch.tid and recorded.start >= launch.start


def pair_replays(export: Export) -> tuple[list[Replay], Report]:
    """Each graph launch with its kernels and its wait, and how many could not be paired."""
    calls: dict[tuple[int, int], Call] = {}
    for call in export.calls:
        calls.setdefault((call.pid, call.correlation), call)
    graphs: dict[tuple[int, int], list[Kernel]] = {}
    for kernel in export.kernels:
        if kernel.in_graph:
            graphs.setdefault((kernel.pid, kernel.correlation), []).append(kernel)
    waits = waits_by_thread(export.calls)
    replays: list[Replay] = []
    skipped = {'no_launch_call': 0, 'no_wait': 0}
    for key, kernels in graphs.items():
        launch = calls.get(key)
        if launch is None:
            skipped['no_launch_call'] += 1
            continue
        mine = waits.get((launch.pid, launch.tid), [])
        streams = {k.stream for k in kernels}
        last = max(k.end for k in kernels)
        later = range(bisect_left(mine, last, key=lambda w: w.end), len(mine))
        for wait in (mine[at] for at in later):
            if wait.start >= launch.start and follows(export, calls, wait, launch, streams):
                replays.append(Replay(launch, wait, kernels))
                break
        else:
            skipped['no_wait'] += 1
    return replays, skipped


def split_call(replays: list[Replay], stream_busy: list[Interval]) -> dict[str, int]:
    """The parts, in ns, of the replays that one wait ends."""
    kernels = [k for replay in replays for k in replay.kernels]
    launched = min(replay.launch.start for replay in replays)
    first, last = min(k.start for k in kernels), max(k.end for k in kernels)
    busy = sum(end - start for start, end in merged((k.start, k.end) for k in kernels))
    queued = covered(stream_busy, launched, first)
    done = replays[0].wait.end
    return {
        'wall_ms': done - launched,
        'queued_ms': queued,
        'start_ms': first - launched - queued,
        'kernel_ms': busy,
        'gap_ms': last - first - busy,
        'tail_ms': done - last,
    }


def split_replays(export: Export, replays: list[Replay]) -> list[Report]:
    """Per thread and stream, the summed parts of its calls, the longest wall first."""
    on_stream: dict[tuple[int, Stream], list[Interval]] = {}
    for kernel in export.kernels:
        on_stream.setdefault((kernel.pid, kernel.stream), []).append((kernel.start, kernel.end))
    busy = {key: merged(intervals) for key, intervals in on_stream.items()}
    calls: dict[tuple[int, int, Stream, int], list[Replay]] = {}
    for replay in replays:
        stream = min(replay.kernels, key=lambda k: k.start).stream
        key = (replay.launch.pid, replay.launch.tid, stream, replay.wait.correlation)
        calls.setdefault(key, []).append(replay)
    rows: dict[tuple[int, int, Stream], Report] = {}
    for (pid, tid, stream, _), group in calls.items():
        row = rows.setdefault(
            (pid, tid, stream),
            {'thread': export.threads.get((pid, tid), ''), 'tid': tid, 'stream': stream[2],
             'calls': 0, 'replays': 0, 'wall_ms': 0, **dict.fromkeys(PARTS, 0)},
        )  # fmt: skip
        row['calls'] += 1
        row['replays'] += len(group)
        for part, ns in split_call(group, busy[pid, stream]).items():
            row[part] += ns
    for row in rows.values():
        for part in ('wall_ms', *PARTS):
            row[part] /= 1e6
    return sorted(rows.values(), key=lambda r: (-r['wall_ms'], r['tid'], r['stream']))


def outside_graphs(export: Export) -> list[Report]:
    """Kernels no graph launched, per launching thread and stream."""
    launches = {(c.pid, c.correlation): c.tid for c in export.calls}
    found: dict[tuple[int, int, int], list[int]] = {}
    for kernel in export.kernels:
        tid = launches.get((kernel.pid, kernel.correlation))
        if not kernel.in_graph and tid is not None:
            key = (kernel.pid, tid, kernel.stream[2])
            found.setdefault(key, []).append(kernel.end - kernel.start)
    return [
        {'thread': export.threads.get((pid, tid), ''), 'tid': tid, 'stream': stream,
         'kernels': len(times), 'kernel_ms': sum(times) / 1e6}
        for (pid, tid, stream), times in sorted(found.items())
    ]  # fmt: skip


def split(export: Export, prefix: str) -> Report:
    """The split of the threads whose name starts with ``prefix``."""
    replays, skipped = pair_replays(export)
    rows = split_replays(export, replays)
    wanted = [row for row in rows if row['thread'].startswith(prefix)]
    outside = [row for row in outside_graphs(export) if row['thread'].startswith(prefix)]
    if not wanted and not outside:
        names = sorted({row['thread'] for row in rows})
        msg = (
            f'no thread named {prefix!r} has a kernel; threads with graph calls: {names}. '
            f'Graph replays without a wait: {skipped["no_wait"]}; was the run traced with '
            '--cuda-graph-trace=node?'
        )
        raise TraceError(msg)
    return {
        'schema_version': export.version,
        'pairing': 'order' if export.syncs is None else 'events',
        'rows': wanted,
        'outside_graphs': outside,
        'skipped': skipped,
    }


def table(report: Report) -> list[str]:
    """Wall ms a call and each part's share of the wall."""
    heads = ('queued %', 'start %', 'kernels %', 'gaps %', 'tail %')
    lines = [
        f'{"thread":24} {"stream":>6} {"calls":>6} {"replays":>7} {"wall ms":>9} '
        + ' '.join(f'{h:>9}' for h in heads)
    ]
    for row in report['rows']:
        wall = row['wall_ms']
        shares = ' '.join(f'{100 * row[p] / wall if wall else 0:9.1f}' for p in PARTS)
        lines.append(
            f'{row["thread"] or row["tid"]!s:24} {row["stream"]:6} {row["calls"]:6} '
            f'{row["replays"]:7} {wall / row["calls"]:9.3f} {shares}'
        )
    lines += [
        f'outside graphs: {row["thread"] or row["tid"]} stream {row["stream"]}: '
        f'{row["kernels"]} kernels, {row["kernel_ms"]:.3f} ms'
        for row in report['outside_graphs']
    ]
    skipped = report['skipped']
    lines.append(
        f'waits paired by {report["pairing"]}; replays not split: {skipped["no_wait"]} without a wait, '
        f'{skipped["no_launch_call"]} without a launch call'
    )
    return lines


def export_report(report: Path, nsys: str | None) -> Path:
    """The SQLite export of ``report``, written next to it."""
    found = shutil.which(nsys or 'nsys')
    if found is None:
        msg = f'no nsys at {nsys or "PATH"}; give --nsys, or an SQLite export instead of the report'
        raise TraceError(msg)
    out = report.with_suffix('.sqlite')
    done = subprocess.run(  # nosec B603  fixed argv without a shell; the paths are single arguments
        [found, 'export', '--type', 'sqlite', '--force-overwrite', 'true', '--output', str(out),
         str(report)],
        capture_output=True,
        text=True,
        errors='replace',
        check=False,
        timeout=TRACE_DUMP_SECONDS,
    )  # fmt: skip
    if done.returncode:
        said = ' '.join(f'{done.stdout} {done.stderr}'.split())[-500:]
        msg = f'nsys export ended with {done.returncode}: {said}'
        raise TraceError(msg)
    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('report', type=Path, help='.nsys-rep, or its SQLite export')
    parser.add_argument(
        '--thread-prefix',
        default=DEFAULT_PREFIX,
        help="'' takes every thread (default: %(default)s)",
    )
    parser.add_argument('--table', action='store_true', help='text instead of JSON')
    parser.add_argument(
        '--pair-by-order', action='store_true', help='do not use the event tables to find a wait'
    )
    parser.add_argument('--nsys', help='the nsys to export with (default: the one on PATH)')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        path = args.report
        if path.suffix == '.nsys-rep':
            path = export_report(path, args.nsys)
        export = read_export(path, args.thread_prefix, by_order=args.pair_by_order)
        report = split(export, args.thread_prefix)
    except (OSError, TraceError, sqlite3.Error, subprocess.SubprocessError) as exc:
        sys.stderr.write(f'trace_split: {exc}\n')
        return 1
    lines = table(report) if args.table else [json.dumps(report)]
    sys.stdout.write(''.join(f'{line}\n' for line in lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
