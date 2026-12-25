"""Where the time of each thread of a process goes: on a CPU, waiting for one, or blocked.

    thread_time.py --pid PID [--seconds S] [--interval I] [--record FILE] [--table]
    thread_time.py --container NAME ...                       the main process of a container
    thread_time.py --from FILE [--row ROWS.jsonl LABEL] [--table]     report recorded samples

The process and the processes it started before the first sample are read: a container's main process
is often only an init. Sampling ends after ``--seconds``, or on SIGINT or SIGTERM. Without
``--seconds`` and ``--record`` it lasts 10 s. ``--interval`` adds samples between the first and the
last one, so a thread that ends inside the window is still counted. ``--row`` keeps only the samples
inside the measured window of the last row of that label.

The fields read, per thread:

* ``/proc/<pid>/task/<tid>/schedstat``: nanoseconds on a CPU and nanoseconds waiting on a run queue
  (kernel documentation, ``Documentation/scheduler/sched-stats.rst``, "/proc/<pid>/schedstat");
* ``/proc/<pid>/task/<tid>/stat``: the name (field 2, cut to 15 characters) and the start time
  (field 22), and ``ppid`` (field 4) to find the child processes (``proc(5)``).

Blocked is the rest of the time the thread was seen: it slept, waited for a lock or I/O, or had no work.
The numbers cannot tell what a thread did while it ran: one that spins while it waits for the card
counts as running. A thread still on a run queue at a sample has that wait counted at a later sample,
and the running time of a thread that is on a CPU is as old as the last scheduler tick.
"""

from __future__ import annotations

import argparse
import itertools
import json
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


Report = dict[str, Any]
DEFAULT_SECONDS = 10.0


@dataclass(frozen=True)
class Thread:
    """One thread at one sample; ``tid`` and ``start`` together name it."""

    tid: int
    start: int
    name: str
    run_ns: int
    wait_ns: int


@dataclass(frozen=True)
class Snapshot:
    unix_ms: int
    mono_ns: int
    threads: list[Thread]


def parse_stat(text: str) -> tuple[str, int, int]:
    """``(name, ppid, start time)`` of a ``stat`` line; the name may hold spaces and parentheses."""
    head, _, tail = text.rpartition(')')
    fields = tail.split()  # fields[0] is field 3 of proc(5)
    return head.partition('(')[2], int(fields[1]), int(fields[19])


def parse_schedstat(text: str) -> tuple[int, int]:
    """``(running ns, waiting on a run queue ns)`` of a ``schedstat`` line."""
    running, waiting, _ = text.split()
    return int(running), int(waiting)


def process_tree(proc: Path, root: int) -> list[int]:
    """``root`` and every process below it."""
    if not (proc / str(root)).is_dir():
        msg = f'no process {root}'
        raise ValueError(msg)
    children: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            ppid = parse_stat((entry / 'stat').read_text(errors='replace'))[1]
        except (FileNotFoundError, ProcessLookupError):
            continue
        children.setdefault(ppid, []).append(int(entry.name))
    tree = [root]
    for pid in tree:  # the list grows while it is walked
        tree += sorted(children.get(pid, []))
    return tree


def read_thread(task: Path) -> Thread:
    name, _, start = parse_stat((task / 'stat').read_text(errors='replace'))
    run_ns, wait_ns = parse_schedstat((task / 'schedstat').read_text())
    return Thread(int(task.name), start, name, run_ns, wait_ns)


def read_snapshot(proc: Path, pids: list[int]) -> Snapshot:
    """The threads alive now; one that ends while it is read is left out."""
    unix_ms, mono_ns = time.time_ns() // 1_000_000, time.monotonic_ns()
    threads = []
    for pid in pids:
        try:
            tasks = sorted((proc / str(pid) / 'task').iterdir(), key=lambda t: int(t.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
        for task in tasks:
            try:
                threads.append(read_thread(task))
            except (FileNotFoundError, ProcessLookupError):
                continue
    return Snapshot(unix_ms, mono_ns, threads)


def dump(snapshot: Snapshot) -> str:
    return json.dumps(asdict(snapshot), separators=(',', ':'))


def load(path: Path) -> list[Snapshot]:
    snapshots = []
    for line in path.read_text().splitlines():
        data = json.loads(line)
        threads = [Thread(**t) for t in data['threads']]
        snapshots.append(Snapshot(data['unix_ms'], data['mono_ns'], threads))
    return snapshots


def row_window(rows: Path, label: str) -> tuple[int, int]:
    """The measured window, in unix ms, of the last row of ``label``."""
    found = [
        row
        for line in rows.read_text().splitlines()
        if line.strip() and (row := json.loads(line)).get('label') == label
    ]
    if not found:
        msg = f'{rows.name}: no row {label}'
        raise ValueError(msg)
    return found[-1]['window_start_unix_ms'], found[-1]['window_end_unix_ms']


def window_of(snapshots: list[Snapshot], start_ms: int, end_ms: int) -> list[Snapshot]:
    return [s for s in snapshots if start_ms <= s.unix_ms <= end_ms]


@dataclass
class Totals:
    """Thread-seconds in nanoseconds: ``span`` is how long the threads were watched."""

    run: int = 0
    wait: int = 0
    span: int = 0

    def add(self, run: int, wait: int, span: int) -> None:
        self.run += run
        self.wait += wait
        self.span += span

    def figures(self) -> Report:
        blocked = max(self.span - self.run - self.wait, 0)
        parts = {'running': self.run, 'waiting': self.wait, 'blocked': blocked}
        seconds = {f'{key}_s': round(ns / 1e9, 4) for key, ns in parts.items()}
        shares = {
            f'{key}_share': round(ns / self.span, 4) if self.span else 0.0
            for key, ns in parts.items()
        }
        return {**seconds, **shares}


def summarize(snapshots: list[Snapshot]) -> Report:
    """What each thread name gained between the first and the last sample, sorted by running time."""
    if len(snapshots) < 2:
        msg = 'a window needs two samples'
        raise ValueError(msg)
    groups: dict[str, Totals] = {}
    members: dict[str, set[tuple[int, int]]] = {}
    total = Totals()
    for before, after in itertools.pairwise(snapshots):
        old = {(t.tid, t.start): t for t in before.threads}
        span = after.mono_ns - before.mono_ns
        for thread in after.threads:
            key = (thread.tid, thread.start)
            if (prior := old.get(key)) is None:
                continue
            run, wait = thread.run_ns - prior.run_ns, thread.wait_ns - prior.wait_ns
            groups.setdefault(thread.name, Totals()).add(run, wait, span)
            members.setdefault(thread.name, set()).add(key)
            total.add(run, wait, span)
    threads = [
        {'name': name, 'count': len(members[name]), **figures.figures()}
        for name, figures in groups.items()
    ]
    wanted = total.run + total.wait
    return {
        'window_s': round((snapshots[-1].mono_ns - snapshots[0].mono_ns) / 1e9, 3),
        'samples': len(snapshots),
        'total': total.figures(),
        'cpu_wait_share': round(total.wait / wanted, 4) if wanted else None,
        'threads': sorted(threads, key=lambda t: (-t['running_s'], t['name'])),
    }


def table(report: Report, top: int | None = None) -> list[str]:
    """The threads of a report as text, the busiest first."""
    lines = [
        (
            f'{"thread":16} {"n":>3} {"run s":>8} {"run %":>6} {"wait s":>8} {"wait %":>6} '
            f'{"blocked s":>9} {"blocked %":>9}'
        )
    ]
    lines += [
        f'{t["name"]:16} {t["count"]:3} {t["running_s"]:8.2f} {100 * t["running_share"]:6.1f} '
        f'{t["waiting_s"]:8.2f} {100 * t["waiting_share"]:6.1f} '
        f'{t["blocked_s"]:9.2f} {100 * t["blocked_share"]:9.1f}'
        for t in report['threads'][:top]
    ]
    share = report['cpu_wait_share']
    waited = '-' if share is None else f'{100 * share:.1f} %'
    lines.append(f'window {report["window_s"]:.1f} s, waiting share of the CPU wanted: {waited}')
    return lines


def container_pid(name: str) -> int:
    """The host process id of a container's main process (``docker inspect``)."""
    docker = shutil.which('docker')
    if docker is None:
        msg = 'docker is not installed'
        raise ValueError(msg)
    found = subprocess.run(  # nosec B603  fixed argv without a shell; the name is one argument
        [docker, 'inspect', '--format', '{{.State.Pid}}', '--', name],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    pid = int(found.stdout.strip() or 0) if found.returncode == 0 else 0
    if pid <= 0:
        msg = f'no running container {name}'
        raise ValueError(msg)
    return pid


def sample(
    pid: int, seconds: float | None, interval: float | None, record: Path | None, proc: Path
) -> list[Snapshot]:
    """Samples from now until ``seconds`` pass or a signal ends the run."""
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    pids = process_tree(proc, pid)
    deadline = None if seconds is None else time.monotonic() + seconds
    snapshots: list[Snapshot] = []
    out = record.open('w') if record else None
    try:
        while True:
            snapshots.append(read_snapshot(proc, pids))
            if out:
                out.write(dump(snapshots[-1]) + '\n')
                out.flush()
            left = None if deadline is None else deadline - time.monotonic()
            if stop.is_set() or (left is not None and left <= 0) or not snapshots[-1].threads:
                return snapshots
            waits = [w for w in (interval, left) if w is not None]
            stop.wait(min(waits) if waits else None)
    finally:
        if out:
            out.close()


def positive(text: str) -> float:
    value = float(text)
    if not value > 0:
        msg = f'must be above 0: {text}'
        raise argparse.ArgumentTypeError(msg)
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--pid', type=int)
    source.add_argument('--container', metavar='NAME')
    source.add_argument('--from', dest='samples', type=Path, metavar='FILE')
    parser.add_argument('--seconds', type=positive)
    parser.add_argument('--interval', type=positive)
    parser.add_argument('--record', type=Path, help='write the samples here and print no report')
    parser.add_argument('--row', nargs=2, metavar=('ROWS', 'LABEL'), help='with --from')
    parser.add_argument('--table', action='store_true', help='text instead of JSON')
    args = parser.parse_args(argv)
    if args.row and not args.samples:
        parser.error('--row needs --from')
    return args


def run(args: argparse.Namespace, proc: Path) -> list[str]:
    """The lines to print."""
    if args.samples:
        snapshots = load(args.samples)
        if args.row:
            snapshots = window_of(snapshots, *row_window(Path(args.row[0]), args.row[1]))
    else:
        pid = container_pid(args.container) if args.container else args.pid
        seconds = args.seconds
        if seconds is None and args.record is None:
            seconds = DEFAULT_SECONDS
        snapshots = sample(pid, seconds, args.interval, args.record, proc)
        if args.record:
            return []
    report = summarize(snapshots)
    return table(report) if args.table else [json.dumps(report)]


def main(argv: list[str] | None = None) -> int:
    try:
        lines = run(parse_args(argv), Path('/proc'))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write(f'thread_time: {exc}\n')
        return 1
    sys.stdout.write(''.join(f'{line}\n' for line in lines))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
