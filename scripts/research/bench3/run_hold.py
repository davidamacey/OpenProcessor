"""Run one hold of the three-stack bed: the A B C C B A order twice over a plan's rows (plan 05 section 5.4).

The coordinator wraps the call in the host lock, inside a booked window:

    artifacts_local/speed_1113/tools/oplock.sh exclusive 600 \\
        .venv/bin/python -m scripts.research.bench3.run_hold --plan <plan.json>

A plan is JSON: ``date``, ``gpu_index``, ``gpu_bus_id``, ``evidence`` (image digests, commits, hashes, command line:
copied into the summary) and ``rows``, each with ``row_id``, ``kind`` (photo, model, video, accuracy), ``level``,
``unit``, ``set_name``, ``set_sha256_list``, ``warmup_s``, ``timeout_s`` and ``commands``, one argv per stack.
A command prints a JSON line ``{"value": <number>, "unit": "..."}`` last on stdout. Warm-up runs the command with
the environment variable ``BENCH3_WARMUP=1`` set, and its output is discarded.

Per pass: the 1-minute load and the clock reasons are read before and after; a pass with load above 8 or an active
power or thermal reason is void and run again (at most ``--max-reruns`` times). A stack whose valid passes spread
more than 10 % is void in the summary. Nothing here changes a stack. Rows go to ``rows.jsonl`` and the summary to
``hold_summary.json`` under ``--out``, always below ``artifacts_local/``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from scripts.research.bench3 import paths, rules


DEFAULT_MAX_RERUNS = 2
WARM_ENV = 'BENCH3_WARMUP'


class PassFailedError(RuntimeError):
    """A command exit, an unreadable result or a device mismatch: the hold stops, nothing is guessed."""


class Host(Protocol):
    def load1(self) -> float: ...
    def clocks(self) -> str: ...
    def gpu_bus_id(self, index: int) -> str: ...
    def monotonic(self) -> float: ...
    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> tuple[int, str]: ...


@dataclass(frozen=True)
class RowSpec:
    row_id: str
    kind: str
    level: str
    unit: str
    commands: dict[str, list[str]]
    set_name: str = ''
    set_sha256_list: str = ''
    warmup_s: float = 30.0
    timeout_s: float = 600.0


@dataclass(frozen=True)
class Plan:
    date: str
    gpu_index: int
    gpu_bus_id: str
    rows: list[RowSpec]
    evidence: dict[str, Any] = field(default_factory=dict)


class RealHost:
    """The machine: /proc/loadavg, nvidia-smi and subprocesses pinned to the plan's card."""

    def __init__(self, gpu_index: int) -> None:
        self.env = {
            **os.environ,
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES': str(gpu_index),
        }
        self.gpu_index = gpu_index

    def load1(self) -> float:
        return float(Path('/proc/loadavg').read_text().split()[0])

    def clocks(self) -> str:
        done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; a plan command is the coordinator's own
            ['nvidia-smi', '-i', str(self.gpu_index), '-q', '-d', 'CLOCK,PERFORMANCE'],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return done.stdout

    def gpu_bus_id(self, index: int) -> str:
        done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; a plan command is the coordinator's own
            ['nvidia-smi', f'--id={index}', '--query-gpu=pci.bus_id', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
        return done.stdout.strip()

    def monotonic(self) -> float:
        return time.monotonic()

    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> tuple[int, str]:
        env = {**self.env, WARM_ENV: '1'} if warmup else self.env
        try:
            done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell; a plan command is the coordinator's own
                argv, capture_output=True, text=True, timeout=timeout_s, env=env, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise PassFailedError(f'{argv[0]} timed out after {timeout_s:g}s') from exc
        return done.returncode, done.stdout


def load_plan(path: Path) -> Plan:
    raw = json.loads(path.read_text())
    rows = []
    for r in raw['rows']:
        for stack in r['commands']:
            rules.known_stack(stack)
        rows.append(
            RowSpec(
                row_id=r['row_id'],
                kind=r['kind'],
                level=r['level'],
                unit=r['unit'],
                commands=r['commands'],
                set_name=r.get('set_name', ''),
                set_sha256_list=r.get('set_sha256_list', ''),
                warmup_s=float(r.get('warmup_s', 30.0)),
                timeout_s=float(r.get('timeout_s', 600.0)),
            )
        )
    return Plan(
        date=raw['date'],
        gpu_index=int(raw['gpu_index']),
        gpu_bus_id=raw['gpu_bus_id'],
        rows=rows,
        evidence=raw.get('evidence', {}),
    )


def _parse_value(stdout: str, stack: str) -> float:
    for line in reversed(stdout.strip().splitlines()):
        try:
            return float(json.loads(line)['value'])
        except (ValueError, KeyError, TypeError):
            continue
    raise PassFailedError(f'stack {stack}: no {{"value": ...}} line in the output')


def _warm(host: Host, row: RowSpec, stack: str) -> None:
    started = host.monotonic()
    while True:
        code, _ = host.run(row.commands[stack], row.timeout_s, warmup=True)
        if code != 0:
            raise PassFailedError(f'stack {stack}: warm-up exited {code}')
        if host.monotonic() - started >= row.warmup_s:
            return


def _measure(host: Host, row: RowSpec, stack: str, pass_index: int, attempt: int) -> dict[str, Any]:
    load_start = host.load1()
    before = host.clocks()
    code, stdout = host.run(row.commands[stack], row.timeout_s)
    if code != 0:
        raise PassFailedError(f'stack {stack}: exited {code} on pass {pass_index}')
    value = _parse_value(stdout, stack)
    after = host.clocks()
    load_end = host.load1()
    return {
        'row_id': row.row_id,
        'kind': row.kind,
        'level': row.level,
        'stack': stack,
        'pass_index': pass_index,
        'attempt': attempt,
        'value': value,
        'unit': row.unit,
        'load_start': load_start,
        'load_end': load_end,
        'clocks_before': before,
        'clocks_after': after,
        'void': rules.void_reason(
            load_start=load_start, load_end=load_end, clocks_before=before, clocks_after=after
        ),
        'private': rules.is_private(row.kind, stack),
        'command': row.commands[stack],
        'set_name': row.set_name,
        'set_sha256_list': row.set_sha256_list,
    }


def _stack_summary(values: list[float], expected: int, private: bool) -> dict[str, Any]:
    void = None
    if len(values) < expected:
        void = f'only {len(values)} of {expected} passes were valid'
    elif values:
        void = rules.spread_void(values)
    return {
        'values': values,
        'mean': fmean(values) if values else None,
        'spread': rules.spread(values) if values else None,
        'void': void,
        'private': private,
    }


def run_row(host: Host, row: RowSpec, sink: Any, repeats: int, max_reruns: int) -> dict[str, Any]:
    stacks = [s for s in rules.STACKS if s in row.commands]
    order = [s for s in rules.hold_order(repeats) if s in stacks]
    warmed: set[str] = set()
    valid: dict[str, list[float]] = {s: [] for s in stacks}
    for pass_index, stack in enumerate(order):
        if stack not in warmed:
            _warm(host, row, stack)
            warmed.add(stack)
        for attempt in range(max_reruns + 1):
            record = _measure(host, row, stack, pass_index, attempt)
            sink.write(json.dumps(record) + '\n')
            sink.flush()
            if record['void'] is None:
                valid[stack].append(record['value'])
                break
    return {
        'kind': row.kind,
        'level': row.level,
        'unit': row.unit,
        'stacks': {
            s: _stack_summary(valid[s], order.count(s), rules.is_private(row.kind, s))
            for s in stacks
        },
    }


def run_plan(
    plan: Plan,
    host: Host,
    out: Path,
    repeats: int = 2,
    max_reruns: int = DEFAULT_MAX_RERUNS,
    only: set[str] | None = None,
) -> dict[str, Any]:
    out = paths.require_private_dir(out)
    seen = host.gpu_bus_id(plan.gpu_index)
    if seen.upper() != plan.gpu_bus_id.upper():
        raise PassFailedError(
            f'card {plan.gpu_index} is at bus id {seen}, not the expected {plan.gpu_bus_id}: nothing runs'
        )
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, Any] = {}
    with (out / 'rows.jsonl').open('a') as sink:
        for row in plan.rows:
            if only is None or row.row_id in only:
                rows[row.row_id] = run_row(host, row, sink, repeats, max_reruns)
    summary = {
        'date': plan.date,
        'gpu_index': plan.gpu_index,
        'evidence': plan.evidence,
        'rows': rows,
    }
    (out / 'hold_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument(
        '--out',
        type=Path,
        default=None,
        help='default: the main checkout artifacts_local/native_runtime/bench3/<date>',
    )
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--max-reruns', type=int, default=DEFAULT_MAX_RERUNS)
    ap.add_argument('--rows', default='', help='comma-separated row ids; default all')
    ap.add_argument(
        '--dry-run', action='store_true', help='print the order and the commands, run nothing'
    )
    args = ap.parse_args(argv)
    plan = load_plan(args.plan)
    out = args.out or paths.default_out(plan.date)
    only = {r for r in args.rows.split(',') if r} or None
    if args.dry_run:
        for row in plan.rows:
            if only is None or row.row_id in only:
                order = [s for s in rules.hold_order(args.repeats) if s in row.commands]
                print(f'{row.row_id}: {"".join(order)} -> {out}')
                for s in sorted(row.commands):
                    print(f'  {s}: {" ".join(row.commands[s])}')
        return 0
    try:
        run_plan(plan, RealHost(plan.gpu_index), out, args.repeats, args.max_reruns, only)
    except (PassFailedError, paths.NotPrivatePathError) as exc:
        print(f'run_hold: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
