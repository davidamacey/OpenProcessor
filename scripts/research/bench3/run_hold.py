"""Run one hold of the three-stack bed: the A B C C B A order over a plan's rows (plan 05 section 5.4).

The coordinator wraps the call in the host lock, inside a booked window, one hold per call (a hold is at most ten
minutes; the plan's duration estimate is refused above ``hold_budget_s``):

    artifacts_local/speed_1113/tools/oplock.sh exclusive 600 \\
        .venv/bin/python -m scripts.research.bench3.run_hold --plan <plan.json> --hold-id h1 --restart-id w1

A plan is JSON, checked on load (:func:`load_plan`): ``date``, ``gpu_index``, ``gpu_bus_id``, ``evidence`` with the
required keys of :data:`REQUIRED_EVIDENCE`, optional ``hold_budget_s``, and ``rows``. A row has ``row_id``, ``kind``,
``level``, ``unit``, ``set_name``, ``set_sha256_list``, ``reference`` (``''`` or ``deepstream``), ``accuracy_group``,
``precision`` (per stack), ``in_flight``, ``batch``, ``warmup_s``, ``pass_s`` (expected seconds of one pass),
``timeout_s``, and ``commands``: one argv per stack that may differ only in the endpoint (``host:port`` or URL) and in
the flags the row lists as ``stack_flags``. A command's last stdout line is one JSON object
``{"value": <number>, "unit": "<the row's unit>", "raw": {...}}``
(the wrappers are in ``scripts/research/bench3/clients/``); anything else fails the pass. Warm-up runs the command with ``BENCH3_WARMUP=1`` and discards its output.

Per pass: the 1-minute load at the start; the cumulative clock-event counters of the card before and after (the delta
over the pass is the throttle judgement, ``rules.counter_fractions``); the SM clock sampled during the pass; the compute
processes on the card that are not the bed's. A void pass is run again (at most ``--max-reruns`` times). Before the
hold the card's bus id and the GPU devices of every bed container are checked. Rows go to ``rows.jsonl`` (appended,
with the whole client row and the stderr tail) and the summary to ``hold_summary_<hold id>.json`` (never overwritten)
under ``--out``, always below ``artifacts_local/``. Nothing here changes a stack.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean
from typing import Any, Protocol

from scripts.research.bench3 import paths, rules, stats
from src.config.engine_client import CLIENT_VAR, SECRET_FILE_VAR


DEFAULT_MAX_RERUNS = 2
DEFAULT_REPEATS = 3
DEFAULT_HOLD_BUDGET_S = 600.0
WARM_ENV = 'BENCH3_WARMUP'
SIGN_IN_VARS = (CLIENT_VAR, SECRET_FILE_VAR)
STDERR_TAIL = 2000
CLOCK_SAMPLE_MS = 500
#: What a plan's ``evidence`` must hold (plan 05 section 5.4 step 7) before any pass runs.
REQUIRED_EVIDENCE = (
    'gpu_name',
    'driver',
    'cuda',
    'image_digests',
    'commits',
    'models_manifest_sha256',
    'tuning',
)
_ENDPOINT = re.compile(r'^(?:[a-z][a-z0-9+.-]*://)?(?:127\.0\.0\.1|localhost):\d+(?:/\S*)?$')
_CONTAINER_ID = re.compile(r'[0-9a-f]{64}')


class PassFailedError(RuntimeError):
    """A command exit, an unreadable result or a device mismatch: the hold stops, nothing is guessed."""


class PlanError(ValueError):
    """A plan that does not say enough or says something unequal; nothing runs."""


@dataclass(frozen=True)
class RunResult:
    code: int
    stdout: str
    stderr: str = ''


class Host(Protocol):
    def load1(self) -> float: ...
    def counters(self) -> dict[str, int]: ...
    def gpu_bus_id(self, index: int) -> str: ...
    def foreign_gpu_processes(self, bus_id: str) -> list[str]: ...
    def container_device_problems(self, gpu_index: int) -> list[str]: ...
    def start_clock_sampler(self) -> None: ...
    def stop_clock_sampler(self) -> list[float]: ...
    def monotonic(self) -> float: ...
    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> RunResult: ...


@dataclass(frozen=True)
class RowSpec:
    row_id: str
    kind: str
    level: str
    unit: str
    commands: dict[str, list[str]]
    set_name: str = ''
    set_sha256_list: str = ''
    reference: str = ''
    accuracy_group: str = ''
    precision: dict[str, str] = field(default_factory=dict)
    in_flight: int = 0
    batch: int = 0
    stack_flags: tuple[str, ...] = ()
    warmup_s: float = 30.0
    pass_s: float = 30.0
    timeout_s: float = 600.0


@dataclass(frozen=True)
class Plan:
    date: str
    gpu_index: int
    gpu_bus_id: str
    rows: list[RowSpec]
    evidence: dict[str, Any] = field(default_factory=dict)
    hold_budget_s: float = DEFAULT_HOLD_BUDGET_S


# ---- the real machine -----------------------------------------------------------------------------------------


def parse_counters(csv: str) -> dict[str, int]:
    """``--query-gpu=clocks_event_reasons_counters.*`` CSV (one line, microseconds) as a dict by counter name."""
    cells = [c.strip() for c in csv.strip().splitlines()[0].split(',')]
    if len(cells) != len(rules.COUNTERS):
        raise PassFailedError(f'expected {len(rules.COUNTERS)} counters, got {csv!r}')
    try:
        return {name: int(cell) for name, cell in zip(rules.COUNTERS, cells, strict=True)}
    except ValueError as exc:
        raise PassFailedError(f'a clock-event counter is not a number: {csv!r}') from exc


def parse_compute_apps(csv: str, bus_id: str) -> list[tuple[int, int]]:
    """``(pid, MiB)`` of the compute processes on the card ``bus_id`` from ``--query-compute-apps`` CSV."""
    apps = []
    for line in csv.strip().splitlines():
        cells = [c.strip() for c in line.split(',')]
        if len(cells) == 3 and cells[2].upper() == bus_id.upper():
            apps.append((int(cells[0]), int(cells[1])))
    return apps


def container_id_of(cgroup_text: str) -> str | None:
    """The 64-hex container id in a ``/proc/<pid>/cgroup`` text, or None for a host process."""
    found = _CONTAINER_ID.search(cgroup_text)
    return found.group(0) if found else None


def is_bed_container(name: str, project: str) -> bool:
    """A container of the bed: compose project ``opbench-*`` or a name starting ``opbench-`` (the L3 containers)."""
    return project.startswith('opbench-') or name.lstrip('/').startswith('opbench-')


def device_problems(inspected: list[dict[str, Any]], gpu_index: int) -> list[str]:
    """Why the GPU devices of the bed's containers are not exactly card ``gpu_index`` (``docker inspect`` JSON)."""
    problems = []
    seen_gpu = False
    for c in inspected:
        name = c.get('Name', '?').lstrip('/')
        for req in c.get('HostConfig', {}).get('DeviceRequests') or []:
            seen_gpu = True
            ids = req.get('DeviceIDs') or []
            if req.get('Count') == -1 or not ids:
                problems.append(f'{name}: asks for every GPU, not card {gpu_index}')
            elif ids != [str(gpu_index)]:
                problems.append(f'{name}: DeviceIDs {ids}, not [{gpu_index!r}]')
    if not seen_gpu:
        problems.append('no bed container has a GPU device request: the stacks are not up')
    return problems


def _docker(*args: str, timeout: float = 60) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['docker', *args], capture_output=True, text=True, timeout=timeout, check=True
    )
    return done.stdout


def _smi(*args: str) -> str:
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['nvidia-smi', *args], capture_output=True, text=True, timeout=60, check=True
    )
    return done.stdout


class RealHost:
    """The machine: /proc/loadavg, nvidia-smi, docker and the client subprocesses, in a clean environment."""

    def __init__(self, gpu_index: int) -> None:
        self.gpu_index = gpu_index
        self.env = {
            'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
            'HOME': os.environ.get('HOME', '/'),
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            # an engine with a clients file refuses a client that does not sign in
            **{name: os.environ[name] for name in SIGN_IN_VARS if name in os.environ},
        }
        self._sampler: subprocess.Popen[str] | None = None

    def load1(self) -> float:
        return float(Path('/proc/loadavg').read_text().split()[0])

    def counters(self) -> dict[str, int]:
        fields = ','.join(f'clocks_event_reasons_counters.{n}' for n in rules.COUNTERS)
        out = _smi(
            '-i', str(self.gpu_index), f'--query-gpu={fields}', '--format=csv,noheader,nounits'
        )
        return parse_counters(out)

    def gpu_bus_id(self, index: int) -> str:
        return _smi(f'--id={index}', '--query-gpu=pci.bus_id', '--format=csv,noheader').strip()

    def foreign_gpu_processes(self, bus_id: str) -> list[str]:
        out = _smi(
            '--query-compute-apps=pid,used_memory,gpu_bus_id', '--format=csv,noheader,nounits'
        )
        foreign = []
        for pid, mib in parse_compute_apps(out, bus_id):
            cid = None
            try:
                cid = container_id_of(Path(f'/proc/{pid}/cgroup').read_text())
            except OSError:
                pass  # the process ended between the two reads: not a foreign holder of the card
            else:
                if cid is not None:
                    info = _docker(
                        'inspect',
                        '--format',
                        '{{.Name}} {{index .Config.Labels "com.docker.compose.project"}}',
                        cid,
                    ).split()
                    if is_bed_container(info[0], info[1] if len(info) > 1 else ''):
                        continue
                foreign.append(f'pid {pid} ({mib} MiB)')
        return foreign

    def container_device_problems(self, gpu_index: int) -> list[str]:
        ids = _docker('ps', '--quiet', '--no-trunc').split()
        if not ids:
            return device_problems([], gpu_index)
        inspected = json.loads(_docker('inspect', *ids))
        bed = [
            c for c in inspected
            if is_bed_container(c.get('Name', ''), (c.get('Config', {}).get('Labels') or {}).get('com.docker.compose.project', ''))
        ]  # fmt: skip
        return device_problems(bed, gpu_index)

    def start_clock_sampler(self) -> None:
        self._sampler = subprocess.Popen(  # nosec B603 B607  fixed argv list, no shell
            ['nvidia-smi', '-i', str(self.gpu_index), '--query-gpu=clocks.sm', '--format=csv,noheader,nounits',
             '-lms', str(CLOCK_SAMPLE_MS)],
            stdout=subprocess.PIPE, text=True,
        )  # fmt: skip

    def stop_clock_sampler(self) -> list[float]:
        if self._sampler is None:
            return []
        proc, self._sampler = self._sampler, None
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, _ = proc.communicate()
        return [float(x) for x in out.split() if x.replace('.', '', 1).isdigit()]

    def monotonic(self) -> float:
        return time.monotonic()

    def run(self, argv: list[str], timeout_s: float, warmup: bool = False) -> RunResult:
        env = {**self.env, WARM_ENV: '1'} if warmup else self.env
        try:
            done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
                argv, capture_output=True, text=True, timeout=timeout_s, env=env, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise PassFailedError(f'{argv[0]} timed out after {timeout_s:g}s') from exc
        return RunResult(done.returncode, done.stdout, done.stderr)


# ---- the plan --------------------------------------------------------------------------------------------------


def _normalise(argv: list[str], exempt: tuple[str, ...]) -> list[str]:
    """The argv with endpoint tokens masked and the stack-specific flags (and their values) dropped."""
    out: list[str] = []
    skip_value = False
    for token in argv:
        if token in exempt:
            skip_value = True
            continue
        if skip_value and not token.startswith('--'):
            skip_value = False
            continue
        skip_value = False
        out.append('<endpoint>' if _ENDPOINT.match(token) else token)
    return out


def check_equal_commands(
    row_id: str, commands: dict[str, list[str]], stack_flags: tuple[str, ...]
) -> None:
    """The stacks' commands of one row must differ only in the endpoint and the row's declared stack flags."""
    reference_stack, reference = next(iter(sorted(commands.items())))
    base = _normalise(reference, stack_flags)
    for stack, argv in sorted(commands.items()):
        if _normalise(argv, stack_flags) != base:
            raise PlanError(
                f'row {row_id}: the commands of {reference_stack} and {stack} differ beyond the endpoint '
                f'and the stack flags {list(stack_flags)}: equal work needs the same client and arguments'
            )


def _row(raw: dict[str, Any]) -> RowSpec:
    kind, level, reference = raw['kind'], raw['level'], raw.get('reference', '')
    rules.check_row_labels(kind, level, reference)
    row_id = raw['row_id']
    for stack in raw['commands']:
        rules.known_stack(stack)
    for key in ('set_name', 'set_sha256_list', 'precision', 'in_flight', 'batch'):
        if not raw.get(key) and raw.get(key) != 0:
            raise PlanError(f'row {row_id}: {key} is required (equal work and evidence)')
    if not raw['set_name'] or not raw['set_sha256_list']:
        raise PlanError(f'row {row_id}: set_name and set_sha256_list are required')
    missing = [s for s in raw['commands'] if s not in raw['precision']]
    if missing:
        raise PlanError(f'row {row_id}: no precision for stack(s) {missing}')
    flags = tuple(raw.get('stack_flags', ()))
    check_equal_commands(row_id, raw['commands'], flags)
    return RowSpec(
        row_id=row_id,
        kind=kind,
        level=level,
        unit=raw['unit'],
        commands=raw['commands'],
        set_name=raw['set_name'],
        set_sha256_list=raw['set_sha256_list'],
        reference=reference,
        accuracy_group=raw.get('accuracy_group', ''),
        precision=dict(raw['precision']),
        in_flight=int(raw['in_flight']),
        batch=int(raw['batch']),
        stack_flags=flags,
        warmup_s=float(raw.get('warmup_s', 30.0)),
        pass_s=float(raw.get('pass_s', 30.0)),
        timeout_s=float(raw.get('timeout_s', 600.0)),
    )


def load_plan(path: Path) -> Plan:
    raw = json.loads(path.read_text())
    evidence = raw.get('evidence', {})
    missing = [k for k in REQUIRED_EVIDENCE if not evidence.get(k)]
    if missing:
        raise PlanError(f'the plan lacks required evidence: {", ".join(missing)}')
    return Plan(
        date=raw['date'],
        gpu_index=int(raw['gpu_index']),
        gpu_bus_id=raw['gpu_bus_id'],
        rows=[_row(r) for r in raw['rows']],
        evidence=evidence,
        hold_budget_s=float(raw.get('hold_budget_s', DEFAULT_HOLD_BUDGET_S)),
    )


def estimate_hold_s(plan: Plan, repeats: int, only: set[str] | None = None) -> float:
    """Seconds one hold takes with no void pass: each stack's warm-up once, then ``6 * repeats`` timed passes."""
    total = 0.0
    for row in plan.rows:
        if only is not None and row.row_id not in only:
            continue
        total += len(row.commands) * row.warmup_s + len(row.commands) * 2 * repeats * row.pass_s
    return total


# ---- the passes -------------------------------------------------------------------------------------------------


def parse_result(stdout: str, unit: str, stack: str) -> tuple[float, dict[str, Any]]:
    """The value and the whole row of a client: the LAST non-empty stdout line, a JSON object with the row's unit."""
    lines = [x for x in stdout.strip().splitlines() if x.strip()]
    if not lines:
        raise PassFailedError(f'stack {stack}: the client printed nothing')
    try:
        row = json.loads(lines[-1])
        value = float(row['value'])
    except (ValueError, KeyError, TypeError) as exc:
        raise PassFailedError(
            f'stack {stack}: the last line is not {{"value": ..., "unit": ...}}'
        ) from exc
    if row.get('unit') != unit:
        raise PassFailedError(
            f'stack {stack}: the client reports unit {row.get("unit")!r}, the row is {unit!r}'
        )
    return value, row.get('raw', row)


def _warm(host: Host, row: RowSpec, stack: str) -> None:
    started = host.monotonic()
    while True:
        result = host.run(row.commands[stack], row.timeout_s, warmup=True)
        if result.code != 0:
            raise PassFailedError(
                f'stack {stack}: warm-up exited {result.code}: {result.stderr[-STDERR_TAIL:]}'
            )
        if host.monotonic() - started >= row.warmup_s:
            return


def _measure(
    host: Host, plan: Plan, row: RowSpec, stack: str, pass_index: int, attempt: int
) -> dict[str, Any]:
    load_start = host.load1()
    before = host.counters()
    host.start_clock_sampler()
    started = host.monotonic()
    result = host.run(row.commands[stack], row.timeout_s)
    wall_s = host.monotonic() - started
    sm_clocks = host.stop_clock_sampler()
    after = host.counters()
    foreign = host.foreign_gpu_processes(plan.gpu_bus_id)
    load_end = host.load1()
    if result.code != 0:
        raise PassFailedError(
            f'stack {stack}: exited {result.code} on pass {pass_index}: {result.stderr[-STDERR_TAIL:]}'
        )
    value, raw = parse_result(result.stdout, row.unit, stack)
    fractions = rules.counter_fractions(before, after, wall_s)
    return {
        'row_id': row.row_id,
        'kind': row.kind,
        'level': row.level,
        'stack': stack,
        'pass_index': pass_index,
        'attempt': attempt,
        'value': value,
        'unit': row.unit,
        'raw': raw,
        'stderr_tail': result.stderr[-STDERR_TAIL:],
        'wall_s': wall_s,
        'load_start': load_start,
        'load_end': load_end,
        'throttle_fractions': fractions,
        'mean_sm_clock_mhz': fmean(sm_clocks) if sm_clocks else None,
        'foreign_gpu_processes': foreign,
        'void': rules.void_reason(
            load_start=load_start, fractions=fractions, foreign_gpu_processes=foreign
        ),
        'private': rules.is_private(
            kind=row.kind,
            level=row.level,
            stack=stack,
            set_name=row.set_name,
            reference=row.reference,
        ),
        'command': row.commands[stack],
        'set_name': row.set_name,
        'set_sha256_list': row.set_sha256_list,
        'precision': row.precision.get(stack, ''),
        'in_flight': row.in_flight,
        'batch': row.batch,
    }


def _stack_summary(
    passes: list[tuple[int, float]], expected: int, records: list[dict[str, Any]]
) -> dict[str, Any]:
    values = [v for _, v in passes]
    void = None
    if len(values) < expected:
        void = f'only {len(values)} of {expected} passes were valid'
    elif values:
        void = rules.spread_void(values)
    out: dict[str, Any] = {
        'passes': [[i, v] for i, v in passes],
        'values': values,
        'spread': rules.spread(values) if values else None,
        'void': void,
        'mean_sm_clock_mhz': None,
        'mean_throttle_fractions': None,
    }
    if values:
        out.update(stats.median_interval(values))
        clocks = [r['mean_sm_clock_mhz'] for r in records if r['mean_sm_clock_mhz'] is not None]
        out['mean_sm_clock_mhz'] = fmean(clocks) if clocks else None
        out['mean_throttle_fractions'] = {
            n: fmean(r['throttle_fractions'][n] for r in records) for n in rules.COUNTERS
        }
    return out


def run_row(
    host: Host,
    plan: Plan,
    row: RowSpec,
    sink: Any,
    hold_id: str,
    repeats: int,
    max_reruns: int,
    passes: int | None = None,
) -> dict[str, Any]:
    stacks = [s for s in rules.STACKS if s in row.commands]
    if passes is None:
        order = [s for s in rules.hold_order(repeats) if s in stacks]
    elif len(stacks) == 1:
        order = stacks * passes  # one pipeline has no order to balance
    else:
        raise PlanError(f'row {row.row_id}: a pass count is for one stack, not {stacks}')
    warmed: set[str] = set()
    valid: dict[str, list[tuple[int, float]]] = {s: [] for s in stacks}
    kept: dict[str, list[dict[str, Any]]] = {s: [] for s in stacks}
    for pass_index, stack in enumerate(order):
        if stack not in warmed:
            _warm(host, row, stack)
            warmed.add(stack)
        for attempt in range(max_reruns + 1):
            record = _measure(host, plan, row, stack, pass_index, attempt)
            sink.write(json.dumps({**record, 'hold_id': hold_id}) + '\n')
            sink.flush()
            if record['void'] is None:
                valid[stack].append((pass_index, record['value']))
                kept[stack].append(record)
                break
    return {
        'kind': row.kind,
        'level': row.level,
        'unit': row.unit,
        'set_name': row.set_name,
        'set_sha256_list': row.set_sha256_list,
        'reference': row.reference,
        'accuracy_group': row.accuracy_group,
        'precision': row.precision,
        'in_flight': row.in_flight,
        'batch': row.batch,
        'stacks': {s: _stack_summary(valid[s], order.count(s), kept[s]) for s in stacks},
    }


def run_plan(
    plan: Plan,
    host: Host,
    out: Path,
    *,
    hold_id: str,
    restart_id: str | None = None,
    repeats: int = DEFAULT_REPEATS,
    max_reruns: int = DEFAULT_MAX_RERUNS,
    only: set[str] | None = None,
) -> dict[str, Any]:
    out = paths.require_private_dir(out)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', hold_id):
        raise PlanError(f'hold id {hold_id!r} is not a plain name')
    estimate = estimate_hold_s(plan, repeats, only)
    if estimate > plan.hold_budget_s:
        raise PlanError(
            f'the hold is expected to take {estimate:.0f}s, above its {plan.hold_budget_s:.0f}s budget: split the plan'
        )
    summary_path = out / f'hold_summary_{hold_id}.json'
    if summary_path.exists():
        raise PlanError(
            f'{summary_path} exists: results are appended, never overwritten; use another hold id'
        )
    seen = host.gpu_bus_id(plan.gpu_index)
    if seen.upper() != plan.gpu_bus_id.upper():
        raise PassFailedError(
            f'card {plan.gpu_index} is at bus id {seen}, not the expected {plan.gpu_bus_id}: nothing runs'
        )
    problems = host.container_device_problems(plan.gpu_index)
    if problems:
        raise PassFailedError(
            'the bed containers are not pinned to the card: ' + '; '.join(problems)
        )
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, Any] = {}
    with (out / 'rows.jsonl').open('a') as sink:
        for row in plan.rows:
            if only is None or row.row_id in only:
                rows[row.row_id] = run_row(host, plan, row, sink, hold_id, repeats, max_reruns)
    summary = {
        'hold_id': hold_id,
        'restart_id': restart_id or hold_id,
        'finished': datetime.now(UTC).isoformat(timespec='seconds'),
        'date': plan.date,
        'gpu_index': plan.gpu_index,
        'repeats': repeats,
        'evidence': plan.evidence,
        'rows': rows,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--hold-id', required=True, help='names this hold; the summary file carries it')
    ap.add_argument(
        '--restart-id',
        default=None,
        help='holds of one bring-up of the stacks share it (default: the hold id)',
    )
    ap.add_argument(
        '--out',
        type=Path,
        default=None,
        help='default: the main checkout artifacts_local/native_runtime/bench3/<date>',
    )
    ap.add_argument(
        '--repeats', type=int, default=DEFAULT_REPEATS, help='A B C C B A blocks per hold'
    )
    ap.add_argument('--max-reruns', type=int, default=DEFAULT_MAX_RERUNS)
    ap.add_argument('--rows', default='', help='comma-separated row ids; default all')
    ap.add_argument(
        '--dry-run',
        action='store_true',
        help='print the order, the commands and the estimate; run nothing',
    )
    args = ap.parse_args(argv)
    try:
        plan = load_plan(args.plan)
    except PlanError as exc:
        print(f'run_hold: {exc}', file=sys.stderr)
        return 2
    out = args.out or paths.default_out(plan.date)
    only = {r for r in args.rows.split(',') if r} or None
    if args.dry_run:
        for row in plan.rows:
            if only is None or row.row_id in only:
                order = [s for s in rules.hold_order(args.repeats) if s in row.commands]
                print(f'{row.row_id}: {"".join(order)} -> {out}')
                for s in sorted(row.commands):
                    print(f'  {s}: {" ".join(row.commands[s])}')
        print(
            f'estimated hold: {estimate_hold_s(plan, args.repeats, only):.0f}s of {plan.hold_budget_s:.0f}s'
        )
        return 0
    try:
        run_plan(
            plan, RealHost(plan.gpu_index), out,
            hold_id=args.hold_id, restart_id=args.restart_id, repeats=args.repeats,
            max_reruns=args.max_reruns, only=only,
        )  # fmt: skip
    except (PassFailedError, PlanError, paths.NotPrivatePathError) as exc:
        print(f'run_hold: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
