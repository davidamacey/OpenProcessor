"""Heartbeat-based liveness checks for the curation background workers.

Replaces the ``pgrep -f <module>`` compose healthchecks (S-2): a process
can be alive under ``pgrep`` while its event loop is deadlocked (e.g.
blocked on a synchronous call, or every worker task crashed and only the
outer ``asyncio.run`` frame is left spinning). A heartbeat file that the
worker's own main loop touches — including while idle — actually proves
forward progress.

Each worker calls :func:`heartbeat_loop` as a sibling task next to its
other lifespan tasks (metrics reporter, producer, consumers/writer). It
writes ``{ts, pid, tasks}`` to ``{OP_HEARTBEAT_DIR}/<name>.json`` every
``interval_s`` seconds. ``tasks`` is a small liveness map the caller
supplies (e.g. ``{'producer': not producer_task.done()}``) — a stalled
sub-task still lets the loop run and touch the file, so plain mtime
alone can't see it; a task value of ``False`` fails the check even with
a fresh file.

The compose healthcheck runs this module as a script:

    python src/services/curation/worker_liveness.py check <name> --max-age 120

exiting 0 (healthy) or 1 (unhealthy), printing the reason either way.

``OP_HEARTBEAT_DIR`` defaults to a container-local tmp path — no mount
is needed since the healthcheck always runs inside the same container
as the worker it's checking.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


# This module is the compose healthcheck, run by file path under a 5 s timeout, so it
# stays stdlib-only and cannot import src.config.env.
HEARTBEAT_DIR = Path(os.environ.get('OP_HEARTBEAT_DIR', '/tmp/openprocessor_heartbeat'))  # nosec B108 — container-local, no mount needed  # noqa: TID251  # stdlib-only healthcheck CLI

DEFAULT_INTERVAL_S = 15.0
DEFAULT_MAX_AGE_S = 120.0


def _heartbeat_path(name: str) -> Path:
    return HEARTBEAT_DIR / f'{name}.json'


def write_heartbeat(name: str, tasks: Mapping[str, bool], stall: str | None = None) -> None:
    """Atomically write the heartbeat file for worker ``name``.

    ``tasks`` records per-sub-task liveness (e.g. producer/consumer/writer
    task ``not task.done()``); any ``False`` value fails the healthcheck
    even though the file itself is fresh. ``stall`` is why a live worker is making
    no progress (a dependency is down): the worker stays healthy, the reason is
    served in the healthcheck output.
    """
    HEARTBEAT_DIR.mkdir(parents=True, exist_ok=True)
    now = time.time()
    payload = {'ts': now, 'pid': os.getpid(), 'tasks': dict(tasks), 'stall': stall}
    # Lazy: the healthcheck CLI runs this file by path under a 5 s timeout and
    # only ever calls check_heartbeat, never this writer.
    from src.services.curation.ops_metrics import record_worker_heartbeat
    from src.utils.atomic_write import atomic_write_json

    record_worker_heartbeat(name, tasks, now)
    path = _heartbeat_path(name)
    atomic_write_json(path, payload, default=None)


def check_heartbeat(name: str, max_age_s: float) -> tuple[bool, str]:
    """Return ``(healthy, reason)`` for worker ``name``.

    Unhealthy when the file is missing, malformed, older than
    ``max_age_s``, or any ``tasks`` entry is falsy.
    """
    path = _heartbeat_path(name)
    try:
        raw = path.read_text()
    except FileNotFoundError:
        return False, f'heartbeat file missing: {path}'
    try:
        payload: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, f'heartbeat file malformed: {exc}'

    ts = payload.get('ts')
    if not isinstance(ts, int | float):
        return False, 'heartbeat file missing ts'
    age = time.time() - ts
    if age > max_age_s:
        return False, f'heartbeat stale: age={age:.1f}s > max_age={max_age_s:.1f}s'

    tasks = payload.get('tasks') or {}
    dead = [task_name for task_name, alive in tasks.items() if not alive]
    if dead:
        return False, f'task(s) not running: {", ".join(sorted(dead))}'

    stall = payload.get('stall')
    suffix = f' stalled: {stall}' if stall else ''
    return True, f'ok: age={age:.1f}s tasks={list(tasks)}{suffix}'


async def heartbeat_loop(
    name: str,
    tasks_fn: Callable[[], Mapping[str, bool]],
    stop: asyncio.Event,
    interval_s: float = DEFAULT_INTERVAL_S,
    stall_fn: Callable[[], str | None] | None = None,
) -> None:
    """Long-lived task: write the heartbeat every ``interval_s`` until ``stop``.

    Designed as a sibling task alongside the worker's other lifespan
    tasks (metrics reporter, producer/consumer/writer): a blocking call
    inside one of those doesn't stop this loop from ticking, so the
    heartbeat only goes stale when the whole event loop actually stalls.
    """
    while not stop.is_set():
        try:
            write_heartbeat(name, tasks_fn(), stall_fn() if stall_fn else None)
        except Exception as exc:  # pragma: no cover — defensive, never crash the worker
            # Imported here: the healthcheck CLI runs this file by path under a
            # 5 s timeout, and src.core pulls in the whole services package.
            from src.core.logging import get_logger

            logger = get_logger(__name__)
            logger.warning('heartbeat_write_failed', worker=name, error=str(exc), exc_info=True)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_s)
        except TimeoutError:
            continue


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='worker_liveness')
    sub = parser.add_subparsers(dest='command', required=True)
    check = sub.add_parser('check', help='check a worker heartbeat and exit 0/1')
    check.add_argument('name')
    check.add_argument('--max-age', type=float, default=DEFAULT_MAX_AGE_S)
    args = parser.parse_args(argv)

    if args.command == 'check':
        healthy, reason = check_heartbeat(args.name, args.max_age)
        print(reason)
        return 0 if healthy else 1
    return 1  # pragma: no cover — unreachable, argparse enforces valid subcommands


if __name__ == '__main__':
    sys.exit(_cli())
