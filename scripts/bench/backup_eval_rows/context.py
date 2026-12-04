"""What every row receives, and the few product calls most rows share (lane EK11)."""

from __future__ import annotations

import shlex
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import httpx

from scripts.bench._eval_api import API_PREFIX, JOB_POLL_SECONDS, TERMINAL, HttpApi, wait_job
from scripts.bench.backup_eval_rows import wire
from scripts.bench.backup_eval_rows.stack import StackError, poll


if TYPE_CHECKING:
    from pathlib import Path

    from scripts.bench.backup_eval_rows.stack import Stack, TargetSpec

JOB_SECONDS = 1800.0
RESTORE_SECONDS = 3600.0
DONE = 'completed'
HTTP_UNAVAILABLE = 503


class GlobalApi(HttpApi):
    """The deployment-wide routes (``/curation/...``, no project), with the kit's timeout and 503 retry."""

    def __init__(
        self, base_url: str, timeout: float = 60.0, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(base_url, '', timeout, headers=headers)
        self._prefix = API_PREFIX


# The project slug the operator gives the walk, as ``--help`` documents it; the walk derives ``-src2`` and
# ``-combined`` sub-projects from it and the product's slug limit applies to those.
WALK_PROJECT_TEMPLATE = 'acc-ch11-{target}-{n}'
BASE36 = 36
DIGITS = '0123456789abcdefghijklmnopqrstuvwxyz'


@dataclass
class Options:
    """The operator's flags a row reads; a flag a row needs and lacks makes the row refuse, never guess."""

    walk_cmd: str = ''
    train_gpu: str = '0'
    bucket_rm_cmd: str = ''
    bucket_put_cmd: str = ''
    apple_data_root: Path | None = None
    job_seconds: float = JOB_SECONDS
    restore_seconds: float = RESTORE_SECONDS
    xid_tick_seconds: float = 360.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Ctx:
    stack: Stack
    api: Any  # the global routes (GlobalApi or a stand-in with get/post)
    papi: Any  # the project's routes
    base_url: str
    op_project: str
    work: Path
    targets: dict[str, TargetSpec]
    bad_targets: dict[str, str]
    selected: list[str]
    options: Options
    headers: dict[str, str] | None = (
        None  # the person's key header, for the calls a row makes itself
    )
    wapi: Any = None  # a workspace project's routes: training is refused in a library (409 project_is_library)
    shared: dict[str, Any] = field(default_factory=dict)
    run_stamp: int = field(default_factory=lambda: int(time.time()))
    """Seconds since the epoch when this run began: what a row puts in a name or a seed that the same library has not
    met in an earlier run (a keyword, an upload's pixels)."""

    def target(self, name: str) -> TargetSpec:
        if name not in self.targets:
            raise StackError(
                f'--target {name!r} is not in the targets file ({sorted(self.targets)})'
            )
        return self.targets[name]


def path(template: str, **parts: str) -> str:
    return template.format(**parts)


def is_maintenance_503(exc: httpx.HTTPStatusError) -> bool:
    """The documented ``503`` (error ``maintenance``) every route but the allowed ones answers during a restore."""
    return (
        exc.response.status_code == HTTP_UNAVAILABLE and wire.MAINTENANCE_ERROR in exc.response.text
    )


def finish_job(
    ctx: Ctx,
    ref: dict[str, Any],
    seconds: float | None = None,
    *,
    through_maintenance: bool = False,
) -> str:
    """Wait for the job a route answered with; a job past ``seconds`` is a ``StackError``.

    A restore holds the install in maintenance while it swaps: ``GET /jobs/<id>`` then answers the documented
    ``503`` (error ``maintenance``) and, once the swap is done, the job again. ``through_maintenance`` keeps asking
    through that answer; any other failure still raises.
    """
    job_id, limit = str(ref[wire.JOB_ID]), seconds or ctx.options.job_seconds
    if not through_maintenance:
        try:
            return wait_job(ctx.api, job_id, limit)
        except SystemExit as exc:
            raise StackError(str(exc)) from exc

    def terminal() -> str | None:
        try:
            status = str(ctx.api.get(path(wire.JOB, job_id=job_id))['status'])
        except httpx.HTTPStatusError as exc:
            if is_maintenance_503(exc):
                return None
            raise
        return status if status in TERMINAL else None

    return poll(ctx.stack.clock, terminal, limit, f'job {job_id} to finish', JOB_POLL_SECONDS)


def overview(ctx: Ctx) -> dict[str, Any]:
    return dict(ctx.api.get(wire.BACKUP))


def target_id(ctx: Ctx, name: str) -> str:
    for t in overview(ctx)[wire.TARGETS]:
        if t[wire.TARGET_NAME] == name:
            return str(t[wire.TARGET_ID])
    raise StackError(f'the product serves no backup target named {name!r}')


def back_up(ctx: Ctx, name: str) -> dict[str, Any]:
    """Run a backup of target ``name`` now and wait for it; the job must complete. Returns the newest run."""
    tid = target_id(ctx, name)
    status = finish_job(ctx, ctx.api.post(path(wire.TARGET_RUN, target_id=tid), {}))
    if status != DONE:
        raise StackError(f'the backup of target {name!r} ended {status}')
    return newest_run(ctx, tid)


def newest_run(ctx: Ctx, tid: str) -> dict[str, Any]:
    runs = ctx.api.get(path(wire.TARGET_RUNS, target_id=tid), limit=1)[wire.RUNS_LIST]
    if not runs:
        raise StackError('the target has no run')
    return dict(runs[0])


def verify_passed(run: dict[str, Any]) -> bool:
    """A verify run's own result: ``verify.passed`` on the run row the verify job wrote.

    ``verified_at`` is not read: a verify run keeps it null, the passing restore test sets it on the backup it tested.
    """
    verify = run.get(wire.RUN_VERIFY)
    return run.get(wire.RUN_KIND) == wire.KIND_VERIFY and bool(
        verify and verify.get(wire.VERIFY_PASSED)
    )


def base36(number: int) -> str:
    digits = []
    while True:
        number, digit = divmod(number, BASE36)
        digits.append(DIGITS[digit])
        if not number:
            return ''.join(reversed(digits))


def walk_argv(ctx: Ctx, target: str, index: int) -> list[str]:
    """``--walk-cmd`` as an argument list for the ``index``-th target run.

    ``{target}`` is the target's name and ``{n}`` a stamp unique to this run and target (the run stamp and the target's
    index, each in base 36: 6 + 1 characters for years to come), replaced before the command is split: a deleted
    project's slug is retired and a walk refuses a reused work folder, so each target's walk needs its own project
    and work folder. The stamp is short because the walk's sub-project slugs add ``-combined`` to the project's slug
    and a slug is at most ``PROJECT_SLUG_MAX_LEN`` characters.
    """
    if not 0 <= index < BASE36:
        raise StackError(
            f'the walk stamp holds the target index in one character: target {index} is past it'
        )
    stamp = f'{base36(ctx.run_stamp)}{base36(index)}'
    return shlex.split(ctx.options.walk_cmd.replace('{target}', target).replace('{n}', stamp))


def newest_point(ctx: Ctx, tid: str) -> dict[str, Any]:
    points = ctx.api.get(path(wire.TARGET_POINTS, target_id=tid), limit=1)[wire.POINTS_LIST]
    if not points:
        raise StackError('the target has no restore point')
    return dict(points[0])


def run_snapshots(stack: Stack, run_id: str) -> tuple[str, list[str]]:
    """The database snapshot and the file snapshots of a run, read from ``backup_runs`` (the wire does not serve them)."""
    key = uuid.UUID(run_id)
    rows = stack.psql(
        "SELECT db_snapshot, array_to_string(files_snapshots, ',') FROM backup_runs "  # nosec B608  a parsed UUID
        f"WHERE run_id = '{key}' AND db_snapshot IS NOT NULL"
    )
    if not rows:
        raise StackError(f'backup run {run_id} holds no database snapshot')
    db_snapshot, files = rows[0]
    return db_snapshot, [f for f in files.split(',') if f]
