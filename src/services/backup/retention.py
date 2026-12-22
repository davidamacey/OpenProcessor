"""Retention: thin a target's old restore points by its policy, then bring the index in line (chapter 11, L-SC).

The unit is the run, not the snapshot (a run has a dump and two file passes, whose paths differ between runs, so
grouping them by paths never thins them). In order: the snapshots of runs that are no restore point (failed, or
stopped before their last pass) are removed, so they never take a good run's place; ``restic forget --tag db
--group-by host --keep-daily/--keep-weekly/--keep-monthly`` picks the dumps to keep with the target's own counts;
every other snapshot of a removed dump's run goes by id; ``restic prune`` then deletes the data (restic "Removing
backup snapshots": https://restic.readthedocs.io/en/stable/060_forget.html). A prune locks the repository, so the
job shares the exclusive group ``backup`` with a backup, a check and a restore. After it the reconcile marks the runs whose dump is gone
(:mod:`reconcile`), so the page never offers a restore point the repository no longer holds.

The tick starts this job after a backup that has not been thinned yet (``schedule.py``); it never runs inside the
backup job. ``prune`` holds the order and takes the reconcile as an argument, so it needs no database to be tested;
``run_prune_job`` is the handler that supplies the real ones and records the run.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.restic import (
    DUMP_TAG,
    RepositoryLockedError,
    RepositoryMissingError,
    ResticError,
    RetentionPolicy,
    WrongPasswordError,
)
from src.core.logging import get_logger
from src.db.repos import backup_runs as runs_repo, backup_targets as targets_repo
from src.domain import backup_words as words
from src.domain.job_failure import JobFailedError
from src.services.backup import reconcile as reconcile_mod, targets


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.clients.restic import ForgetResult, Snapshot
    from src.db.repos.backup_targets import TargetRow
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

UNLOCK_TIMEOUT_S: Final = 300.0
"""Removing the stale locks a killed worker left, before the prune takes its own."""
FORGET_TIMEOUT_S: Final = 600.0
"""Each removal of snapshots, which deletes no data."""
PRUNE_TIMEOUT_S: Final = 4 * 3600.0
"""One ``forget --prune`` of a large repository; the job kind's soft limit adds the reconcile and room."""


class Repository(Protocol):
    """The part of :class:`src.clients.restic.ResticClient` the prune calls."""

    def unlock(self, *, timeout_s: float) -> None: ...

    def snapshots(self, *, timeout_s: float, tags: Sequence[str] = ()) -> list[Snapshot]: ...

    def forget(self, policy: RetentionPolicy, *, timeout_s: float) -> ForgetResult: ...

    def forget_snapshots(self, snapshots: Sequence[str], *, timeout_s: float) -> None: ...

    def prune(self, *, timeout_s: float) -> None: ...


class Reconcile(Protocol):
    async def __call__(self, client: Any, target_key: int, /) -> reconcile_mod.Reconciled: ...


class PruneFailedError(RuntimeError):
    """The prune stopped; ``code`` is the refusal's code from the closed list, or ``None`` for any other cause."""

    def __init__(self, code: str | None, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PruneResult:
    removed: int
    kept: int
    forgotten_rows: int


def policy_of(target: TargetRow) -> RetentionPolicy:
    return RetentionPolicy(
        keep_daily=target.keep_daily,
        keep_weekly=target.keep_weekly,
        keep_monthly=target.keep_monthly,
    )


def _code(exc: ResticError) -> str | None:
    if isinstance(exc, RepositoryMissingError):
        return 'target_missing'
    if isinstance(exc, WrongPasswordError):
        return 'wrong_password'
    if isinstance(exc, RepositoryLockedError):
        return 'repository_locked'
    return None


def _no_point(snapshots: Sequence[Snapshot], failed_dumps: frozenset[str]) -> list[str]:
    """The snapshots of runs that are no restore point, or whose dump a failed run's row records (the row may
    hold restic's short id)."""
    points = {p.run_id for p in reconcile_mod.points_of(snapshots)[0]}
    failed = {
        reconcile_mod.run_id_of(s)
        for s in snapshots
        if DUMP_TAG in s.tags and any(s.id.startswith(d) for d in failed_dumps)
    }
    return [
        s.id
        for s in snapshots
        if (run := reconcile_mod.run_id_of(s)) is not None and (run not in points or run in failed)
    ]


def _rest_of(snapshots: Sequence[Snapshot], removed_dumps: Sequence[str]) -> list[str]:
    """The other snapshots of the runs whose dump the policy removed."""
    gone = {reconcile_mod.run_id_of(s) for s in snapshots if s.id in removed_dumps} - {None}
    return [
        s.id for s in snapshots if reconcile_mod.run_id_of(s) in gone and s.id not in removed_dumps
    ]


def _thin(
    client: Repository, policy: RetentionPolicy, failed_dumps: frozenset[str]
) -> tuple[int, int]:
    """Remove the snapshots and their data; how many snapshots went and how many runs the policy kept."""
    client.unlock(timeout_s=UNLOCK_TIMEOUT_S)
    listed = client.snapshots(timeout_s=reconcile_mod.SNAPSHOTS_TIMEOUT_S, tags=['op'])
    junk = _no_point(listed, failed_dumps)
    if junk:
        client.forget_snapshots(junk, timeout_s=FORGET_TIMEOUT_S)
    by_policy = client.forget(policy, timeout_s=FORGET_TIMEOUT_S)
    left = [s for s in listed if s.id not in junk]
    rest = _rest_of(left, by_policy.removed)
    if rest:
        client.forget_snapshots(rest, timeout_s=FORGET_TIMEOUT_S)
    client.prune(timeout_s=PRUNE_TIMEOUT_S)
    return len(junk) + len(by_policy.removed) + len(rest), by_policy.kept_count


async def prune(
    target: TargetRow,
    client: Repository,
    *,
    failed_dumps: frozenset[str] = frozenset(),
    reconcile: Reconcile = reconcile_mod.reconcile,
) -> PruneResult:
    """Forget and prune by the target's policy, then reconcile. ``failed_dumps`` are the dump ids that rows of
    failed runs record.

    Raises:
        PruneFailedError: the policy keeps nothing, or restic or the listing failed; the reconcile does not run
            after a failed forget.
    """
    try:
        policy = policy_of(target)
    except ValueError as exc:
        raise PruneFailedError(None, str(exc)) from exc
    try:
        removed, kept = await asyncio.to_thread(_thin, client, policy, failed_dumps)
        reconciled = await reconcile(client, target.target_key)
    except ResticError as exc:
        raise PruneFailedError(_code(exc), str(exc)) from exc
    return PruneResult(
        removed=removed,
        kept=kept,
        forgotten_rows=reconciled.forgotten,
    )


async def run_prune_job(ctx: JobContext) -> dict[str, Any]:
    """``backup_prune``: thin the target the job's parameters name and record the run."""
    wire_id = str(ctx.params.get('target_id') or '')
    run_id = uuid.uuid4()
    async with ctx.session() as session:
        target = await targets_repo.get_by_id(session, uuid.UUID(wire_id))
        if target is None:
            raise JobFailedError('not_found', f'There is no backup place {wire_id}.')
        await runs_repo.fail_stale_prunes(session, target.target_key)
        await runs_repo.insert_prune_running(session, run_id, target.target_key, ctx.job_id)
        failed_dumps = await runs_repo.failed_dumps(session, target.target_key)
    try:
        result = await prune(target, targets.restic_client_for(target), failed_dumps=failed_dumps)
    except PruneFailedError as failure:
        logger.warning(
            'backup_prune_failed', target=target.name, code=failure.code, error=str(failure)
        )
        await _finish(ctx, run_id, 'failed', failure.code)
        raise JobFailedError(
            failure.code or 'prune_failed',
            words.ERROR_WORDS.get(failure.code or '', words.PRUNE_FAILED),
        ) from None
    await _finish(ctx, run_id, 'succeeded', None)
    return {
        'run_id': str(run_id),
        'removed': result.removed,
        'kept': result.kept,
        'forgotten_rows': result.forgotten_rows,
    }


async def _finish(ctx: JobContext, run_id: uuid.UUID, status: str, code: str | None) -> None:
    async with ctx.session() as session:
        await runs_repo.finish(
            session,
            run_id,
            status=status,
            error_code=code,
            db_snapshot=None,
            files_snapshots=(),
            schema_revision=None,
            manifest=None,
            bytes_added=None,
        )
