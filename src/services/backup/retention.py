"""Retention: thin a target's old restore points by its policy, then bring the index in line (chapter 11, L-SC).

``restic forget --group-by host,paths --keep-daily/--keep-weekly/--keep-monthly --prune`` with the target's own
counts (restic "forget": https://restic.readthedocs.io/en/stable/060_forget.html; the client fixes the host so
a container's name never splits the groups). A prune locks the repository, so the job shares the exclusive group
``backup`` with a backup, a check and a restore. After it the reconcile marks the runs whose dump is gone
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
    from src.clients.restic import ForgetResult
    from src.db.repos.backup_targets import TargetRow
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

UNLOCK_TIMEOUT_S: Final = 300.0
"""Removing the stale locks a killed worker left, before the prune takes its own."""
PRUNE_TIMEOUT_S: Final = 4 * 3600.0
"""One ``forget --prune`` of a large repository; the job kind's soft limit adds the reconcile and room."""


class Repository(Protocol):
    """The part of :class:`src.clients.restic.ResticClient` the prune calls."""

    def unlock(self, *, timeout_s: float) -> None: ...

    def forget(self, policy: RetentionPolicy, *, prune: bool, timeout_s: float) -> ForgetResult: ...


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


async def prune(
    target: TargetRow, client: Repository, *, reconcile: Reconcile = reconcile_mod.reconcile
) -> PruneResult:
    """Forget and prune by the target's policy, then reconcile.

    Raises:
        PruneFailedError: the policy keeps nothing, or restic or the listing failed; the reconcile does not run
            after a failed forget.
    """
    try:
        policy = policy_of(target)
    except ValueError as exc:
        raise PruneFailedError(None, str(exc)) from exc
    try:
        await asyncio.to_thread(client.unlock, timeout_s=UNLOCK_TIMEOUT_S)
        forgotten = await asyncio.to_thread(
            client.forget, policy, prune=True, timeout_s=PRUNE_TIMEOUT_S
        )
        reconciled = await reconcile(client, target.target_key)
    except ResticError as exc:
        raise PruneFailedError(_code(exc), str(exc)) from exc
    return PruneResult(
        removed=len(forgotten.removed),
        kept=forgotten.kept_count,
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
    try:
        result = await prune(target, targets.restic_client_for(target))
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
