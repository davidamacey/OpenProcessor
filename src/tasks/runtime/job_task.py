"""The task wrapper: claim, heartbeat, run the handler, write the terminal state (02b section 3.1).

``run_job`` is what every registered job task calls with its job id. In order: read the job's
project and kind; refuse a project that was archived or deleted while the job waited; claim the
row in one statement (a second delivery, a cancelled, paused or finished row, or a spent retry
budget claims nothing and is acknowledged; so does a queued job of a held queue: its row and attempt
count stay as they are and its dispatch marker is cleared, so the resume sends it again; so does every
job but the backup queue's while the install is in maintenance, before any session is opened); start the
heartbeat thread; run the handler in an event loop of its own; stop the heartbeat; write the one fenced terminal write. A zero-row fence
write means the lease was lost: nothing is written.

The handler runs as a task of a loop this module owns, with a cooperative soft-limit timer of its
own. Celery raises ``SoftTimeLimitExceeded`` from a signal handler in the main thread, which is
where the loop runs; spike S1 item 7 showed that with ``asyncio.to_thread`` the exception, and so
the terminal write, waited for the worker thread to end. The timer cancels the handler task at
the soft limit instead, and the loop is closed without joining executor threads (``asyncio.run``
would join them), so ``failed (time_limit)`` is written at once. Celery's own limits stay the
backstop. ``revoke`` is never used.

The actor (chapter 13 INTERFACE section 7): the wrapper runs as the system; after the claim, the job's
scope is bound once as the person who started it (``requested_by_user_key`` of the claimed row), and a person
who is no longer an active member of the project fails the job at once with ``not_a_member`` or
``user_not_active`` (no retry: a retry cannot change the answer). The handler task is created under that
person, so every transaction it opens, and every job it starts, acts as them.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import structlog
from celery.exceptions import SoftTimeLimitExceeded
from sqlalchemy.exc import DBAPIError, OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from src.db.engine import bind_async_engine, get_sync_engine, new_task_async_engine
from src.db.repos import job_events, jobs as repo
from src.db.session import actor_refusal, system_actor
from src.domain import job_perf, job_states as js, job_timing
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.domain.job_failure import JobFailedError
from src.tasks.runtime import hooks, job_keys, job_metrics
from src.tasks.runtime.context import TIME_LIMIT_CANCEL, JobContext, JobResult, Paused, Yield
from src.tasks.runtime.event_wakeup import wake
from src.tasks.runtime.heartbeat import JobHeartbeat
from src.tasks.runtime.job_error import failure_message
from src.tasks.runtime.scoped import actor_transaction, head_transaction, job_actor, job_transaction
from src.utils.maintenance_state import queue_held


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.config.job_kinds.kind import JobKind
    from src.tasks.runtime.context import ClientFactory

logger = logging.getLogger(__name__)

UNAVAILABLE_PROJECT_STATUSES = frozenset({'archived', 'deleting', 'failed'})
SOFT_LIMIT_LEAD_S = 2.0
_MESSAGE_CHARS = 2000
_ACTOR_REFUSED = {
    'not_a_member': 'the person who started the job is not a member of its project',
    'user_not_active': 'the person who started the job is not an active account',
    'actor_not_set': 'the job could not bind an actor',
    'job_key_unavailable': 'the job has no person to call the API as: nobody started it and its project has no owner',
}


@dataclass(frozen=True)
class _Ran:
    """How the handler's run ended: ``return``, ``error``, ``cancelled``, ``time_limit``, ``exit``."""

    how: str
    value: Any = None
    error: BaseException | None = None


@dataclass(frozen=True)
class Ended:
    """What a delivery left the job as, once its terminal state is written: the row's status after the fenced write
    (``completed``, ``failed``, ``cancelled``, ``paused``, ``queued`` for a slice that yielded, ...). The hook of
    ``register_job(..., after_end=...)`` gets it, when the job's exclusive group is free again."""

    job_id: uuid.UUID
    project_id: uuid.UUID | None
    project_slug: str | None
    kind: str
    status: str


@dataclass(frozen=True)
class _Claim:
    job: repo.JobRow
    head: repo.JobHead
    api_key: job_keys.JobKeyHolder | None = None


def owner_id() -> str:
    return f'{socket.gethostname()}:{os.getpid()}'


def run_job(
    kind: JobKind,
    handler: Callable[[JobContext], Awaitable[Any]],
    client_factories: Mapping[str, ClientFactory],
    job_id_text: str,
) -> Ended | None:
    """Run one delivery of a job. Returns when the message may be acknowledged: what the job ended as, or ``None``
    when the delivery claimed nothing or lost its lease."""
    job_id = uuid.UUID(job_id_text)
    with system_actor(f'job runtime {kind.name}'):
        return _run_claimed(kind, handler, client_factories, job_id)


def _run_claimed(
    kind: JobKind,
    handler: Callable[[JobContext], Awaitable[Any]],
    client_factories: Mapping[str, ClientFactory],
    job_id: uuid.UUID,
) -> Ended | None:
    if queue_held(kind.queue):
        # Before any session: the row and its attempt count stay as they are, the marker is cleared,
        # and the reaper sends the job again once maintenance is over.
        _forget_marker(job_id)
        logger.info('claim_skipped job_id=%s reason=maintenance queue=%s', job_id, kind.queue)
        return None
    claim = _claim(job_id)
    if claim is None:
        return None
    refusal = _refused_actor(claim.job)
    if refusal is not None:
        _fail_claimed(claim, refusal)
        return None
    try:
        claim = replace(claim, api_key=_job_key_holder(kind, claim.job))
    except job_keys.JobKeyUnavailableError:
        _fail_claimed(claim, 'job_key_unavailable')
        return None
    beat = JobHeartbeat(job_id, claim.job.project_id, claim.job.fencing_token)
    beat.start()
    ran: _Ran | None = None
    started = time.monotonic()
    try:
        ran = _execute(kind, handler, client_factories, claim, beat)
    finally:
        beat.stop()
        _end_job_keys(job_id, kind)
        if ran is None:  # something outside the handler's own failures ended the delivery
            _write_interrupted(claim)
    moved = _finalize(kind, claim, beat, ran, time.monotonic() - started)
    if ran.how == 'exit' and ran.error is not None:  # a SystemExit: Celery requeues the message
        raise ran.error
    if moved is None:
        return None
    return Ended(moved.id, moved.project_id, claim.head.project_slug, kind.name, moved.status)


# --- claim ------------------------------------------------------------------------------------


def _claim(job_id: uuid.UUID) -> _Claim | None:
    with Session(get_sync_engine(), expire_on_commit=False) as session:
        with head_transaction(session):
            head = repo.read_head(session, job_id)
        if head is None:
            logger.warning('claim_skipped job_id=%s reason=missing', job_id)
            return None
        if head.project_status in UNAVAILABLE_PROJECT_STATUSES:
            _fail_unclaimed(
                session, head, 'project_unavailable', f'project is {head.project_status}'
            )
            return None
        with job_transaction(session, head.project_id):
            result = repo.claim(session, job_id, owner_id(), job_timing.LEASE_TTL_S)
            if isinstance(result, repo.Claimed):
                job_events.emit_state(session, result.job)
        if isinstance(result, repo.Claimed):
            _after_claim(head, result.job)
            return _Claim(result.job, head)
        _refused(session, head, result)
        return None


def _refused_actor(job: repo.JobRow) -> str | None:
    """Bind the job's scope once as its person; the database's refusal code, or ``None`` when it binds."""
    try:
        with (
            job_actor(job.requested_by_user_key, job.kind),
            Session(get_sync_engine()) as session,
            actor_transaction(session, job.project_id),
        ):
            session.connection()  # begins the transaction, so ``op_bind_scope`` runs
    except DBAPIError as exc:
        refusal = actor_refusal(exc)
        if refusal is None:
            raise
        return refusal
    return None


def _make_job_key(kind: JobKind, job: repo.JobRow) -> job_keys.JobKey:
    """One new key for the job, committed in a transaction of its own (a key must be readable by the
    API process the moment the handler sends it)."""
    assert job.project_id is not None  # ``api_scopes`` need a project kind
    with Session(get_sync_engine()) as session, head_transaction(session):
        return job_keys.mint(
            session,
            job_id=job.id,
            project_id=job.project_id,
            requested_by=job.requested_by_user_key,
            scopes=kind.api_scopes,
            kind=kind.name,
            soft_limit_s=kind.soft_limit_s,
        )


def _job_key_holder(kind: JobKind, job: repo.JobRow) -> job_keys.JobKeyHolder | None:
    """The job's API key, for a kind that calls the API (``JobKind.api_scopes``); ``None`` for the rest."""
    if not kind.api_scopes:
        return None
    return job_keys.JobKeyHolder(_make_job_key(kind, job), lambda: _make_job_key(kind, job))


def _end_job_keys(job_id: uuid.UUID, kind: JobKind) -> None:
    """Revoke every key of the job as its handler ends, whatever the outcome. A failed write is logged:
    the reaper revokes the keys of a job whose lease it loses and a key expires within a day, so a
    revoke that did not land is bounded, never silent."""
    if not kind.api_scopes:
        return
    try:
        with Session(get_sync_engine()) as session, head_transaction(session):
            job_keys.revoke_for_job(session, [job_id])
    except (SQLAlchemyError, OSError):
        logger.exception('job_key_revoke_failed job_id=%s', job_id)


def _fail_claimed(claim: _Claim, code: str) -> None:
    """A claimed job whose person the database refused: ``failed`` with that code, at once."""
    with (
        Session(get_sync_engine(), expire_on_commit=False) as session,
        job_transaction(session, claim.job.project_id),
    ):
        moved = _fail(session, claim.job, code, _ACTOR_REFUSED[code], 'failed')
        if moved is not None:
            job_events.emit_state(session, moved)
    if moved is not None:
        wake(claim.job.project_id)
    logger.warning('job_actor_refused job_id=%s code=%s', claim.job.id, code)


def _after_claim(head: repo.JobHead, job: repo.JobRow) -> None:
    structlog.contextvars.bind_contextvars(project=head.project_slug, attempt=job.attempt)
    _forget_marker(job.id)
    wake(job.project_id)


def _forget_marker(job_id: uuid.UUID) -> None:
    queue = hooks.queue_hooks()
    if queue is not None:
        try:
            queue.clear_queued(str(job_id))
        except hooks.HookError as exc:
            logger.warning('queued_marker_not_cleared job_id=%s error=%s', job_id, exc)


def _refused(session: Session, head: repo.JobHead, result: repo.ClaimRefused) -> None:
    if result.reason == 'exhausted':
        _fail_unclaimed(session, head, 'attempts_exhausted', 'every attempt ended in a failure')
        return
    if result.reason == 'queue_paused':
        _forget_marker(head.id)  # the row stays queued; the resume restarts its dispatch
    logger.info(
        'claim_skipped job_id=%s reason=%s status=%s', head.id, result.reason, result.status
    )


def _fail_unclaimed(session: Session, head: repo.JobHead, code: str, message: str) -> None:
    """A queued job that will not run: ``failed``, with its event."""
    with job_transaction(session, head.project_id):
        failed = repo.fail_queued(session, head.id, code, message)
        if failed is not None:
            job_events.emit_state(session, failed)
    if failed is not None:
        wake(head.project_id)
        logger.warning('job_failed_unclaimed job_id=%s code=%s', head.id, code)


# --- the run ----------------------------------------------------------------------------------


def _execute(
    kind: JobKind,
    handler: Callable[[JobContext], Awaitable[Any]],
    client_factories: Mapping[str, ClientFactory],
    claim: _Claim,
    beat: JobHeartbeat,
) -> _Ran:
    """Run the handler on a loop this function owns and closes without joining threads."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(_main(kind, handler, client_factories, claim, beat))
    except SoftTimeLimitExceeded:
        return _Ran('time_limit')
    except SystemExit as exc:
        return _Ran('exit', error=exc)
    finally:
        _cancel_leftovers(loop)
        loop.close()  # BaseEventLoop.close shuts the executor down without waiting


def _cancel_leftovers(loop: asyncio.AbstractEventLoop) -> None:
    pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
    for task in pending:
        task.cancel()
    if pending:
        try:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        except (SoftTimeLimitExceeded, SystemExit):
            logger.warning('leftover_tasks_not_awaited count=%s', len(pending))


def log_handler_error(ctx: JobContext, kind: JobKind, error: BaseException) -> None:
    """A handler that failed its job on purpose (a refusal with a stable code) is one WARNING;
    anything else is a fault and keeps its traceback."""
    if isinstance(error, JobFailedError):
        logger.warning(
            'job_failed job_id=%s kind=%s code=%s: %s', ctx.job_id, kind.name, error.code, error
        )
    else:
        logger.error('job_handler_failed job_id=%s kind=%s', ctx.job_id, kind.name, exc_info=error)


async def _main(
    kind: JobKind,
    handler: Callable[[JobContext], Awaitable[Any]],
    client_factories: Mapping[str, ClientFactory],
    claim: _Claim,
    beat: JobHeartbeat,
) -> _Ran:
    engine = new_task_async_engine(f'op-job-{kind.name}')
    ctx = JobContext(
        claim.job,
        kind=kind,
        project_slug=claim.head.project_slug,
        beat=beat,
        engine=engine,
        client_factories=client_factories,
    )
    loop = asyncio.get_running_loop()
    # The handler task copies the context it is created in, so every service it awaits (or
    # spawns a task for) reaches the database through this task's engine, not the API engine,
    # and acts as the job's person.
    with (
        bind_async_engine(engine),
        job_actor(claim.job.requested_by_user_key, kind.name),
        job_keys.carrying(claim.api_key),
    ):
        task = asyncio.ensure_future(handler(ctx))
    timed_out = False

    def soft_limit() -> None:
        nonlocal timed_out
        timed_out = True
        task.cancel(TIME_LIMIT_CANCEL)

    timer = loop.call_later(
        kind.soft_limit_s - min(SOFT_LIMIT_LEAD_S, kind.soft_limit_s * 0.1), soft_limit
    )
    try:
        await asyncio.wait({task})
        if task.cancelled():
            return _Ran('time_limit') if timed_out else _Ran('cancelled')
        error = task.exception()
        if isinstance(error, SoftTimeLimitExceeded):
            return _Ran('time_limit')
        if error is not None:
            log_handler_error(ctx, kind, error)
            return _Ran('error', error=error)
        await ctx.flush_progress()
        return _Ran('return', value=task.result())
    finally:
        timer.cancel()
        await ctx.aclose()
        await engine.dispose()


# --- the terminal write -----------------------------------------------------------------------


def _write_interrupted(claim: _Claim) -> None:
    """Best effort when something outside the handler (a signal, a crash) ends the delivery."""
    try:
        with (
            Session(get_sync_engine(), expire_on_commit=False) as session,
            job_transaction(session, claim.job.project_id),
        ):
            moved = repo.interrupt(session, claim.job.id, claim.job.fencing_token)
            if moved is not None:
                job_events.emit_state(session, moved)
    except (
        SQLAlchemyError,
        OSError,
    ):  # the exception that ended the delivery is the one to surface
        logger.exception('interrupt_write_failed job_id=%s', claim.job.id)


def _finalize(
    kind: JobKind, claim: _Claim, beat: JobHeartbeat, ran: _Ran, seconds: float
) -> repo.JobRow | None:
    """Write the terminal state of the delivery; the row as it now is, ``None`` when the lease was lost."""
    job = claim.job
    with Session(get_sync_engine(), expire_on_commit=False) as session:
        with job_transaction(session, job.project_id):
            moved, dispatch = _write_terminal(session, kind, claim, beat, ran)
            if moved is not None:
                job_events.emit_state(session, moved)
        if moved is None:
            logger.warning('lease_lost job_id=%s token=%s', job.id, job.fencing_token)
            return None
        job_metrics.observe_delivery(kind.name, moved.status, seconds)
        wake(job.project_id)
        if dispatch and moved.status == js.QUEUED:
            _dispatch_again(session, kind, claim, moved)
        return moved


def _gave_up_the_lease(beat: JobHeartbeat, ran: _Ran) -> bool:
    """The holder stopped because it could not renew its lease, so how its handler ended says nothing about the
    work: ``ctx.cancelled()`` turned true and the handler returned early, or its last write outlasted the
    outage budget (``context.DB_OUTAGE_BUDGET_S``). The row may still be ours when the database is back before
    the reaper has run."""
    if beat.lost.is_set():
        return True
    return isinstance(ran.error, OperationalError) and not beat.may_write()


def _write_terminal(
    session: Session, kind: JobKind, claim: _Claim, beat: JobHeartbeat, ran: _Ran
) -> tuple[repo.JobRow | None, bool]:
    """The fenced write for how the run ended. The second value says to dispatch afterwards."""
    job = claim.job
    token = job.fencing_token
    if ran.how == 'exit':
        return repo.interrupt(session, job.id, token), False
    if ran.how == 'time_limit':
        return _fail(
            session, job, 'time_limit', 'the soft time limit was reached', 'time_limit'
        ), False
    if _gave_up_the_lease(beat, ran):  # what the reaper would write; the job can resume
        return repo.interrupt(session, job.id, token), False
    if ran.how == 'cancelled':
        return repo.finish(session, job.id, token, status=js.CANCELLED, outcome='cancelled'), False
    if ran.how == 'error':
        refusal = actor_refusal(ran.error) if ran.error is not None else None
        if refusal is not None:  # the person lost the project or the account while the job ran
            return _fail(session, job, refusal, _ACTOR_REFUSED[refusal], 'failed'), False
        # Both carry their own stable code; a refusal of the project's space cannot succeed on a
        # retry, so it ends the job like any other failure of the handler: once.
        if isinstance(ran.error, JobFailedError | EmbeddingSpaceError):
            return _fail(
                session, job, ran.error.code, str(ran.error)[:_MESSAGE_CHARS], 'failed'
            ), False
        message = failure_message(ran.error)[:_MESSAGE_CHARS]
        return _fail(session, job, 'handler_error', message, 'failed'), False
    return _write_returned(session, kind, claim, beat, ran.value)


def _fail(
    session: Session, job: repo.JobRow, code: str, message: str, outcome: str
) -> repo.JobRow | None:
    return repo.finish(
        session,
        job.id,
        job.fencing_token,
        status=js.FAILED,
        outcome=outcome,
        error_code=code,
        error_message=message,
    )


def _write_returned(
    session: Session, kind: JobKind, claim: _Claim, beat: JobHeartbeat, value: Any
) -> tuple[repo.JobRow | None, bool]:
    job = claim.job
    token = job.fencing_token
    result, with_errors = _unwrap(value)
    if beat.cancel_requested.is_set():
        return (
            repo.finish(
                session,
                job.id,
                token,
                status=js.CANCELLED,
                outcome='cancelled',
                result=_mapping(result),
            ),
            False,
        )
    if isinstance(value, Paused) or (isinstance(value, Yield) and beat.pause_requested.is_set()):
        if kind.pausable:
            reason = value.reason if isinstance(value, Paused) else None
            moved = repo.pause_running(session, job.id, token, reason)
            if moved is None and reason is None:  # taken back after the handler saw it: run again
                return repo.queue_yield(session, job.id, token), True
            return moved, False
        return _fail(session, job, 'job_not_pausable', f'{kind.name} cannot pause', 'failed'), False
    if isinstance(value, Yield):
        if kind.slice_s is None:
            return _fail(
                session, job, 'yield_not_allowed', f'{kind.name} has no slice_s', 'failed'
            ), False
        return repo.queue_yield(session, job.id, token), True
    try:
        stored = _mapping(result)
        job_perf.check_result(kind.name, stored)
    except (job_perf.ResultCheckError, TypeError) as exc:
        return _fail(session, job, 'result_invalid', str(exc)[:_MESSAGE_CHARS], 'failed'), False
    status = js.COMPLETED_WITH_ERRORS if with_errors else js.COMPLETED
    return repo.finish(session, job.id, token, status=status, outcome=status, result=stored), False


def _unwrap(value: Any) -> tuple[Any, bool]:
    if isinstance(value, JobResult):
        return value.result, value.with_errors
    return value, False


def _mapping(result: Any) -> Mapping[str, Any] | None:
    if result is None or isinstance(result, (Yield, Paused)):
        return None
    if isinstance(result, Mapping):
        return result
    raise TypeError(
        f'a handler returns a mapping, JobResult, Yield or Paused, not {type(result).__name__}'
    )


def _dispatch_again(session: Session, kind: JobKind, claim: _Claim, moved: repo.JobRow) -> None:
    """After a yield: send the message again and record it; rule c catches a failed send."""
    queue = hooks.queue_hooks()
    if queue is None:
        logger.error('yield_without_queue_hooks job_id=%s (reaper rule c will dispatch)', moved.id)
        return
    try:
        queue.enqueue(kind.task_name, job_id=str(moved.id))
        queue.mark_queued(str(moved.id), ttl_s=kind.max_queue_wait_s)
    except hooks.HookError as exc:  # the row stays queued for rule c
        logger.warning('yield_dispatch_failed job_id=%s error=%s', moved.id, exc)
        return
    with job_transaction(session, claim.job.project_id):
        repo.mark_dispatched(session, moved.id)
