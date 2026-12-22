"""The queues page: what each pausable queue holds, hold and resume, retry and clear what failed.

A hold is a deployment-wide row (:mod:`src.db.repos.queue_controls`); the worker's claim and the reaper
obey it, so a message already sent to the broker is held too. Celery's worker remote control
(``cancel_consumer``, ``add_consumer``) is not used: the job table is the queue's truth and the broker only
carries job ids (https://docs.celeryq.dev/en/stable/userguide/workers.html). A job of a pausable kind that is
running when its queue is held is asked to pause at its next step, with the reason ``queue_paused``; the
reaper puts it back in the queue when the queue runs again (a job a person paused has the reason ``user`` and
stays paused). A running job of any other kind finishes what it started.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

from src.config.job_kinds import KINDS
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    gpu_arbiter as arbiter_repo,
    job_events,
    jobs as jobs_repo,
    jobs_reaper,
    library_stage_runs as stage_repo,
    queue_controls as repo,
)
from src.db.session import deployment_tx, project_tx
from src.domain import gpu_arbiter_state as arbiter_state, job_states as js
from src.domain.queue_words import (
    COUNT_LABELS,
    COUNT_OF_STATUS,
    EXEMPT_KINDS,
    PAUSABLE_QUEUES,
    QUEUE_LABELS,
    QUEUES_SENTENCE,
    STAGES,
    gpu_hold_reason,
    kind_word,
    kinds_of,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_running import GpuHold, Queues, QueueStage, QueueState
from src.services.jobs.blockers import QUEUE_PAUSED
from src.services.jobs.service import pause_job, start_job
from src.services.library import send_to_project
from src.services.library.video.dispatch import video_backlog
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

REQUESTER = 'api'
CLEAR_BATCHES = 50
"""Batches of ``jobs_reaper.BATCH`` rows one clear removes at most, so a request stays bounded."""


def _require_pausable(queue: str) -> None:
    if queue not in PAUSABLE_QUEUES:
        raise rejection(404, 'not_found', f'There is no queue named {queue}.')


def _gpu_holds(value: object, claim_kinds: list[str]) -> dict[str, GpuHold]:
    """The sequencer's hold per held queue, from the stored document and the kinds of the running claims."""
    record = arbiter_state.sequencer_record(value)
    since = dt.datetime.fromtimestamp(record.at, dt.UTC).isoformat() if record.at else None
    hold = GpuHold(since=since, reason=gpu_hold_reason(claim_kinds))
    return dict.fromkeys(record.held_queues, hold)


def _states(
    controls: dict[str, repo.QueueControl],
    counts: dict[tuple[str, str], int],
    holds: dict[str, GpuHold],
) -> list[QueueState]:
    states = []
    for queue in PAUSABLE_QUEUES:
        tally = dict.fromkeys(COUNT_LABELS, 0)
        for (kind, status), n in counts.items():
            if KINDS[kind].queue == queue:
                tally[COUNT_OF_STATUS[status]] += n
        control = controls.get(queue)
        states.append(
            QueueState(
                queue=queue,
                label=QUEUE_LABELS[queue],
                paused=control is not None and control.paused_at is not None,
                counts=tally,
                gpu_hold=holds.get(queue),
            )
        )
    return states


def _stages(waiting: dict[tuple[str, str], int]) -> list[QueueStage]:
    return [
        QueueStage(
            stage=s.stage,
            label=s.label,
            job_kind=s.job_kind,
            n_missing=sum(waiting.get((s.ledger_kind, state), 0) for state in s.ledger_states),
        )
        for s in STAGES
    ]


async def _read_gpu_holds(session: AsyncSession) -> dict[str, GpuHold]:
    """The sequencer's hold and the running GPU claims, which are deployment-wide (not this library's)."""
    async with deployment_tx(session, 'read the GPU sequencer hold for the queues page'):
        value = await session.run_sync(arbiter_repo.read_value)
        if not arbiter_state.sequencer_record(value).held_queues:
            return {}
        claims = await session.run_sync(arbiter_repo.active_claims)
    return _gpu_holds(value, [c.kind for c in claims])


async def read_queues(
    session: AsyncSession, project: uuid.UUID, sentence: str = QUEUES_SENTENCE
) -> Queues:
    """``GET {L}/queues``: the pausable queues, this library's jobs in each by state, and the stages."""
    kinds = [k for queue in PAUSABLE_QUEUES for k in kinds_of(queue)]
    async with project_tx(session, project):
        controls = await session.run_sync(repo.read_all)
        counts = await session.run_sync(
            lambda s: repo.job_counts(s, project, kinds, sorted(COUNT_OF_STATUS))
        )
        waiting = await session.run_sync(
            lambda s: stage_repo.open_counts(s, project, [st.ledger_kind for st in STAGES])
        )
        backlog = await video_backlog(session, project)
    holds = await _read_gpu_holds(session)
    return Queues(
        queues=_states(controls, counts, holds),
        stages=_stages(waiting),
        count_labels=dict(COUNT_LABELS),
        sentence=sentence,
        video_backlog=backlog,
    )


def _emit_all(session: Session, rows: list[jobs_repo.JobRow]) -> None:
    for row in rows:
        job_events.emit_state(session, row)


async def _ask_to_pause(session: AsyncSession, running: list[repo.RunningJob]) -> tuple[int, int]:
    """Ask each running job of a pausable kind to pause at its next step; ``(asked, finishing)``.

    ``finishing`` counts the running jobs that are not asked (another kind, an erasure, one being
    cancelled). A job that finished between the read and the ask refuses (409) and is in neither.
    """
    asked = finishing = 0
    for job in running:
        if job.status != js.RUNNING or not KINDS[job.kind].pausable or job.kind in EXEMPT_KINDS:
            finishing += 1
            continue
        try:
            await pause_job(session, job.id, job.project_id, reason=QUEUE_PAUSED)
        except RequestRejectedError:
            continue
        asked += 1
    return asked, finishing


async def pause_queue(session: AsyncSession, project: uuid.UUID, queue: str) -> Queues:
    """Hold the queue for every library; idempotent. Running jobs of a pausable kind are asked to pause at
    their next step; the others finish, and the answer counts both."""
    _require_pausable(queue)
    async with deployment_tx(session, 'hold a queue for every library'):
        await session.run_sync(lambda s: repo.pause(s, queue, REQUESTER))
        running = await session.run_sync(lambda s: repo.running_jobs(s, queue))
    asked, finishing = await _ask_to_pause(session, running)
    sentence = f'{QUEUE_LABELS[queue]} is paused for every library on this server.'
    if asked:
        who = 'running job will pause at its' if asked == 1 else 'running jobs will pause at their'
        sentence += f' {asked} {who} next step.'
    if finishing:
        noun = 'job that is' if finishing == 1 else 'jobs that are'
        sentence += f' {finishing} {noun} running now will finish what they started.'
    return await read_queues(session, project, sentence)


async def resume_queue(session: AsyncSession, project: uuid.UUID, queue: str) -> Queues:
    """Release the queue; its waiting jobs start their wait again and the reaper sends them within a tick.

    A job the hold asked to pause that has not paused yet keeps running; one that paused is put back in the
    queue by the reaper (rule h). A job a person paused stays paused.
    """
    _require_pausable(queue)
    async with deployment_tx(session, 'release a queue for every library'):
        released = await session.run_sync(lambda s: repo.resume(s, queue))
        if released:
            await session.run_sync(lambda s: repo.restart_waits(s, queue))
            asks = await session.run_sync(lambda s: jobs_reaper.clear_queue_pause_asks(s, queue))
            await session.run_sync(_emit_all, asks)
    return await read_queues(session, project, f'{QUEUE_LABELS[queue]} is running again.')


async def retry_job(session: AsyncSession, project: uuid.UUID, job_id: uuid.UUID) -> JobRefWire:
    """A failed job again, as a new job of the same kind and parameters; the old row keeps its history."""
    async with project_tx(session, project):
        failed = await session.run_sync(lambda s: jobs_repo.get(s, job_id, project))
    if failed is None:
        raise rejection(404, 'not_found', 'This job is not in your library.')
    if failed.status != js.FAILED:
        raise rejection(409, 'invalid_transition', 'Only a failed job can be tried again.')
    with_rows = None
    if failed.kind == 'library_send':
        with_rows = await send_to_project.retry_rows(session, project, failed)
    started = await start_job(
        session,
        failed.kind,
        project,
        params=dict(failed.params or {}),
        scope=failed.scope,
        requested_by=REQUESTER,
        with_rows=with_rows,
    )
    word = kind_word(failed.kind)
    return JobRefWire(kind=failed.kind, kind_label=word, id=str(started.job.id), label=word)


async def clear_failed(
    session: AsyncSession, project: uuid.UUID, queue: str, confirm_count: int
) -> Queues:
    """Remove this library's failed jobs of the queue's kinds, once the served count is confirmed.

    The retention delete of the reaper (rule f), narrowed to the project, the kinds and ``failed``: a failed
    job that a run or an import still points at is kept, as it is there.
    """
    _require_pausable(queue)
    kinds = kinds_of(queue)
    async with project_tx(session, project):
        counts = await session.run_sync(lambda s: repo.job_counts(s, project, kinds, [js.FAILED]))
        failed = sum(counts.values())
        if confirm_count != failed:
            raise rejection(
                409,
                'confirm_mismatch',
                f'{failed} failed jobs are in this queue now, not {confirm_count}. Look again.',
            )
        removed = 0
        for _ in range(CLEAR_BATCHES):
            batch = await session.run_sync(
                lambda s: jobs_reaper.delete_old_terminal_jobs(
                    s,
                    dt.timedelta(0),
                    project_id=project,
                    kinds=kinds,
                    statuses=(js.FAILED,),
                )
            )
            removed += batch
            if batch < jobs_reaper.BATCH:
                break
    return await read_queues(session, project, f'Removed {removed} failed jobs.')
