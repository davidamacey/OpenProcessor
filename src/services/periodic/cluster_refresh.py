"""``op.periodic.cluster_refresh``: start a ``cluster_run`` when a project's item pool has grown.

Per project, under the ``CLUSTER_REFRESH`` advisory lock: read the project's active item
clustering profile (its ``refresh`` rule), observe the pool, the unfinished region work, recent
ingest, live runs and a live assist loop, let ``refresh_schedule.step`` decide, and start the run
with ``cluster_run`` (research clustering 5.2). Nothing is queued unless a ``cluster`` consumer
refreshed its ``worker_capabilities`` row within the last minute, so work is never left for
a worker that is not there. The project's clock (``cluster_refresh_clock``) carries deferral and
backoff from one tick to the next.
"""

from __future__ import annotations

import time
import uuid
from typing import TYPE_CHECKING

from src.config.advisory_locks import CLUSTER_REFRESH
from src.config.cluster_profile import DEFAULT_REFRESH_INTERVAL_S, REFRESH_INTERVAL_ENV
from src.config.env import env_int
from src.config.queue import TaskQueues
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.queries.cluster_pool import residual_pool_where
from src.db.repos import worker_liveness
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.export_counts import pending_region_items
from src.db.repos.photos import photo_added_since
from src.db.repos.vector_search import count_filtered
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import parse_dashed
from src.services.clustering.job import load_profile, start_run
from src.services.clustering.partitions import list_partitions
from src.services.clustering.refresh_schedule import (
    ACTIVE_JOB_STATUSES,
    Action,
    Observation,
    Policy,
    ProjectSchedule,
    settle_window_s,
    step,
)
from src.services.curation import processing_store
from src.services.curation.assist_loop import service as assist_loop
from src.services.curation.policy_doc_store import PolicyConflictError
from src.services.embedding_spaces.resolve import embedding_space
from src.services.jobs import status as job_status
from src.services.periodic.cluster_refresh_clock import (
    RefreshState,
    load_refresh_state,
    save_refresh_state,
)
from src.services.periodic.runner import TickProject, TickReport, for_each_project


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


logger = get_logger(__name__)

REQUESTER = 'beat'
TARGET = 'item'
KIND = 'cluster_run'
_FINISHED_PARTITION = frozenset({'ready', 'discarded'})
POOL_COUNT_CAP = 100_000_000


def refresh_interval_s() -> int:
    """The beat interval (``0`` turns the tick off); ingest within :func:`settle_window_s` of it counts as recent."""
    return env_int(REFRESH_INTERVAL_ENV, DEFAULT_REFRESH_INTERVAL_S, minimum=0)


async def _consumer_live() -> bool:
    async with async_session_factory()() as session, deployment_tx(session, 'cluster consumer'):
        return await worker_liveness.live_consumers(session, TaskQueues.CLUSTER) > 0


async def _pool_size(session: AsyncSession, project: uuid.UUID) -> int:
    """The items the next run would fit: the residual pool of the primary item space."""
    space = await get_primary_space(session, project, Target.ITEM)
    if space is None:
        return 0
    pool = residual_pool_where(exclude_holdout=False)
    return await count_filtered(
        session,
        project,
        target=Target.ITEM,
        table=space.vector_table,
        where=pool.where,
        params=pool.params,
        cap=POOL_COUNT_CAP,
    )


async def _pool_facts(project: uuid.UUID, settle_s: int) -> tuple[int, int, bool]:
    """``(pool size, items waiting for the region stage, any photo stored within settle_s)``.

    Both sides of the recent-photo comparison are the database clock, so no clock skew between the
    ingest host and a search node shifts the window."""
    async with async_session_factory()() as session, project_tx(session, project):
        return (
            await _pool_size(session, project),
            await pending_region_items(session, project),
            await photo_added_since(session, project, settle_s),
        )


async def _loop_live() -> bool:
    async with async_session_factory()() as session:
        try:
            await assist_loop.require_no_live_loop(session)
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'assist_loop_running':
                return True
            raise
    return False


async def _tracked_status(project: uuid.UUID, job_id: str | None) -> str | None:
    if job_id is None:
        return None
    job = parse_dashed(job_id)
    if job is None:
        return 'lost'
    async with async_session_factory()() as session:
        try:
            return (await job_status.get_job(session, job, project=project)).status
        except RequestRejectedError:
            return 'lost'


async def _live_run(project: uuid.UUID) -> bool:
    async with async_session_factory()() as session:
        page = await job_status.list_jobs(
            session,
            project=project,
            kinds=(KIND,),
            statuses=tuple(sorted(ACTIVE_JOB_STATUSES)),
            limit=1,
        )
    return bool(page.items)


async def _built_pool(project: uuid.UUID, level: str, vector_field: str) -> int:
    """Pool size of the newest partition of this space that finished (ready, or later discarded)."""
    async with async_session_factory()() as session, project_tx(session, project):
        for row in await list_partitions(session, target=TARGET, limit=50):
            if (
                row.level == level
                and row.embedding_field == vector_field
                and row.status in _FINISHED_PARTITION
            ):
                return row.n_items or 0
    return 0


def _clock(state: RefreshState) -> ProjectSchedule:
    return ProjectSchedule(
        prev_count=state.prev_count,
        pending_since=state.pending_since,
        retry_not_before=state.retry_not_before,
        job_id=state.job_id,
    )


def _same(state: RefreshState, sched: ProjectSchedule) -> bool:
    return (state.prev_count, state.pending_since, state.retry_not_before, state.job_id) == (
        sched.prev_count,
        sched.pending_since,
        sched.retry_not_before,
        sched.job_id,
    )


async def _start(project: uuid.UUID, level: str, vector_field: str) -> str | None:
    """The new run's job id; ``None`` when a run of this space is already live."""
    async with async_session_factory()() as session:
        try:
            started = await start_run(
                session,
                project,
                target=TARGET,
                level=level,
                embedding_field=vector_field,
                requested_by=REQUESTER,
            )
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
                return None
            raise
    return str(started.job.id)


async def _refresh(project: TickProject, now: float, interval_s: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project.id):
        if not await processing_store.runs_stage(
            session, project.id, project.record.kind, 'clustering'
        ):
            return
    if not await _consumer_live():
        logger.info('cluster_refresh_no_consumer', project=project.slug)
        return
    space = await embedding_space(Target.ITEM)
    async with async_session_factory()() as session, project_tx(session, project.id):
        profile, _pin = await load_profile(session, project.id, TARGET, space.vector_field)
    state = await load_refresh_state()
    sched = _clock(state)
    built = await _built_pool(project.id, profile.level, space.vector_field)
    count, unfinished, recent = await _pool_facts(
        project.id, settle_window_s(interval_s, built=built)
    )
    action = step(
        sched,
        Observation(
            count=count,
            built=built,
            unfinished=unfinished,
            tracked_status=await _tracked_status(project.id, sched.job_id),
            busy=await _live_run(project.id),
            loop_live=await _loop_live(),
            recent_ingest=recent,
        ),
        now,
        Policy(
            threshold=profile.refresh.growth_threshold,
            max_deferral_s=profile.refresh.max_deferral_s,
            retry_backoff_s=profile.refresh.retry_backoff_s,
        ),
    )
    if action is Action.START:
        job_id = await _start(project.id, profile.level, space.vector_field)
        if job_id is not None:
            sched.on_started(job_id)
    logger.info(
        'cluster_refresh', project=project.slug, count=count, action=action.value, run=sched.job_id
    )
    if _same(state, sched):
        return
    try:
        await save_refresh_state(
            RefreshState(
                revision=state.revision,
                prev_count=sched.prev_count,
                pending_since=sched.pending_since,
                retry_not_before=sched.retry_not_before,
                job_id=sched.job_id,
            )
        )
    except PolicyConflictError:
        logger.warning('cluster_refresh_state_conflict', project=project.slug)


async def tick(*, now: float | None = None) -> TickReport:
    clock = time.time() if now is None else now
    interval_s = refresh_interval_s()

    async def one(project: TickProject) -> None:
        await _refresh(project, clock, interval_s)

    return await for_each_project(CLUSTER_REFRESH, one, task='op.periodic.cluster_refresh')
