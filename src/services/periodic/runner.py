"""The frame every periodic task body runs in (02b section 4.1).

A tick is a plain Celery task that starts a short asyncio program on the child's own event loop
(``run_with_tick_engine``: a small pooled engine bound for the program, disposed after it, so
the tick's projects reuse connections instead of opening one per checkout). Bodies that must not overlap themselves take a
transaction-level advisory lock,
``pg_try_advisory_xact_lock(class, obj)``: false means another tick holds it and this one skips.
The lock transaction stays open while the body runs and ends (releasing the lock) when the body
returns, and it works behind a transaction pooler
(https://www.postgresql.org/docs/current/explicit-locking.html#ADVISORY-LOCKS).

A per-project body runs once per active, unpaused project with that project bound. One project's
failure does not stop the others; the tick raises :class:`PeriodicTickError` at the end, so the
failure is on the task, not only in a log line.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.engine import current_async_engine, get_sync_engine, run_with_tick_engine
from src.db.repos import projects as projects_repo, tick_locks
from src.db.session import async_session_factory, project_tx, sync_deployment_tx, system_actor
from src.services.jobs.service import Outbox, start_job
from src.services.projects.records import record_from_row
from src.utils.maintenance_state import tick_held


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Awaitable, Callable, Mapping

    from src.config.projects import ProjectRecord

logger = get_logger(__name__)

BEAT_REQUESTER = 'beat'


@dataclass(frozen=True)
class TickProject:
    """One project a tick acts on: its id, its advisory-lock key and the record to bind."""

    id: uuid.UUID
    slug: str
    lock_key: int
    record: ProjectRecord


@dataclass
class TickReport:
    done: list[str] = field(default_factory=list)
    skipped_busy: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


class PeriodicTickError(RuntimeError):
    """A tick ran every project it could and at least one failed."""


def read_tick_projects() -> list[TickProject]:
    """Every ``active`` project that is not paused, sorted by slug (sync; call off the loop). Read as
    the system: a tick belongs to no person."""
    with (
        system_actor('periodic tick projects'),
        Session(get_sync_engine()) as session,
        sync_deployment_tx(session, 'periodic tick projects'),
    ):
        rows = projects_repo.list_projects_sync(session)
        return [
            TickProject(r.id, r.slug, r.lock_key, record_from_row(r))
            for r in sorted(rows, key=lambda r: r.slug)
            if r.status == 'active' and r.paused_at is None
        ]


@asynccontextmanager
async def tick_lock(lock_class: int, obj: int = 0) -> AsyncIterator[bool]:
    """``True`` while this tick holds ``(lock_class, obj)``; ``False`` when another tick does."""
    async with current_async_engine().connect() as conn, conn.begin():
        yield await tick_locks.try_xact_lock(conn, lock_class, obj)


async def for_each_project(
    lock_class: int,
    body: Callable[[TickProject], Awaitable[object]],
    *,
    task: str,
) -> TickReport:
    """Run ``body`` for each tickable project under its advisory lock, the project bound, as the
    system."""
    report = TickReport()
    for project in await asyncio.to_thread(read_tick_projects):
        try:
            async with tick_lock(lock_class, project.lock_key) as held:
                if not held:
                    report.skipped_busy.append(project.slug)
                    continue
                with bind_project(project.record), system_actor(f'periodic {task}'):
                    await body(project)
            report.done.append(project.slug)
        except (SQLAlchemyError, RequestRejectedError, OSError) as exc:
            logger.warning(
                'periodic_project_failed', task=task, project=project.slug, error=str(exc)
            )
            report.failed[project.slug] = f'{type(exc).__name__}: {exc}'
    if report.failed:
        raise PeriodicTickError(f'{task}: {report.failed}')
    return report


async def start_job_or_busy(
    project_id: uuid.UUID | None,
    kind: str,
    key: str,
    *,
    params: Mapping[str, Any] | None = None,
    requested_by: str = BEAT_REQUESTER,
    parent_job_id: uuid.UUID | None = None,
    new_only: bool = False,
) -> bool:
    """Start ``kind`` as the beat (or as a job's follow-up: ``requested_by`` and ``parent_job_id``);
    ``False`` when a job of its exclusive group is already live.

    The idempotency ``key`` carries the tick's time slot (or the parent job's id), so a message
    delivered twice starts one job; with ``new_only`` such a repeat answers ``False`` too.

    A project job's row is committed before its message is sent (:class:`~src.services.jobs.service.Outbox`):
    with the broker away it stays ``queued`` for the reaper, so work that has no other start is not
    lost. A deployment-wide job has no outbox: its start answers 503 ``queue_unavailable``.
    """
    outbox = None if project_id is None else Outbox()
    async with async_session_factory()() as session:
        try:
            async with nullcontext() if project_id is None else project_tx(session, project_id):
                started = await start_job(
                    session,
                    kind,
                    project_id,
                    params=params or {},
                    parent_job_id=parent_job_id,
                    requested_by=requested_by,
                    idempotency_key=key,
                    outbox=outbox,
                )
        except RequestRejectedError as exc:
            if isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy':
                return False
            raise
        if outbox is not None and project_id is not None:
            await outbox.send(session, project_id)
    return started.created if new_only else True


def run_periodic[T](name: str, body: Awaitable[T]) -> T | None:
    """Run one tick's coroutine on a new event loop with its own engine bound.

    While the install is in maintenance the tick is skipped (``None``) and its body is never awaited,
    except the one tick that nudges a stalled restore (``backup_maintenance``).
    """
    if tick_held(name):
        logger.info('periodic_tick_skipped', task=name, reason='maintenance')
        if isinstance(body, Coroutine):
            body.close()  # never awaited: closing it avoids the "was never awaited" warning
        return None
    return asyncio.run(run_with_tick_engine(body, f'op-periodic-{name}'))


__all__ = [
    'BEAT_REQUESTER',
    'PeriodicTickError',
    'TickProject',
    'TickReport',
    'for_each_project',
    'read_tick_projects',
    'run_periodic',
    'start_job_or_busy',
    'tick_lock',
]
