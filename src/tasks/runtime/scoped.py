"""The transaction scope and the actor of a job's work.

A job's rows are read first under deployment scope (the project is not known until the row is
read); every later write of the wrapper runs in the job's project scope, so a bug cannot touch
another project's rows. A deployment-wide job (no project) has no narrower scope.

The actor (chapter 13 INTERFACE section 7): the wrapper's own reads and writes (the claim, the heartbeat,
the terminal state) are the system's; the handler acts as the person who started the job
(``jobs.requested_by_user_key``, read from the claimed row, never from the message), or as the system when no
person did (a tick). Every task body of an app built by ``build_app`` runs as the system first
(:class:`SystemActorTask`, the app's ``task_cls``), so a task that is not a job never runs without an actor.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from celery import Task

from src.db.session import (
    bind_user_actor,
    deployment_tx,
    project_tx,
    sync_deployment_tx,
    sync_project_tx,
    system_actor,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator
    from contextlib import AbstractAsyncContextManager, AbstractContextManager

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

    from src.db.session import Actor


class SystemActorTask(Task):
    """The base class of every task of an app built by ``build_app``: the body runs as the system.

    Celery calls a task class's own ``__call__`` around ``run`` when it defines one (Celery user
    guide, Tasks, "Custom task classes"; the app's ``task_cls`` is the base of every task it makes).
    A job task's body (``run_job``) then binds the job's person for its handler.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        with system_actor(f'celery task {self.name}'):
            return super().__call__(*args, **kwargs)


def job_actor(user_key: int | None, kind: str) -> AbstractContextManager[Actor]:
    """The handler's actor: the person who started the job, or the system for a job no person started."""
    if user_key is None:
        return system_actor(f'job {kind} started by no person')
    return bind_user_actor(user_key)


def actor_transaction(
    session: Session, project_id: uuid.UUID | None
) -> AbstractContextManager[Session]:
    """The job's scope under the actor of the context (the handler's): what the database checks."""
    if project_id is None:
        return sync_deployment_tx(session, 'job runtime binds the person of a deployment-wide job')
    return sync_project_tx(session, project_id)


@contextmanager
def job_transaction(session: Session, project_id: uuid.UUID | None) -> Iterator[Session]:
    """The wrapper's own write, as the system. Commits on a clean exit and rolls back on any error."""
    with system_actor('job runtime write'):
        if project_id is None:
            scope = sync_deployment_tx(session, 'job runtime write of a deployment-wide job')
        else:
            scope = sync_project_tx(session, project_id)
        with scope:
            yield session


@contextmanager
def head_transaction(session: Session) -> Iterator[Session]:
    """Deployment scope as the system, for the one read that finds a job's project and kind."""
    with (
        system_actor('job runtime reads a job by id'),
        sync_deployment_tx(session, 'job runtime reads the project and kind of a job by id'),
    ):
        yield session


def async_job_transaction(
    session: AsyncSession, project_id: uuid.UUID | None
) -> AbstractAsyncContextManager[AsyncSession]:
    """The async twin, for the handler's own writes on the per-task engine, under the handler's actor."""
    if project_id is None:
        return deployment_tx(session, 'job runtime write of a deployment-wide job')
    return project_tx(session, project_id)
