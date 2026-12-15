"""Make spaces primary and queue what follows, as one unit of work.

A flip makes the library read the new vectors; the old primaries' clear runs and the rebuild of
what reads the primary (clusters, near-duplicate scores, the meanings build) must follow. The flip
and every ``jobs`` row it needs are written in ONE transaction, so a crash or an error between
them leaves nothing flipped and nothing queued, never a library that reads "ready" with stale
dependents and nothing to retry them. The ``jobs`` rows are the outbox (no second table): the
wake-up and the broker message go out only after the commit
(:class:`~src.services.jobs.service.Outbox`), and a message lost with the process is sent by the
reaper's rule c from the committed ``queued`` row.

References: SQLAlchemy 2.0 "Managing Transactions" and "Using SAVEPOINT"
(https://docs.sqlalchemy.org/en/20/orm/session_transaction.html): one demarcated block commits or
rolls back as a whole, and a rolled-back savepoint leaves the enclosing transaction in progress (the
``job_busy`` refusal of an insert); Celery's task guide, "Database transactions"
(https://docs.celeryq.dev/en/stable/userguide/tasks.html#database-transactions): a task enqueued
inside a transaction races with its commit, so it is sent only after the commit
(``delay_on_commit`` for Django; here :class:`~src.services.jobs.service.Outbox`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project, current_project_id
from src.core.exceptions import RequestRejectedError
from src.domain.embedding_spaces import Target
from src.services.embedding_spaces import flip, start
from src.services.embedding_spaces.dependents import is_job_busy, queue_dependents
from src.services.jobs.service import Outbox
from src.services.library.meanings import document


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


class WrongProjectBoundError(RuntimeError):
    """The project bound in this context is not the library the spaces belong to."""


def _require_bound(project_id: uuid.UUID) -> None:
    """Fail closed before anything is read or written: the meanings document and the project's
    other documents are read through the bound project, so it must be the one being flipped.

    Raises:
        ProjectNotBoundError: nothing is bound.
        WrongProjectBoundError: another project is bound.
    """
    bound = current_project_id()
    if bound != project_id:
        msg = (
            f'project {project_id} cannot be promoted from a context bound to '
            f'{current_project().record.slug!r}'
        )
        raise WrongProjectBoundError(msg)


async def promote_and_queue(
    session: AsyncSession,
    project_id: uuid.UUID,
    keys: Sequence[tuple[Target, str]],
    *,
    force: bool,
    retire_previous: bool,
    requested_by: str,
) -> list[flip.FlipResult]:
    """Flip ``keys`` (one fenced transaction, see :func:`flip.promote_all`) and queue, in that same
    transaction, the clear run of each retired primary and the dependents of each new primary;
    then send the wake-up and the messages.

    Any refusal or error before the commit leaves nothing flipped and nothing queued, so a rerun
    flips and queues everything. A clear that cannot start because another job works on that old
    space is left to ``switch.start_switch``, which queues the clear of a retiring space again.

    Raises:
        ProjectNotBoundError, WrongProjectBoundError: the library is not the bound project.
        EmbeddingSpaceError: a fence refused (409/404), the whole flip rolled back.
    """
    _require_bound(project_id)
    meanings_set = await document.load_set() if any(t is Target.FRAME for t, _key in keys) else None
    outbox = Outbox()

    async def queue(tx: AsyncSession, flipped: list[flip.FlipResult]) -> None:
        if retire_previous:
            for result in flipped:
                if result.previous is not None:
                    try:
                        await start.queue_clear(
                            tx,
                            project_id,
                            result.previous,
                            requested_by=requested_by,
                            outbox=outbox,
                        )
                    except RequestRejectedError as busy:
                        if not is_job_busy(busy):
                            raise
        for result in flipped:
            await queue_dependents(
                tx,
                project_id,
                result.primary,
                requested_by=requested_by,
                outbox=outbox,
                meanings_set=meanings_set,
            )

    flipped = await flip.promote_all(
        session,
        project_id,
        keys,
        force=force,
        retire_previous=retire_previous,
        in_transaction=queue,
    )
    await outbox.send(session, project_id)
    return flipped
