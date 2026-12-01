"""Start a library's meanings build (``library_meanings_build``) when its photo run ends.

A photo is eligible for albums, memories, Today and featured only once the ``meanings`` ledger has closed
it (``UTILITY_SQL``), and the build that closes it started only from the nightly tick, the route and an
encoder switch. So a photo that arrived by day waited for the night. A build now also starts when a
library's photo run ends (:func:`start_after_run`) and a photo waits on the ledger, so the work is
incremental: the build takes only the photos the ledger has not closed.

A photo that arrives while a build runs is taken by that build (:func:`build.drain` reads the list again).
The job kind's exclusive group ``library_meanings`` collapses a burst of run ends into one build: a
start while one is queued or running answers ``job_busy``, which is not an error. The idempotency key is
the run's job id, so a redelivered run starts one. A library with meanings off, or a workspace project,
starts nothing, and a start that fails does not fail the finished run: the nightly tick catches up. The
job itself waits while the project is paused or the GPU is claimed, as any job does.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.project_context import current_project
from src.db.session import async_session_factory
from src.services.library.meanings.build import JOB_KIND, wants_run
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid

REQUESTER: Final = 'library-meanings-chain'


async def photos_wait(project_id: uuid.UUID) -> bool:
    """Whether the build has work: meanings on and a photo waiting on the ledger, or the shipped set
    not yet loaded (the nightly tick's own question)."""
    async with async_session_factory()() as session:
        return await wants_run(session, project_id)


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the build after the photo run ``run_id`` of the bound project ended; ``True`` when a job
    was started. Only a library project starts one."""
    if current_project().record.kind != 'library':
        return False
    if not await photos_wait(project_id):
        return False
    return await start_job_or_busy(
        project_id,
        JOB_KIND,
        f'library_meanings:run:{run_id}',
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )
