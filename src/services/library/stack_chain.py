"""Start a library's first near-duplicate build (its photo stacks) when its photo run ends.

The stacks of a library are the groups of the image-level near-duplicate run. Only a full
``near_dup_score`` makes the first run; the rescore tick leaves a never-built level alone and the
weekly full build skips a library with no current run. So a library whose photos just arrived would
show no stacks until a build started some other way. A build starts when a library's photo run ends
(:func:`start_after_run`), the library has no current image-level run and has an active profile. The
idempotency key is the run's job id, so a redelivered run starts one build; the build is the run's
child.

The job shares the exclusive group of the near-duplicate kinds, so a start while one is live answers
``job_busy``; that is not an error, and the stacks are built by that job. A first build that failed
leaves no current run, so the next run end asks again. Later runs of a built library are handled by the rescore tick, not here.

Every image-level run, first or later, ends with :func:`after_image_run`: the edits of the library are
stacked with their originals in the run's groups (:mod:`src.services.library.edited_copies`) before the
ranking job stores the tops, because a run writes its groups afresh and only this pass puts the edited
copies back.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import structlog

from src.config.project_context import current_project
from src.db.repos import near_dup as repo
from src.db.session import async_session_factory, project_tx
from src.domain.edited_copies import EditedCopyCutMissingError
from src.services.curation import processing_store
from src.services.library import edited_copies
from src.services.near_duplicates import profiles
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection

    from src.services.near_duplicates.runs import Env

log = structlog.get_logger(__name__)

KIND: Final = 'near_dup_score'
REQUESTER: Final = 'library-stack-chain'


async def needs_first_build(project_id: uuid.UUID) -> bool:
    """``True`` when the project runs ``near_duplicates``, has no current image-level run and has an
    active profile. A library whose choice leaves the stage out gets no build: a run of nothing would be
    a current run that never ran the stage, and the stage turned on later would find its stacks built."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        if not await processing_store.runs_stage(session, project_id, 'library', 'near_duplicates'):
            return False
        if await repo.current_run(session, project_id, 'image') is not None:
            return False
        return await profiles.has_active_profile(session, project_id)


async def start_after_run(project_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """Start the first image-level build after the photo run ``run_id`` of the bound project ended;
    ``True`` when a job was started. Only a library project starts one."""
    if current_project().record.kind != 'library':
        return False
    if not await needs_first_build(project_id):
        return False
    return await start_job_or_busy(
        project_id,
        KIND,
        f'near_dup_first_build:run:{run_id}',
        params={'level': 'image'},
        requested_by=REQUESTER,
        parent_job_id=run_id,
    )


async def after_image_run(env: Env, run_id: uuid.UUID, touched: Collection[int] | None) -> None:
    """Stack the edited copies of the image-level run ``run_id`` that just became current: for the photos
    the run regrouped (``touched``), or every photo that can be an edit (``None``: a full run). An
    encoder with no measured cut is logged and skipped, so the stacks of the run stand without edited
    copies; any other failure ends the job. Only a library project has stacks to complete."""
    if current_project().record.kind != 'library':
        return
    try:
        done = await edited_copies.stack_edited_copies(env, run_id, touched)
    except EditedCopyCutMissingError as exc:
        log.warning('edited_copies_refused', run=str(run_id), error=str(exc))
        return
    log.info(
        'edited_copies_stacked',
        run=str(run_id),
        stacks=done.stacks,
        joined=done.joined,
        edits=done.edits,
    )
