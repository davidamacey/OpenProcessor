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
stacked with their originals in the run's groups (:mod:`src.services.library.edited_copies`), then each camera
RAW with its still of another folder (:mod:`src.services.library.raw_pairs`), before the ranking job stores
the tops, because a run writes its groups afresh and only these passes put the edited copies and the RAW
pairs back. A change of a photo's capture time (a camera clock, a time edit) moves its candidates:
:func:`after_time_change` runs both passes again for those photos on the current run.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import structlog

from src.config.project_context import current_project
from src.db.repos import near_dup as repo
from src.db.session import async_session_factory, project_tx
from src.domain.edited_copies import EditedCopyCutMissingError
from src.services.curation import processing_store
from src.services.library import edited_copies, raw_pairs, stack_pass
from src.services.library.stack_ranking import rank_stacks
from src.services.near_duplicates import profiles
from src.services.near_duplicates.plan import level_plan
from src.services.near_duplicates.runs import Env
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Collection

    from sqlalchemy.ext.asyncio import AsyncSession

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


@dataclass(frozen=True)
class Completed:
    """What the two passes did on a run: the edited-copy pass's counts and the RAW-pair pass's, or the refusal
    of an encoder with no measured cut (then neither pass ran)."""

    edited: stack_pass.Outcome | None = None
    raw: raw_pairs.Result | None = None
    refused: str | None = None

    def result(self) -> dict[str, Any]:
        """The counts as the job's result carries them (the miss counts of the RAW-pair pass included)."""
        if self.refused is not None or self.edited is None or self.raw is None:
            return {'refused': self.refused}
        return {
            'edited_copies': {
                'stacks': self.edited.stacks,
                'joined': self.edited.joined,
                'edits': self.edited.edits,
            },
            'raw_pairs': {
                'stacks': self.raw.written.stacks,
                'joined': self.raw.written.joined,
                'edits': self.raw.written.edits,
                'ambiguous': self.raw.ambiguous,
                'unscored': self.raw.unscored,
            },
        }


async def _complete(env: Env, run_id: uuid.UUID, touched: Collection[int] | None) -> Completed:
    """The edited-copy pass, then the RAW-pair pass, on the run. An encoder with no measured cut is logged and
    skipped (it refuses both passes alike), so the stacks of the run stand without them; any other failure ends
    the job."""
    try:
        done = await edited_copies.stack_edited_copies(env, run_id, touched)
        log.info(
            'edited_copies_stacked',
            run=str(run_id),
            stacks=done.stacks,
            joined=done.joined,
            edits=done.edits,
        )
        pairs = await raw_pairs.stack_raw_pairs(env, run_id, touched)
    except EditedCopyCutMissingError as exc:
        log.warning('edited_copies_refused', run=str(run_id), error=str(exc))
        return Completed(refused=str(exc))
    log.info(
        'raw_pairs_stacked',
        run=str(run_id),
        stacks=pairs.written.stacks,
        joined=pairs.written.joined,
        ambiguous=pairs.ambiguous,
        unscored=pairs.unscored,
    )
    return Completed(edited=done, raw=pairs)


async def after_image_run(
    env: Env, run_id: uuid.UUID, touched: Collection[int] | None
) -> Completed | None:
    """Stack the edited copies and the RAW pairs of the image-level run ``run_id`` that just became current:
    for the photos the run regrouped (``touched``), or every photo that can be one of them (``None``: a full
    run). What the passes did is returned for the job's result; ``None`` for a project with no stacks (only a
    library project has stacks to complete)."""
    if current_project().record.kind != 'library':
        return None
    return await _complete(env, run_id, touched)


@asynccontextmanager
async def _project_scope(project_id: uuid.UUID) -> AsyncIterator[AsyncSession]:
    async with async_session_factory()() as session, project_tx(session, project_id):
        yield session


async def after_time_change(project_id: uuid.UUID, photo_keys: Collection[int]) -> bool:
    """Run both passes again on the current image-level run for the photos whose capture time moved (a
    camera clock, a time edit): their candidates are other photos now. ``True`` when the passes ran; a
    library with no current run or no active profile has no stacks to complete. The project is bound, as for
    :func:`start_after_run`. A stack the move left false is not taken apart here: the next full run
    regroups it."""
    if not photo_keys or current_project().record.kind != 'library':
        return False
    async with _project_scope(project_id) as session:
        run = await repo.current_run(session, project_id, 'image')
        if run is None or not await profiles.has_active_profile(session, project_id):
            return False
        profile = await profiles.active_profile(session, project_id)
    env = Env(
        scope=lambda: _project_scope(project_id),
        project_id=project_id,
        profile=profile,
        plan=await level_plan(profile, 'image'),
        job_id=None,
    )
    await _complete(env, run.id, photo_keys)
    await rank_stacks(env.scope, project_id, run.id)
    return True
