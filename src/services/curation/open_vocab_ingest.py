"""The ingest-time full-image pass: the processing choice's stage ``open_vocab`` (off in every preset).

Never inline in the ingest request: a segmenter call takes seconds per target. After the ingest
response is built, newly created photos of a project whose choice runs ``open_vocab`` and that has an
active set get the ledger entry ``open_vocab`` in state ``pending`` (the durable record) and the
project's ``open_vocab_drain`` job is started. With the stage off the same photos get the entry
``skipped`` for ``stage_off``, which the reprocess selector ``open_vocab_status: ["not_run"]`` finds
again once a person turns the stage on. The job is exclusive per project: a start while one is queued or running is answered
"already pending" and adds nothing, because the job takes every ``pending`` photo of the project,
and rescans until none is left that it has not tried. A photo the drain does not reach (segmenter
down) stays ``pending`` for the next drain, which the periodic sweep starts, or for a
``POST /reprocess`` with the image selector ``open_vocab_status: ["pending"]`` and scope
``open_vocab``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.clients.task_queue import QueueUnavailableError
from src.config.database import DatabaseConfigError
from src.config.project_context import current_project_id
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos.analysers import (
    LedgerEntry,
    get_or_create_analyser,
    record_ledger,
    run_photos_without_ledger,
)
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.rerun_reads import photos_in_ledger_states
from src.db.session import async_session_factory, project_tx
from src.domain.staged_analysis import STAGE_OFF_REASON
from src.services.curation.open_vocab_run import open_vocab_origin
from src.services.curation.reprocess_models import ReprocessScopeResult
from src.services.curation.reprocess_open_vocab import OpenVocabPass, current_active_set
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_index import OpenVocabOrigin
    from src.services.curation.open_vocab_run import SegmentImage

logger = get_logger(__name__)

#: Images one batch takes on; the drain rescans for the next batch.
DRAIN_BATCH = 500


async def start_drain() -> bool:
    """Start the bound project's ``open_vocab_drain`` job.

    ``True`` when a job was started, ``False`` when one is already queued or running ("already
    pending": the unique index of the exclusive group coalesces the starts). A broker or database
    failure raises; the pending stamps stay, so a later start loses nothing.
    """
    async with async_session_factory()() as session:
        try:
            await start_job(session, 'open_vocab_drain', current_project_id())
        except RequestRejectedError as exc:
            if exc.detail.get('error') != 'job_busy':
                raise
            return False
    return True


async def _mark(
    image_ids: list[str], origin: OpenVocabOrigin, state: str, reason: str | None = None
) -> None:
    """Write the ``open_vocab`` ledger entry of each photo in ``state``: the photos' keys in one
    statement, the entries in one upsert."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        keys = await photo_keys_by_image_id(session, project, image_ids)
        analyser = await get_or_create_analyser(
            session,
            kind='open_vocab',
            name=origin.set_name,
            version=origin.revision,
            params=origin.params,
        )
        await record_ledger(
            session,
            project,
            [LedgerEntry(key, 'open_vocab', analyser, state, reason) for key in keys.values()],
        )


async def _own_unqueued(image_ids: Sequence[str], run_id: str) -> list[str]:
    """Of ``image_ids``, the photos ingest run ``run_id`` stored that have no ``open_vocab`` entry
    at all (a photo the pass already tried or queued is left as it is)."""
    project = current_project_id()
    async with async_session_factory()() as session, project_tx(session, project):
        return await run_photos_without_ledger(
            session, project, run_id, image_ids, kind='open_vocab'
        )


async def schedule_open_vocab_after_ingest(
    image_ids: list[str],
    *,
    stage_on: bool,
    resent: Sequence[str] = (),
    run_id: str | None = None,
) -> bool:
    """Mark ``image_ids`` pending and start the drain when the ingest's choice runs the stage
    (``stage_on``); with the stage off mark them ``skipped`` for ``stage_off`` and start nothing.
    ``False`` (no drain started) when there are no images, no active set, or the stage is off. A
    database, broker or job refusal here is logged and never fails the ingest that just succeeded; any other
    failure is a bug and surfaces.

    ``resent`` are the ``duplicate`` answers of a batch of ingest run ``run_id``: this step runs
    after the request that stored a photo, so a request killed after its commit never reached it,
    and the batch sent again finds the photo stored. Those the run stored itself and that have no
    entry yet are queued with ``image_ids``; the rest are real duplicates and are left alone."""
    if not image_ids and not (resent and run_id):
        return False
    try:
        active = await current_active_set()
        if active is None:
            return False
        if resent and run_id:
            image_ids = [*image_ids, *await _own_unqueued(resent, run_id)]
        if not image_ids:
            return False
        origin = open_vocab_origin(*active)
        if not stage_on:
            await _mark(image_ids, origin, 'skipped', STAGE_OFF_REASON)
            return False
        await _mark(image_ids, origin, 'pending')
        await start_drain()
    except (
        SQLAlchemyError,
        DatabaseConfigError,
        QueueUnavailableError,
        RequestRejectedError,
    ) as exc:
        # The database or the broker failed after the photos were stored: the stamps stay ``pending`` and a
        # later start loses nothing (``start_drain``).
        logger.warning('open_vocab_ingest_schedule_failed', error=str(exc), exc_info=True)
        return False
    return True


async def drain_pending(
    service: CurationIngestService,
    segment: SegmentImage,
    *,
    should_stop: Callable[[], bool] = lambda: False,
    on_batch: Callable[[int], Awaitable[None]] | None = None,
) -> dict[str, int]:
    """Run the active set over every ``pending`` photo of the bound project.

    Takes ``DRAIN_BATCH`` photos at a time (the open ledger entries, ``ix_analysis_ledger_open``)
    and rescans, so photos queued while the drain ran are reached; a photo already tried in this drain
    is not taken twice, so one that stays ``pending`` cannot loop it. Stops when the segmenter is
    down (the photos stay ``pending``) or ``should_stop`` says so. Returns
    ``{'drained': n, 'segmenter_down': 0|1}``. Nothing is drained while the project's choice has
    the stage ``open_vocab`` off (a person turned it off after the photos were marked).
    """
    active = await current_active_set()
    if active is None or not service.recipe.stage('open_vocab'):
        return {'drained': 0, 'segmenter_down': 0}
    ov, revision = active
    project = current_project_id()
    tried: set[str] = set()
    tripped = False
    while not should_stop():
        async with async_session_factory()() as session, project_tx(session, project):
            pending = await photos_in_ledger_states(
                session, project, 'open_vocab', ['pending'], after=0, limit=DRAIN_BATCH + len(tried)
            )
        batch = [p for p in pending if p.image_id not in tried][:DRAIN_BATCH]
        if not batch:
            break
        tried.update(p.image_id for p in batch)
        run = await OpenVocabPass.start(
            ov, revision, segment, ReprocessScopeResult(scope='open_vocab')
        )
        await run.run_images(service, batch, should_cancel=should_stop)
        await run.finish()
        if on_batch is not None:
            await on_batch(len(tried))
        if run.tripped:
            logger.warning('open_vocab_ingest_pass_stopped_segmenter_down')
            tripped = True
            break
    return {'drained': len(tried), 'segmenter_down': int(tripped)}


__all__ = ['drain_pending', 'schedule_open_vocab_after_ingest', 'start_drain']
