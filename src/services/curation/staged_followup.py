"""The follow-up of a staged ingest: one reprocess of the ``faces`` and ``ocr`` scopes over the photos that wait.

A library on the ``tiny`` footprint ingests staged, so its photos' ``face_detector`` and ``text_reader`` ledger rows
start ``pending`` (:mod:`src.domain.staged_analysis`). Two things start the reprocess that reads them: the end of an
ingest batch that stored a photo (:func:`after_batch`), and the periodic safety net
(:mod:`src.services.periodic.staged_analysis`), which picks up rows a batch left behind. Both go through
:func:`request`: it starts nothing while the project has no ``pending`` row or a reprocess is live, takes the first
:data:`BATCH_PHOTOS` waiting photos (the next run takes the rest), and starts the job under an idempotency key of the
project and the hour, so the batches of one hour share one job.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import SQLAlchemyError

from src.config.project_context import current_project, current_project_id
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import jobs as jobs_repo
from src.db.repos.pending_analysis import has_pending
from src.db.session import async_session_factory, project_tx
from src.domain.staged_analysis import LEDGER_KIND, AnalysisScope
from src.services.curation import reprocess_job
from src.services.curation.reprocess_models import (
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.reprocess_targets import photos_pending_analysis
from src.services.jobs.service import SYSTEM_REQUESTER
from src.services.library.people.face_switch import faces_on, library_values


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_models import IngestResult

logger = get_logger(__name__)

BATCH_PHOTOS: Final = 20_000
"""Photos of one follow-up job. A backlog above it is taken by the next job, never truncated silently."""
JOB_KIND: Final = 'reprocess'


def idempotency_key(slug: str, at: dt.datetime) -> str:
    """The key of the follow-up of ``slug`` in the hour of ``at``."""
    return f'staged_followup:{slug}:{at:%Y%m%d%H}'


def _is_busy(exc: RequestRejectedError) -> bool:
    return isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'


async def request(
    project: uuid.UUID,
    slug: str,
    *,
    now: dt.datetime | None = None,
    requested_by: str = SYSTEM_REQUESTER,
) -> bool:
    """Start the follow-up of the library ``project`` when it has pending analysis and no reprocess is live; ``False``
    when nothing was started. The faces scope is left out while face recognition is off for the library (its rows
    are then not waited for)."""
    at = now or dt.datetime.now(dt.UTC)
    scopes: list[AnalysisScope] = ['ocr']
    if faces_on(await library_values(project)):
        scopes.insert(0, 'faces')
    kinds = [LEDGER_KIND[s] for s in scopes]
    async with async_session_factory()() as session, project_tx(session, project):
        if not await has_pending(session, project, kinds):
            return False
        live = await session.run_sync(
            lambda sync: jobs_repo.active_job_id(sync, project, JOB_KIND, '')
        )
    if live is not None:
        return False
    photos = await photos_pending_analysis(scopes, limit=BATCH_PHOTOS)
    if not photos:
        return False
    body = ReprocessRequest(
        targets=ReprocessTargets(
            filter=ReprocessFilter(analysis_pending=list(scopes)), limit=BATCH_PHOTOS
        ),
        scopes=list(scopes),
        dry_run=False,
    )
    async with async_session_factory()() as session:
        try:
            await reprocess_job.start(
                session,
                project,
                request=body.model_dump(),
                scopes=list(scopes),
                image_ids=[p.image_id for p in photos],
                requested_by=requested_by,
                idempotency_key=idempotency_key(slug, at),
            )
        except RequestRejectedError as exc:
            if _is_busy(exc):
                return False
            raise
    return True


async def after_batch(service: CurationIngestService, results: Sequence[IngestResult]) -> None:
    """Ask for the follow-up when an ingest batch of a staged install stored a photo. The batch's answer never
    depends on it: a start that fails is logged and the periodic safety net starts it later."""
    if not service.recipe.staged or not any(r.status == 'success' for r in results):
        return
    try:
        await request(current_project_id(), current_project().record.slug)
    except (RequestRejectedError, SQLAlchemyError, OSError) as exc:
        logger.warning('staged_followup_not_started', error=str(exc))


__all__ = ['BATCH_PHOTOS', 'after_batch', 'idempotency_key', 'request']
