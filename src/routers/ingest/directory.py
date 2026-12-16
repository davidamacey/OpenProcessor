"""``/ingest/directory*``: bulk load of a server-side folder into the ``core`` library.

A thin adapter over the bulk-ingest run of the curation routes (``POST /ingest/bulk``): the same
runner, queue, ledger and cancel, on the built-in ``core`` project. The run ingests every photo the
way ``POST /ingest`` does: the library's own processing choice, narrowed by the body's ``stages`` (a stage
that is ``false`` is skipped for the whole run; one that is ``true`` asks for a stage the choice must have on, else
422 ``stage_not_in_choice``). A switch the routes took before (``enable_*``, ``detect_near_duplicates``,
``defer_heavy_ops``) is refused 422 naming its ``stages`` replacement. A value the run
cannot honor (``recursive=false``, ``max_images``, ``skip_duplicates=false``) is refused with 422 rather than
ignored. The folder must lie under a configured source root.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import RequestRejectedError
from src.core.job_start_key import JobStartKey
from src.routers.core_binding import bind_core
from src.routers.curation._common import RegistryDep
from src.routers.curation._ingest_bulk_wire import open_run
from src.routers.curation.ingest_sources import start_run_now
from src.schemas.curation.processing import StageOverride
from src.schemas.ingest import (
    REMOVED_SWITCHES,
    BatchIndexedCounts,
    DirectoryIngestAccepted,
    DirectoryIngestRequest,
    DirectoryIngestResponse,
    DirectoryIngestStatus,
)
from src.services.curation.bulk_ingest import limits
from src.services.curation.bulk_ingest.source import (
    BulkSource,
    InvalidSourceError,
    normalise_extensions,
    validate_source,
)
from src.services.curation.bulk_ingest.sources import IngestSource, one_shot_source
from src.services.jobs.service import cancel_job


if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.jobs import JobView

router = APIRouter(prefix='/ingest', tags=['Data Ingestion'])
#: The ``source`` tag the photos of a directory run carry.
SOURCE_TAG = 'directory'
_FINISHED = {
    'completed': 'success',
    'completed_with_errors': 'partial',
    'failed': 'error',
    'cancelled': 'partial',
}


def _refuse(parameter: str, why: str) -> RequestRejectedError:
    return RequestRejectedError(
        status_code=422,
        detail={
            'code': 'core_directory_parameter_unsupported',
            'parameter': parameter,
            'detail': why,
        },
    )


def removed_switch_of(names: Iterable[str]) -> str | None:
    """The first of ``names`` that is a switch the route took before it took ``stages``, if any."""
    return next((name for name in names if name in REMOVED_SWITCHES), None)


def refuse_removed_switches(names: Iterable[str]) -> None:
    """A switch the route took before it took ``stages`` is refused, naming what replaces it: the
    query string would otherwise be ignored without a word."""
    name = removed_switch_of(names)
    if name is not None:
        raise RequestRejectedError(
            status_code=422,
            detail={
                'code': 'core_switch_removed',
                'parameter': name,
                'replacement': REMOVED_SWITCHES[name],
                'detail': f'`{name}` was removed: send {REMOVED_SWITCHES[name]} in the JSON body',
            },
        )


def refuse_unsupported(
    *,
    recursive: bool,
    max_images: int | None,
    skip_duplicates: bool,
) -> None:
    """A directory run walks every sub-folder and stores each photo once: a value that asks for
    anything else is refused, never ignored."""
    if not recursive:
        raise _refuse('recursive', 'a directory run walks every sub-folder')
    if max_images is not None:
        raise _refuse('max_images', 'a directory run takes every photo of the folder')
    if not skip_duplicates:
        raise _refuse('skip_duplicates', 'a photo is stored once per content')


@router.post(
    '/directory',
    dependencies=[DISK_GUARD, Depends(bind_core)],
    response_model=DirectoryIngestAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        202: {'description': 'Queued; read the job at status_url'},
        400: {'description': 'Invalid input or directory not found'},
        409: {'description': 'A bulk ingest of the core library is already running'},
        422: {'description': 'A parameter asks for something a directory run does not do'},
        503: {'description': 'The job queue is unavailable'},
    },
    summary='Bulk ingest from directory',
    description="""
Bulk ingest all images from a server-side directory path into the core library, as a background job.

**Use case:** Initial library ingestion, server-side batch processing.

**Note:** This endpoint reads files from the server filesystem, only from a folder under a
configured source root (`OP_SOURCE_ROOT` or an `OP_SOURCE_PATH_ALIASES` entry); any other path
answers 400 naming the roots. The originals are never moved or changed.

**Processing:**
- Answers 202 with the job id; read `GET /ingest/directory/{job_id}` for progress and the result
- It is the bulk-ingest run of the core library: one run at a time (409 while another is live), the
  photos of a folder in batches of `batch_size`, formats as the bulk ingest accepts them
- Partial failures are allowed - check the result for details
- A re-run of the same directory stores nothing twice: a photo already stored is a duplicate
- Every sub-folder is walked and each stage the library's processing choice has on runs. A JSON body
  `{"stages": {"ocr": false}}` skips that stage (and the stages that need it) for the whole run; a stage set
  to `true` that the choice has off answers 422. `enable_*`, `detect_near_duplicates` and
  `defer_heavy_ops` were removed and answer 422 naming their `stages` replacement.
  `recursive=false`, `max_images` and `skip_duplicates=false` answer 422 (they are not honoured, so
  they are not accepted)
""",
)
async def ingest_directory(
    session: DbSessionDep,
    registry: RegistryDep,
    request: Request,
    directory: Annotated[
        str,
        Query(description='Absolute path to a directory containing images, under a source root'),
    ],
    recursive: Annotated[
        bool, Query(description='Must be true: every sub-folder is walked')
    ] = True,
    max_images: Annotated[
        int | None, Query(ge=1, le=100000, description='Not supported: leave it out')
    ] = None,
    batch_size: Annotated[
        int, Query(ge=1, le=limits.MAX_BATCH_SIZE, description='Photos per batch of the run')
    ] = limits.DEFAULT_BATCH_SIZE,
    skip_duplicates: Annotated[bool, Query(description='Must be true')] = True,
    body: DirectoryIngestRequest | None = None,
    _job_key: JobStartKey = None,
) -> DirectoryIngestAccepted:
    """Queue the ingest of a server-side directory and answer with its job."""
    refuse_removed_switches(request.query_params.keys())
    refuse_unsupported(
        recursive=recursive,
        max_images=max_images,
        skip_duplicates=skip_duplicates,
    )
    stages = body.stages if body is not None and body.stages is not None else StageOverride()
    extensions = normalise_extensions(None)
    try:
        validate_source(BulkSource('folder', directory, extensions))
    except InvalidSourceError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    source = await one_shot_source(
        IngestSource(
            name='',
            backend='folder',
            path=directory,
            extensions=list(extensions),
            source_tag=SOURCE_TAG,
            batch_size=batch_size,
            concurrency=limits.DEFAULT_CONCURRENCY,
            stages=stages.skipped(),
        )
    )
    run = await start_run_now(session, source, registry, checked=True, stages=stages)
    return DirectoryIngestAccepted(
        job_id=run.run_id, status='queued', status_url=f'/ingest/directory/{run.run_id}'
    )


def _result(view: JobView, directory: str | None) -> DirectoryIngestResponse | None:
    """The answer of a finished run, from its counters; ``None`` while it is live."""
    verdict = _FINISHED.get(view.status)
    if verdict is None:
        return None
    counters = view.progress.get('counters') or {}
    discovered = int(counters.get('discovered') or 0)
    return DirectoryIngestResponse(
        status=verdict,
        directory=directory or '',
        total_files=discovered,
        total=discovered,
        processed=int(counters.get('ingested') or 0),
        duplicates=int(counters.get('duplicates') or 0),
        errors_count=int(counters.get('failed') or 0),
        indexed=BatchIndexedCounts(
            global_=int(counters.get('indexed_global') or 0),
            vehicles=int(counters.get('indexed_vehicles') or 0),
            people=int(counters.get('indexed_people') or 0),
            faces=int(counters.get('indexed_faces') or 0),
            ocr=int(counters.get('indexed_ocr') or 0),
        ),
        near_duplicates=int(counters.get('near_duplicates') or 0),
        error=view.error_message,
    )


async def _status_of(session: AsyncSession, job_id: str) -> DirectoryIngestStatus:
    view = await open_run(session, current_project_id(), job_id)
    directory = ((view.params or {}).get('source') or {}).get('path')
    return DirectoryIngestStatus(job=view, directory=directory, result=_result(view, directory))


@router.get(
    '/directory/{job_id}', dependencies=[Depends(bind_core)], response_model=DirectoryIngestStatus
)
async def directory_ingest_status(job_id: str, session: DbSessionDep) -> DirectoryIngestStatus:
    """The run of one directory ingest: status, progress and, once it finished, the result."""
    return await _status_of(session, job_id)


@router.post(
    '/directory/{job_id}/cancel',
    dependencies=[Depends(bind_core)],
    response_model=DirectoryIngestStatus,
)
async def cancel_directory_ingest(job_id: str, session: DbSessionDep) -> DirectoryIngestStatus:
    """Stop after the batches in flight; images already stored stay stored."""
    await open_run(session, current_project_id(), job_id)
    try:
        await cancel_job(session, uuid.UUID(job_id), current_project_id(), requested_by='api')
    except RequestRejectedError as exc:
        if exc.detail.get('error') != 'job_finished':
            raise  # a run that finished keeps its status
    return await _status_of(session, job_id)
