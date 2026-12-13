"""Curation router sub-module: a selection as a zip (``{L}`` is ``/library`` of a project).

``POST {L}/exports/zip/estimate`` serves the location choices under the library's location policy and the
size of the zip; ``POST {L}/exports/zip`` starts the job and answers its reference (the job's id is the
export id); ``GET {L}/exports/{export_id}`` serves its state, size and expiry; ``GET {L}/exports/{export_id}/file``
sends the zip. Thin adapters over :mod:`src.services.library.zip_export`; every route needs a library project
(409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.core.store_response import store_response
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_tidy import (
    ExportTemplate,
    ExportTemplatePut,
    ZipEstimate,
    ZipEstimateRequest,
    ZipExport,
    ZipExportRequest,
)
from src.services.library import export_template, zip_export
from src.services.library.scope import require_library


TAG = 'Library exports'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/exports/template',
    response_model=ExportTemplate,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_export_template(session: DbSessionDep) -> ExportTemplate:
    """The library's export template (empty at revision 0 until it is saved): the creator, rights, credit and
    usage terms written into every exported copy and sidecar, and the JSON Schema that says what each key means."""
    return await export_template.get_template(session, current_project_id())


@router.put(
    '/library/exports/template',
    response_model=ExportTemplate,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_export_template(session: DbSessionDep, body: ExportTemplatePut) -> ExportTemplate:
    """Save the template as a new revision (`expected_revision` 0 creates it; 409 `revision_conflict` on a stale
    one, 422 `validation_failed` for a text the schema refuses)."""
    return await export_template.put_template(session, current_project_id(), body)


@router.post(
    '/library/exports/zip/estimate', response_model=ZipEstimate, tags=[TAG], dependencies=LIBRARY
)
async def estimate_library_zip(body: ZipEstimateRequest, session: DbSessionDep) -> ZipEstimate:
    """The three location choices with whether the library's location policy allows each, how many photos
    and bytes the zip would hold, and a served refusal when it is over the limits."""
    return await zip_export.estimate(session, current_project_id(), body)


@router.post(
    '/library/exports/zip',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def start_library_zip(
    body: ZipExportRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Make one zip of the selected photos (a job; one at a time per library). 422 `zip_too_large`,
    `zip_empty` or `zip_location_not_allowed` with a served sentence; 409 `zip_redaction_pending` with `Retry-After`
    while a video's covered copy is being made."""
    return await zip_export.start_zip(session, current_project_id(), body)


@router.get(
    '/library/exports/{export_id}', response_model=ZipExport, tags=[TAG], dependencies=LIBRARY
)
async def get_library_zip(export_id: str, session: DbSessionDep) -> ZipExport:
    """A zip's state, the photos written so far, its size and when it expires; `expired` once it is gone."""
    return await zip_export.read_export(session, current_project_id(), export_id)


@router.get(
    '/library/exports/{export_id}/file',
    response_class=Response,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_library_zip_file(export_id: str, session: DbSessionDep) -> Response:
    """The zip itself. 404 before it is written, 410 `zip_expired` after its 72 hours."""
    return store_response(await zip_export.export_file(session, current_project_id(), export_id))
