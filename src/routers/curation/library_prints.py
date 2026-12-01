"""Curation router sub-module: printed books, calendars, prints, collages and contact sheets
(``{L}`` is ``/library`` of a project).

The routes of ``INTERFACE.md`` section 11 are added by lanes L-PD (the documents) and L-PX (the export);
this module holds the tag and the dependency they share. Thin adapters over
:mod:`src.services.library.prints`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.store_response import store_response
from src.routers.curation._common import router
from src.schemas.curation.library_prints import PrintOutput, PrintOutputStarted
from src.services.library.prints import exports
from src.services.library.scope import require_library


TAG = 'Library prints'
LIBRARY = [Depends(require_library)]


@router.post(
    '/library/prints/{print_id}/export',
    response_model=PrintOutputStarted,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
    responses={
        409: {
            'description': 'the print is not a draft (`invalid_transition`), or another export runs (`job_busy`)'
        },
        422: {
            'description': 'a photo can no longer be printed (`print_stale_slots`, with the `pages`), or the print '
            'is over the limits of one file (`print_too_large`)'
        },
    },
)
async def export_print(session: DbSessionDep, print_id: str) -> PrintOutputStarted:
    """Make the file of a print: a PDF, or for prints a zip of tagged JPEGs. A job (one per library); poll
    `GET .../output`. A photo that can no longer be printed refuses the export and names the pages."""
    return await exports.start(session, current_project_id(), print_id)


@router.get(
    '/library/prints/{print_id}/output',
    response_model=PrintOutput,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_print_output(session: DbSessionDep, print_id: str) -> PrintOutput:
    """The newest export of a print with its progress, size, pages and warnings, as the rules stand now: an
    output that holds a photo that can no longer be printed reads `stale` with no `file_url`. 404 for a print
    never exported."""
    return await exports.read(session, current_project_id(), print_id)


@router.get(
    '/library/prints/{print_id}/output/file',
    response_class=Response,
    tags=[TAG],
    dependencies=LIBRARY,
    responses={
        404: {'description': 'the export is not done'},
        410: {
            'description': 'the file was removed (`print_output_swept`), or a photo of the print can no longer be '
            'printed (`print_output_stale`: nothing is served and the sweep is queued)'
        },
    },
)
async def get_print_output_file(session: DbSessionDep, print_id: str) -> Response:
    """The PDF or zip as a download named from the print's title."""
    return store_response(await exports.file_of(session, current_project_id(), print_id))
