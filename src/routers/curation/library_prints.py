"""Curation router sub-module: printed books, calendars, prints, collages and contact sheets
(``{L}`` is ``/library`` of a project).

The routes of ``INTERFACE.md`` section 11 are added by lanes L-PD (the documents) and L-PX (the export);
this module holds the tag and the dependency they share. Thin adapters over
:mod:`src.services.library.prints`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_prints import (
    PrintCreate,
    PrintKind,
    PrintProfiles,
    PrintStarted,
    PrintTemplates,
)
from src.services.library.prints import documents
from src.services.library.scope import require_library


TAG = 'Library prints'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/prints/profiles', response_model=PrintProfiles, tags=[TAG], dependencies=LIBRARY
)
async def get_print_profiles(session: DbSessionDep) -> PrintProfiles:
    """What a print shop (or an office printer) asks of the file, the page sizes and the print sizes, with
    this library's defaults (the office profile; the paper size of its holiday country). Every sentence is
    served: the kinds and their descriptions, and each profile's `summary` naming its standard and bleed."""
    return await documents.profiles(session, current_project_id())


@router.get(
    '/library/prints/templates', response_model=PrintTemplates, tags=[TAG], dependencies=LIBRARY
)
async def get_print_templates(kind: Annotated[PrintKind | None, Query()] = None) -> PrintTemplates:
    """The page templates (their photo places and text boxes as fractions of the live area), of one `kind`
    when it is given. A place that runs out to the trim edge names the sides in `to_trim`; a caption names
    its place (`for_slot`) and where it moves when its first place would cover a face (`alt_box`)."""
    return documents.templates(kind)


@router.post(
    '/library/prints',
    response_model=PrintStarted,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def create_print(session: DbSessionDep, body: PrintCreate) -> PrintStarted:
    """Make a book, printed calendar, set of prints, collage or contact sheet from a memory, an album, a
    range of dates or a selection. The document is stored as `laying_out` and a job on the interactive queue
    lays it out (`GET .../prints/{print_id}` until its `state` is `draft`, or `failed` with the served
    reason in `warnings`). 404 for a memory or album the library does not hold; 422 `print_choice_unknown`
    (a profile, page size or print size that does not exist), `print_kind_not_in_profile`,
    `print_source_empty` (no photo of the source may be printed) and `print_source_too_large`."""
    return await documents.create(session, current_project_id(), body)
