"""Curation router sub-module: printed books, calendars, prints, collages and contact sheets
(``{L}`` is ``/library`` of a project).

The routes of ``INTERFACE.md`` section 11 are added by lanes L-PD (the documents) and L-PX (the export);
this module holds the tag and the dependency they share. Thin adapters over
:mod:`src.services.library.prints`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query, Response

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.core.store_response import store_response
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_prints import (
    PrintCandidates,
    PrintCreate,
    PrintDocument,
    PrintEdit,
    PrintKind,
    PrintOutput,
    PrintOutputStarted,
    PrintProfiles,
    PrintRelayout,
    Prints,
    PrintStarted,
    PrintTemplates,
)
from src.services.curation.list_cursor import CursorError
from src.services.library.prints import documents, edits, exports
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
async def create_print(
    session: DbSessionDep, body: PrintCreate, _job_key: JobStartKey = None
) -> PrintStarted:
    """Make a book, printed calendar, set of prints, collage or contact sheet from a memory, an album, a
    range of dates or a selection. The document is stored as `laying_out` and a job on the interactive queue
    lays it out (`GET .../prints/{print_id}` until its `state` is `draft`, or `failed` with the served
    reason in `warnings`). 404 for a memory or album the library does not hold; 422 `print_choice_unknown`
    (a profile, page size or print size that does not exist), `print_kind_not_in_profile`,
    `print_source_empty` (no photo of the source may be printed), `print_too_few_photos` (fewer photos
    than the profile's `min_pages` can be made of; no document is stored) and `print_source_too_large`."""
    return await documents.create(session, current_project_id(), body)


@router.get('/library/prints', response_model=Prints, tags=[TAG], dependencies=LIBRARY)
async def list_prints(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 50,
) -> Prints:
    """The documents, newest first, 50 a page by a keyset cursor. A card carries its page count, its state
    (`laying_out`, `draft`, `failed`), the state of its newest export and a cover while that photo may
    still be printed."""
    try:
        return await documents.list_prints(session, current_project_id(), cursor, limit)
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.get(
    '/library/prints/{print_id}', response_model=PrintDocument, tags=[TAG], dependencies=LIBRARY
)
async def get_print(session: DbSessionDep, print_id: str) -> PrintDocument:
    """The document with its pages, every photo's resolution and the sentence for it, its warnings and its
    newest output. The created-output rule is applied now: a photo that was erased or may no longer be
    printed is served `stale` (no `image_id`, no `thumb_url`, and the texts that came from it empty).
    404 for a document the library does not hold."""
    return await documents.get(session, current_project_id(), print_id)


@router.put(
    '/library/prints/{print_id}', response_model=PrintDocument, tags=[TAG], dependencies=LIBRARY
)
async def put_print(session: DbSessionDep, print_id: str, body: PrintEdit) -> PrintDocument:
    """Edit a draft against the revision on screen (`expected_revision`): swap a slot's photo (any photo the
    library lets be printed, a blurry one included), set its crop, lock it or hand it back to the layout;
    change a text within its `max_chars`; in a book change a page's template (the same number of photos), add,
    remove and move pages, and rename the document. Answers the document at its new revision. 409
    `print_revision_conflict` when the revision is behind (nothing changed) and `print_laying_out` while a
    layout runs; 422 `print_cut_face`, `print_crop_aspect`, `print_text_too_long`, `print_page_range` and
    `print_photo_not_allowed`, each with its sentence."""
    return await edits.edit(session, current_project_id(), print_id, body)


@router.post(
    '/library/prints/{print_id}/relayout',
    response_model=JobRefWire,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def relayout_print(
    session: DbSessionDep, print_id: str, body: PrintRelayout, _job_key: JobStartKey = None
) -> JobRefWire:
    """Lay the document out again from its source (a job on the interactive queue; read the document until its
    `state` is `draft`). With `keep_edited` (the default) the locked slots and the edited texts stay and the
    rest is laid out again; a photo that may no longer be printed is dropped. A failed layout is retried the
    same way. 404 for a document the library does not hold; 409 `print_laying_out` while a layout runs."""
    return await edits.relayout(
        session, current_project_id(), print_id, keep_edited=body.keep_edited
    )


@router.get(
    '/library/prints/{print_id}/candidates',
    response_model=PrintCandidates,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_print_candidates(
    session: DbSessionDep,
    print_id: str,
    page_id: Annotated[str, Query(description='The page of the slot to fill.')],
    slot_id: Annotated[str, Query(description='The photo place to fill.')],
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 50,
) -> PrintCandidates:
    """The photos of the document's source that may be printed and are not on this page, newest first, a page
    at a time by a keyset cursor on (`taken_local`, photo), each with the resolution it would print at in
    that place. A blurry photo or a screenshot is listed (the person may choose it); a photo that is hidden,
    in the trash or left out is not. A ranking by quality is not offered: it is not a keyset order. 404 for a
    document, page or place that is not there."""
    try:
        return await edits.candidates(
            session, current_project_id(), print_id, page_id, slot_id, cursor, limit
        )
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.delete(
    '/library/prints/{print_id}',
    status_code=204,
    response_class=Response,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def delete_print(session: DbSessionDep, print_id: str) -> Response:
    """Delete the document, its members and its outputs, and the files of the outputs. 404 for a document the
    library does not hold."""
    await documents.delete(session, current_project_id(), print_id)
    return Response(status_code=204)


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
async def export_print(
    session: DbSessionDep, print_id: str, _job_key: JobStartKey = None
) -> PrintOutputStarted:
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
