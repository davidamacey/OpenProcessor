"""Curation router sub-module: the library's metadata (``{L}`` is ``/library`` of a project).

``GET {L}/metadata/report`` serves the stored per-camera report; ``GET {L}/media/{media_id}/metadata`` serves what the file says beside what is served and what a
person changed; ``{L}/keywords`` is the keyword tree a person edits. Every route needs a library
project (``409 project_not_library``).
"""

from typing import Annotated

from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_metadata import (
    CaptureTimeRequest,
    GeotagRequest,
    Keyword,
    KeywordCreate,
    KeywordPatch,
    KeywordsRequest,
    KeywordTree,
    LocationRequest,
    MediaMetadata,
    MediaSelection,
    MetadataOpResponse,
    MetadataReport,
    SidecarExportRequest,
    TextRequest,
)
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.services.curation.list_cursor import CursorError
from src.services.library.metadata import batch_edit, geotag, keywords, report, sidecars, view
from src.services.library.scope import require_library
from src.services.record.human import KeywordExistsError


TAG = 'Library metadata'
LIBRARY = [Depends(require_library)]


@router.get(
    '/library/metadata/report', response_model=MetadataReport, tags=[TAG], dependencies=LIBRARY
)
async def get_metadata_report(session: DbSessionDep) -> MetadataReport:
    """The cameras of the library and where each photo's time came from, as the last report job
    stored it. A missing or old report starts the job and answers with `refreshing: true`."""
    return await report.read_report(session, current_project_id())


@router.get(
    '/library/media/{media_id}/metadata',
    response_model=MediaMetadata,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_media_metadata(media_id: str, session: DbSessionDep) -> MediaMetadata:
    """The photo's file values, served values, the corrections over them, title, caption and
    keywords. 404 for a photo of another project or one that is gone."""
    found = await view.read_media_metadata(session, current_project_id(), media_id)
    if found is None:
        raise api_error(404, 'not_found', f'no media {media_id} in this library')
    return found


def _exists() -> HTTPException:
    return api_error(409, 'keyword_exists', 'a keyword of that name exists under that parent')


@router.get('/library/keywords', response_model=KeywordTree, tags=[TAG], dependencies=LIBRARY)
async def list_keywords(
    session: DbSessionDep,
    cursor: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> KeywordTree:
    """The keyword tree, a page at a time in (parent, name) order, each keyword with the photos
    under it (its subtree included)."""
    try:
        page, next_cursor, total, capped = await keywords.keyword_page(
            session, current_project_id(), cursor, limit
        )
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc
    return KeywordTree(
        keywords=page,
        next_cursor=next_cursor,
        total=total,
        total_capped=capped,
        total_unknown=False,
    )


@router.post('/library/keywords', response_model=Keyword, tags=[TAG], dependencies=LIBRARY)
async def create_keyword(body: KeywordCreate) -> Keyword:
    """A keyword under a parent (409 `keyword_exists` for a name taken under it)."""
    try:
        return await keywords.create_keyword(current_project_id(), body.name, body.parent_id)
    except KeywordExistsError as exc:
        raise _exists() from exc


@router.patch(
    '/library/keywords/{keyword_id}', response_model=Keyword, tags=[TAG], dependencies=LIBRARY
)
async def patch_keyword(keyword_id: str, body: KeywordPatch) -> Keyword:
    """Rename and/or move a keyword (409 `keyword_exists`); its photos keep it."""
    try:
        return await keywords.patch_keyword(
            current_project_id(),
            keyword_id,
            name=body.name,
            parent_id=body.parent_id,
            move='parent_id' in body.model_fields_set,
        )
    except KeywordExistsError as exc:
        raise _exists() from exc


@router.delete(
    '/library/keywords/{keyword_id}', response_model=Keyword, tags=[TAG], dependencies=LIBRARY
)
async def delete_keyword(keyword_id: str) -> Keyword:
    """Remove a keyword from every photo and answer it as it was (409 `keyword_has_children`
    while it has children)."""
    return await keywords.delete_keyword(current_project_id(), keyword_id)


async def _edit(
    edit: str,
    body: BaseModel,
    media: MediaSelection,
    session: DbSessionDep,
    *,
    dry_run: bool,
) -> MetadataOpResponse:
    fields = body.model_dump(mode='json', exclude={'selection', 'dry_run'}, exclude_none=True)
    try:
        return await batch_edit.run_media_edit(
            session, current_project_id(), edit, fields, media, dry_run=dry_run
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/media/capture_time',
    response_model=MetadataOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def edit_capture_time(
    body: CaptureTimeRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> MetadataOpResponse:
    """Shift the capture time, set the UTC offset, or set the time of the selected photos. The
    file's time stays; a correction is a claim over it. `dry_run` shows a sample before and after;
    more than 200 photos run as a job (`job_id`)."""
    return await _edit('capture_time', body, body.selection, session, dry_run=body.dry_run)


@router.post(
    '/library/media/location', response_model=MetadataOpResponse, tags=[TAG], dependencies=LIBRARY
)
async def edit_location(
    body: LocationRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> MetadataOpResponse:
    """Put the selected photos at a position (409 `location_forbidden` under the `drop` policy)."""
    return await _edit('location', body, body.selection, session, dry_run=body.dry_run)


@router.post(
    '/library/media/text', response_model=MetadataOpResponse, tags=[TAG], dependencies=LIBRARY
)
async def edit_text(
    body: TextRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> MetadataOpResponse:
    """Set the title and/or caption of the selected photos; an empty string clears a field."""
    return await _edit('text', body, body.selection, session, dry_run=body.dry_run)


@router.post(
    '/library/media/keywords', response_model=MetadataOpResponse, tags=[TAG], dependencies=LIBRARY
)
async def edit_keywords(
    body: KeywordsRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> MetadataOpResponse:
    """Tag the selected photos with keyword paths (created when missing) and take others off."""
    return await _edit('keywords', body, body.selection, session, dry_run=body.dry_run)


@router.post(
    '/library/tracks/{track_id}/geotag',
    response_model=MetadataOpResponse,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def geotag_from_track(
    track_id: str, body: GeotagRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> MetadataOpResponse:
    """Place photos that have no position from the track (ExifTool's interpolation and
    extrapolation limits). 404 for a track of another project; 409 `location_forbidden`."""
    try:
        return await geotag.run_geotag(session, current_project_id(), track_id, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    '/library/sidecars/export',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def export_sidecars(
    body: SidecarExportRequest, session: DbSessionDep, _job_key: JobStartKey = None
) -> JobRefWire:
    """Queue the export of XMP sidecars of the selected photos, or of every photo a person edited.
    The files are made by ExifTool under the library's derived folder, never beside an original (409
    `sidecars_beside_disabled`); 409 `job_busy` while another export runs. Sidecars are for photos:
    a video id of the selection is not exported."""
    return await sidecars.start_export(session, current_project_id(), body)
