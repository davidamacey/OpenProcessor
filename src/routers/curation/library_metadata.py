"""Curation router sub-module: the library's metadata (``{L}`` is ``/library`` of a project).

``GET {L}/media/{media_id}/metadata`` serves what the file says beside what is served and what a
person changed. Every route needs a library project (``409 project_not_library``).
"""

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.schemas.curation.library_metadata import MediaMetadata
from src.services.library.metadata import view
from src.services.library.scope import require_library


TAG = 'Library metadata'


@router.get(
    '/library/media/{media_id}/metadata',
    response_model=MediaMetadata,
    tags=[TAG],
    dependencies=[Depends(require_library)],
)
async def get_media_metadata(media_id: str, session: DbSessionDep) -> MediaMetadata:
    """The photo's file values, served values, the corrections over them, title, caption and
    keywords. 404 for a photo of another project or one that is gone."""
    found = await view.read_media_metadata(session, current_project_id(), media_id)
    if found is None:
        raise api_error(404, 'not_found', f'no media {media_id} in this library')
    return found
