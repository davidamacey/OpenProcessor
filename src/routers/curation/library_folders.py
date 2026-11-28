"""Curation router sub-module: the folder tree of the library (``{L}`` is ``/library``).

``GET {L}/folders`` lists the children of one folder (the top level when ``path`` is empty): each folder
source by its name and the uploads, then the subfolders of a path, with the photos each holds. A thin
adapter over :mod:`src.services.library.folders`; the route needs a library project (409
``project_not_library``). Opening a folder is the timeline with ``folder`` set to a node's ``path``.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.library_organise import Folders
from src.services.curation.list_cursor import CursorError
from src.services.library import folders
from src.services.library.scope import require_library


@router.get(
    '/library/folders',
    response_model=Folders,
    tags=['Library folders'],
    dependencies=[Depends(require_library)],
)
async def list_library_folders(
    session: DbSessionDep,
    cursor: CursorQ = None,
    path: Annotated[
        str,
        Query(
            max_length=4096,
            description='The folder to list, as an earlier answer served it; empty for the top level.',
        ),
    ] = '',
) -> Folders:
    """The folders directly under `path`, in byte order, with the photos each holds and whether it has
    folders of its own. 404 for a path under no folder source and not the uploads."""
    try:
        return await folders.list_folders(session, current_project_id(), path, cursor)
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    except folders.FolderNotFoundError as exc:
        raise api_error(404, 'not_found', str(exc)) from exc
