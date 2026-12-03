"""Curation router sub-module: the storage bars of a library (``{L}`` is ``/library`` of a project).

``GET {L}/storage`` serves how much room each kind of file takes on each root, from the snapshot the
statistics job keeps (:mod:`src.services.library.storage_use`); it never walks a store. The free space of a
disk is host information: only an administrator is served it. A thin adapter; every route needs a library
project (409 ``project_not_library``).
"""

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.auth import PrincipalDep
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_storage import StorageUse
from src.services.library import storage_use
from src.services.library.scope import require_library


TAG = 'Library running'
LIBRARY = [Depends(require_library)]


@router.get('/library/storage', response_model=StorageUse, tags=[TAG], dependencies=LIBRARY)
async def get_library_storage(session: DbSessionDep, principal: PrincipalDep) -> StorageUse:
    """The bars of the last snapshot with its time, or no bars and the served "not counted yet" note."""
    return await storage_use.get_storage(
        session, current_project_id(), show_free=principal.is_admin
    )
