"""Curation router sub-module: the library's home counts and one photo's detail, preview and files.

- ``GET {L}``  the library summary (counts equal to the lists they open)

``{L}`` is ``/library`` under the bound project; every route refuses a workspace project
(``require_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.queries.item_filter.scope import FilterScope
from src.db.session import project_tx
from src.routers.curation._common import router
from src.schemas.curation.library_organise import LibrarySummary
from src.services.library.scope import require_library
from src.services.library.summary import library_summary


_LIBRARY = [Depends(require_library)]


@router.get('/library', response_model=LibrarySummary, dependencies=_LIBRARY, tags=['Library'])
async def get_library_summary(session: DbSessionDep) -> LibrarySummary:
    """Photo, video, track, favourite, album and place counts of the library, and how far the face
    and people signals have got (pending and failed photos; a skipped one counts as done)."""
    project = current_project_id()
    async with project_tx(session, project):
        return await library_summary(session, FilterScope(project_id=project))
