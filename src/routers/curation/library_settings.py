"""Curation router sub-module: the library settings (``{L}`` is ``/library`` of a project).

Thin adapters over :mod:`src.services.library.settings`. Every route needs a library project
(``409 project_not_library``). ``GET,PUT /curation/settings`` (the strategy defaults) is another route.
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.schemas.curation.library_create import LibrarySettings, LibrarySettingsPatch
from src.services.library import quarantine, settings
from src.services.library.scope import require_library


TAG = 'Library settings'
LIBRARY = [Depends(require_library)]


@router.get('/library/settings', response_model=LibrarySettings, tags=[TAG], dependencies=LIBRARY)
async def get_library_settings(session: DbSessionDep) -> LibrarySettings:
    """The library's settings with their defaults, the language codes this build ships and the place
    the photos suggest as home."""
    return await settings.get_settings_wire(session, current_project_id())


@router.patch('/library/settings', response_model=LibrarySettings, tags=[TAG], dependencies=LIBRARY)
async def patch_library_settings(
    session: DbSessionDep, body: LibrarySettingsPatch
) -> LibrarySettings:
    """Change the settings named in the body. 422 for a language the build does not ship, a place that
    is not a `place` filter value or a null for a setting that has none; 409 `revision_conflict` when
    `expected_revision` is behind. Turning `quarantine` on is refused with 422 `read_only` while a folder
    source of the library is read-only for the server (the quarantine overlay opens a folder)."""
    if body.quarantine:
        await quarantine.require_writable(session, current_project_id())
    return await settings.patch_settings(session, current_project_id(), body)
