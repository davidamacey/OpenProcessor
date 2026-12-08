"""Curation router sub-module: the readable folder tree of uploaded originals (``{L}`` is ``/library``).

``GET {L}/storage_tree`` serves the setting, the links made, the photos still waiting and why the tree cannot be
kept (a bucket store); ``POST {L}/storage_tree/build`` starts the job that makes or repairs the links, or answers the
job already running. Thin adapters over :mod:`src.services.library.storage_tree`; every route needs a library
project (409 ``project_not_library``).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_tidy import StorageTree
from src.services.library import storage_tree
from src.services.library.scope import require_library


TAG = 'Library tidy'
LIBRARY = [Depends(require_library)]


@router.get('/library/storage_tree', response_model=StorageTree, tags=[TAG], dependencies=LIBRARY)
async def get_storage_tree(session: DbSessionDep) -> StorageTree:
    """The tree's state: `enabled`, the layout, the links made, the photos waiting, the last build, and `refusal`
    (why the tree cannot be kept; null when it can)."""
    return await storage_tree.read_tree(session, current_project_id())


@router.post(
    '/library/storage_tree/build',
    status_code=202,
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def build_storage_tree(session: DbSessionDep, _job_key: JobStartKey = None) -> JobRefWire:
    """Make or repair the links (a job). 409 `invalid_request` while the tree is off or refused; while a build
    runs, the answer is that running job."""
    return await storage_tree.start_build(session, current_project_id())
