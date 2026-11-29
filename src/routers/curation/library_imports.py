"""Curation router sub-module: bring in a library (``{L}`` is ``/library``).

``POST {L}/imports/{kind}/batch`` applies one batch of what another service (``takeout``, ``immich``) knows
about photos the product already holds and about albums; ``GET {L}/imports`` lists what earlier imports
brought in. The import scripts (``scripts/library/``) run outside the product and call the first route.
Thin adapters over :mod:`src.services.library.imports`; every route needs a library project (409
``project_not_library``).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.schemas.curation.library_organise import DEFAULT_PAGE, MAX_PAGE
from src.schemas.curation.library_tidy import (
    ImportBatchRequest,
    ImportBatchResult,
    Imports,
    ImportSource,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import imports
from src.services.library.scope import require_library


TAG = 'Library imports'
LIBRARY = [Depends(require_library)]


@router.get('/library/imports', response_model=Imports, tags=[TAG], dependencies=LIBRARY)
async def list_library_imports(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> Imports:
    """The photos and albums earlier imports brought in, newest first, with a served line about running the
    import again."""
    try:
        return await imports.list_imports(session, current_project_id(), cursor=cursor, limit=limit)
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/library/imports/{kind}/batch',
    response_model=ImportBatchResult,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def apply_library_import_batch(
    kind: ImportSource, body: ImportBatchRequest
) -> ImportBatchResult:
    """Apply up to 500 items of an import, in one transaction and one operation (`library_import`, undone by
    its id). The photos must be in the library already (ingest the files first). A field is written only
    when the source's value changed since the last import and no person decided the field since; a second
    identical batch writes nothing."""
    return await imports.apply_batch(current_project_id(), kind, body.items)
