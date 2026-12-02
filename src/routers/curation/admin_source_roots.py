"""The admin's source-folder routes (chapter 13, lane L-MEM): which server folders each person may ingest from.

``GET /admin/source_roots`` lists the folders the install offers, each by the name it gave it (``source_root``
for ``OP_SOURCE_ROOT``, and each ``OP_SOURCE_PATH_ALIASES`` name) with how many people hold it.
``PUT /admin/users/{user_id}/source_roots`` makes a person's grants exactly the list sent (a step-up route) and
writes the ``source_roots_changed`` audit row in the same transaction. An admin reads every folder whatever
is granted, so a grant matters only to a person with the ``user`` role. Both are class ``admin``
(``src/routers/_access.py``). The routes live in their own module so the admin users router, written in
parallel, never shares a file with them.
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import Depends, Request, Response

from src.core.auth import Principal, request_context, require_admin, require_reauth
from src.routers.curation.projects import global_router
from src.schemas.curation.admin_accounts import SourceRootGrant, SourceRootOption, SourceRootOptions
from src.services.accounts import source_roots


@global_router.get('/admin/source_roots', response_model=SourceRootOptions, tags=['admin'])
async def list_source_roots(
    _admin: Annotated[Principal, Depends(require_admin)],
) -> SourceRootOptions:
    """Every source folder the server offers, by name, and how many people may use it."""
    return SourceRootOptions(
        roots=[
            SourceRootOption(root_name=name, label=name, granted_count=count)
            for name, count in await source_roots.options()
        ]
    )


@global_router.put('/admin/users/{user_id}/source_roots', status_code=204, tags=['admin'])
async def set_source_roots(
    user_id: uuid.UUID,
    body: SourceRootGrant,
    request: Request,
    _admin: Annotated[Principal, Depends(require_admin)],
    _fresh: Annotated[Principal, Depends(require_reauth)],
) -> Response:
    """Make the person's source folders exactly ``root_names``. 404 ``user_not_found`` for an unknown
    person; 422 for a name the server does not offer."""
    await source_roots.set_grants(user_id, body.root_names, request_context(request))
    return Response(status_code=204)
