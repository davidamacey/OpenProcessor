"""``/internal/phone/v1/upload_hooks``: the one route tusd's HTTP hooks call (chapter 16, lane L-UP).

``api-py`` is not published and the front never forwards a public path that starts with ``/internal/``;
the route is not in the OpenAPI contract (``include_in_schema=False``). It is class ``internal``
(nothing authenticates the caller), so the service checks the ``Authorization`` header tusd forwards
(``-hooks-http-forward-headers``) itself, in every hook that carries a request. The handler only
parses and answers; the checks and the work are ``src/services/phone/upload_hooks.py``.

A refusal is a 200 answer carrying tusd's ``HTTPResponse`` (and ``RejectUpload`` for ``pre-create``):
tusd treats any non-2xx answer of a hook as an internal failure and sends the client a 500
(https://tus.github.io/tusd/advanced-topics/hooks/).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request

from src.config.projects import ProjectRecord
from src.routers.curation._project_deps import bind_path_project
from src.schemas.curation.phone_upload_hooks import HookRequest
from src.services.phone.upload_access import UploadAccess, get_upload_access
from src.services.phone.upload_hooks import handle_hook
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from fastapi.responses import JSONResponse

router = APIRouter(prefix='/internal/phone/v1', include_in_schema=False)

AccessDep = Annotated[UploadAccess, Depends(get_upload_access)]
HookBody = Annotated[HookRequest, Body()]


@router.post('/upload_hooks', response_model=None)
async def upload_hooks(
    request: Request,
    hook: HookBody,
    access: AccessDep,
    authorization: Annotated[str | None, Header()] = None,
) -> JSONResponse | dict[str, object]:
    """Answer one tusd hook (``pre-create``, ``pre-finish`` or ``post-terminate``)."""

    async def bind(slug: str) -> ProjectRecord:
        try:
            return await bind_path_project(request, slug)
        except HTTPException:
            raise UploadRefusedError('library_not_writable') from None

    answer = await handle_hook(hook, authorization, access=access, bind=bind)
    return answer.to_wire()
