"""``/internal/phone/v1/upload_hooks``: the one route tusd's HTTP hooks call (chapter 16, lane L-UP).

``api-py`` is not published and the front never forwards a public path that starts with ``/internal/``;
the route is not in the OpenAPI contract (``include_in_schema=False``). It is class ``internal``: the
app's ``authenticate`` checks the ``Authorization`` header tusd forwards (``-hooks-http-forward-headers``), and
the service checks it again for what an upload needs, in every hook that carries a request. The handler only
parses and answers; the checks and the work are ``src/services/phone/upload_hooks.py``.

A refusal is a 200 answer carrying tusd's ``HTTPResponse`` (and ``RejectUpload`` for ``pre-create``):
tusd treats any non-2xx answer of a hook as an internal failure and sends the client a 500
(https://tus.github.io/tusd/advanced-topics/hooks/). That holds for a refusal of ``authenticate`` too
(:class:`HookRoute`).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute

from src.config.projects import ProjectRecord
from src.routers.curation._project_deps import bind_path_project
from src.schemas.curation.phone_upload_hooks import HookRequest
from src.services.accounts import AccountRefusalError
from src.services.phone.upload_access import UploadAccess, get_upload_access
from src.services.phone.upload_hooks import handle_hook, sign_in_refusal
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from fastapi import Response


class HookRoute(APIRoute):
    """The hook route's class: a refusal of the app's sign-in check still reaches tusd as a 2xx answer.

    ``authenticate`` (the app-level dependency) refuses a missing, dead or scope-less forwarded key with a 401
    or 403 before the handler runs; tusd would turn that answer into a 500 for the phone, which then retries a
    key that will never work instead of asking its person to connect again. FastAPI solves the app-level
    dependencies inside the route handler, so wrapping it catches that refusal
    (https://fastapi.tiangolo.com/how-to/custom-request-and-route/). A database that cannot be reached is not
    an :class:`AccountRefusalError`: tusd fails the hook and the phone retries.
    """

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def answer(request: Request) -> Response:
            try:
                return await handler(request)
            except AccountRefusalError as refused:
                hook_type = await _hook_type(request)
                return JSONResponse(sign_in_refusal(refused, hook_type).to_wire())

        return answer


async def _hook_type(request: Request) -> str:
    """The hook's ``Type`` from the body (``Request.body`` keeps what FastAPI read); ``''`` when unreadable."""
    try:
        body = json.loads(await request.body())
    except ValueError:
        return ''
    return str(body.get('Type', '')) if isinstance(body, dict) else ''


router = APIRouter(prefix='/internal/phone/v1', include_in_schema=False, route_class=HookRoute)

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
