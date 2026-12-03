"""The dependencies every share route mounts: one per kind of share, never per handler (chapter 15 INTERFACE
section 5).

``album_scope`` (``/curation/shared/albums/{share_id}``), ``link_scope`` (``/curation/s/{link_id}``) and
``partner_scope`` (``/curation/shared/partners/{partner_id}``) are async generators: the database actor they
bind is a context variable, and a sync dependency would run in a thread that the endpoint never sees (the same
rule as ``authenticate`` and ``bind_path_project``). Each finds the share, binds it through
:mod:`src.services.sharing.guard`, enforces the route's least role (``ROUTE_ROLES``) and yields the
:class:`~src.services.sharing.guard.ShareScope`. A route lane mounts one on its router and reads the scope in
its handlers with the ``...ScopeDep`` annotations; FastAPI runs a dependency once per request, so the
router's and the handler's are the same.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, Path, Request

from src.core.auth import current_principal, request_class
from src.services.sharing import guard
from src.services.sharing.guard import ShareScope


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from src.core.auth import Principal


def _person_key(request: Request) -> int | None:
    """The key of the signed-in person (a session or a person's key), else ``None``: a job's or a service's
    key is no recipient."""
    principal: Principal = current_principal(request)
    return principal.user_key if principal.kind == 'user' else None


async def album_scope(
    request: Request, share_id: Annotated[str, Path()]
) -> AsyncIterator[ShareScope]:
    _klass, template = request_class(request)
    async with guard.album_binding(
        share_id, user_key=_person_key(request), method=request.method
    ) as scope:
        guard.enforce_route_role(scope, request.method, template)
        yield scope


async def partner_scope(
    request: Request, partner_id: Annotated[str, Path()]
) -> AsyncIterator[ShareScope]:
    _klass, template = request_class(request)
    async with guard.partner_binding(
        partner_id, user_key=_person_key(request), method=request.method
    ) as scope:
        guard.enforce_route_role(scope, request.method, template)
        yield scope


async def link_scope(
    request: Request, link_id: Annotated[str, Path()]
) -> AsyncIterator[ShareScope]:
    _klass, template = request_class(request)
    found = getattr(request.state, 'link_session', None)
    async with guard.link_binding(link_id, found, method=request.method) as scope:
        guard.enforce_route_role(scope, request.method, template)
        yield scope


AlbumScopeDep = Annotated[ShareScope, Depends(album_scope)]
PartnerScopeDep = Annotated[ShareScope, Depends(partner_scope)]
LinkScopeDep = Annotated[ShareScope, Depends(link_scope)]
