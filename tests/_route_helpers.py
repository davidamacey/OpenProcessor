"""Flatten ``app.routes`` for tests.

FastAPI wraps each ``include_router`` in an ``_IncludedRouter`` instead of copying
its routes into ``app.routes``, so a plain ``isinstance(route, APIRoute)`` walk sees
none of the mounted endpoints. ``iter_route_contexts`` yields each endpoint with its
full, prefixed path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from fastapi.routing import APIRoute, iter_route_contexts


if TYPE_CHECKING:
    from fastapi import APIRouter, FastAPI
    from fastapi.routing import RouteContext


def router_routes(router: APIRouter) -> list[RouteContext]:
    """The endpoints of one router, the routers it includes (a recipient's, a visitor's) among them."""
    return [
        ctx
        for ctx in iter_route_contexts(router.routes)
        if isinstance(ctx.original_route, APIRoute)
    ]


_APP_ROUTES: WeakKeyDictionary[FastAPI, tuple[int, tuple[RouteContext, ...]]] = WeakKeyDictionary()


def api_routes(app: FastAPI) -> list[RouteContext]:
    """The endpoints of ``app``. Building the contexts of one app takes seconds (FastAPI builds each
    route's effective dependant and response field on the walk) and some forty test modules walk the
    same app, so the walk is kept per app while its route table keeps its size."""
    cached = _APP_ROUTES.get(app)
    if cached is None or cached[0] != len(app.routes):
        found = tuple(
            ctx
            for ctx in iter_route_contexts(app.routes)
            if isinstance(ctx.original_route, APIRoute)
        )
        cached = _APP_ROUTES[app] = (len(app.routes), found)
    return list(cached[1])
