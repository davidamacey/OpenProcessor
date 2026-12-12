"""The request path as the route template, never the raw path.

A path can hold a single-use secret (``/curation/auth/setup/{token}/password``, the unsubscribe
link). A log line that names the raw path keeps it (OWASP Logging Cheat Sheet, "Data to exclude":
access tokens and other secrets). Starlette puts the matched route in ``scope['route']`` once the
router matched (https://www.starlette.io/routing/); FastAPI keeps an included router's routes
relative to it, so the full template comes from ``fastapi.routing.iter_route_contexts``.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from fastapi.routing import iter_route_contexts


if TYPE_CHECKING:
    from collections.abc import MutableMapping

    from fastapi import FastAPI, Request


UNMATCHED = '<unmatched>'
"""Logged for a request no route matched: its raw path may hold anything."""

current_scope: ContextVar[MutableMapping[str, Any] | None] = ContextVar(
    'current_scope', default=None
)
"""The ASGI scope of the request being served, set by ``http_duration_middleware`` before the inner app runs.

Code below the middleware (a statement hook, a log processor) reads the matched route from it once the
router has matched (``scope['route']`` is filled in place), without holding the request."""


def _template_index(app: FastAPI) -> dict[int, str]:
    """Route object to its full path template (``route.path`` of an included router is relative)."""
    index: dict[int, str] | None = getattr(app.state, 'route_templates', None)
    if index is None:
        index = {
            id(ctx.original_route): ctx.path for ctx in iter_route_contexts(app.routes) if ctx.path
        }
        app.state.route_templates = index
    return index


def matched_template(request: Request) -> str | None:
    """The full path template of the route that matched, ``None`` when no route did."""
    return _template_index(request.app).get(id(request.scope.get('route')))


def logged_path(request: Request) -> str:
    """What a log event says about the path: the matched template, else :data:`UNMATCHED`."""
    return matched_template(request) or UNMATCHED
