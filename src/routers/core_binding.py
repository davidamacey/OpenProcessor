"""The dependency that binds the built-in ``core`` library for the inference API routes.

``/search``, ``/query`` and the other stored routes of the inference API have no project in their
path: they always read and write ``core``. Binding it as a request dependency gives them the same
project context, space resolution and read-only guard as a curation route (it must be ``async``:
a sync dependency runs in a thread and the context variable it sets never reaches the handler).
"""

from __future__ import annotations

from fastapi import Request

from src.config.projects import CORE_SLUG, ProjectRecord
from src.routers.curation._project_deps import bind_path_project


async def bind_core(request: Request) -> ProjectRecord:
    """Bind ``core`` for the rest of the request (404 ``project_not_found`` before the first start
    of a server has created it)."""
    return await bind_path_project(request, CORE_SLUG)
