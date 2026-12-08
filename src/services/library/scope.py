"""The guards of the project kinds: a library route needs a library, a workspace route a workspace."""

from __future__ import annotations

from src.config.project_context import current_project
from src.services.rejections import rejection


def require_library() -> None:
    """FastAPI dependency: ``409 project_not_library`` unless the bound project's kind is ``library``."""
    record = current_project().record
    if record.kind != 'library':
        raise rejection(
            409,
            'project_not_library',
            f'project {record.slug!r} is a {record.kind}, not a library: this route needs a library',
            project=record.slug,
        )


def require_workspace() -> None:
    """``409 project_is_library`` when the bound project is a library.

    A library hides trashed and hidden photos only on its own routes, so a workspace route that
    reads photos must never answer for one.
    """
    record = current_project().record
    if record.kind == 'library':
        raise rejection(
            409,
            'project_is_library',
            f'project {record.slug!r} is a library: this route is for a workspace; '
            'a library serves its photos on its /library routes',
            project=record.slug,
        )
