"""The guard of every library route: the bound project must be a library."""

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
