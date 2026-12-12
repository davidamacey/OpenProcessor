"""The guards of the project kinds: a library route needs a library, a workspace route a workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project
from src.services.projects.registry import get_project_registry
from src.services.rejections import rejection


if TYPE_CHECKING:
    from src.core.exceptions import RequestRejectedError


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


def _reserved_refusal(slug: str) -> RequestRejectedError:
    return rejection(
        409,
        'project_reserved',
        f"'{slug}' is the built-in library of the inference API routes: no phone connects to it. "
        'Make a library of your own for your phone.',
        project=slug,
    )


def require_unreserved_library() -> None:
    """The bound library is not the reserved built-in one (409 ``project_reserved``, as patch, archive and delete
    answer for it). The phone routes run it after :func:`require_library` (``phone.require_phone_library``)."""
    record = current_project().record
    if record.reserved:
        raise _reserved_refusal(record.slug)


async def refuse_reserved_library(slug: str) -> None:
    """Refuse a pairing or a device connect for the reserved built-in library (409 ``project_reserved``). An
    unknown slug is left to the caller, which answers it as a library the person does not own."""
    record = await get_project_registry().lookup(slug)
    if record is not None and record.reserved:
        raise _reserved_refusal(slug)
