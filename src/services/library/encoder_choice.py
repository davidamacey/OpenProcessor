"""Which encoder a library embeds its photos with: the library's own choice, ``pe`` or ``mobileclip``.

The choice is the ``encoder`` key of the library settings (:mod:`src.services.library.settings`);
a library that never chose takes the install's ``OP_CORE_ENCODER``
(:func:`~src.services.core_encoder.install_encoder`). Every writer of a library's frame, crop and
video-frame vectors resolves its encoder here, never from the install setting; a workspace has no
choice (PE, :func:`project_encoder` answers ``None``). Readers follow the vectors instead: a text
query is embedded with the text tower of each space's own model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import current_project, current_project_id
from src.services.core_encoder import CoreEncoder, CoreKey, encoder_of, install_encoder
from src.services.library import settings
from src.services.library.people.face_switch import library_values


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.projects import ProjectRecord


def chosen_key(values: settings.LibraryValues) -> CoreKey:
    """The library's encoder key: its own choice, else the install's."""
    if values.encoder == 'pe':
        return 'pe'
    if values.encoder == 'mobileclip':
        return 'mobileclip'
    return install_encoder().key


async def chosen_encoder(session: AsyncSession, project_id: uuid.UUID) -> CoreEncoder:
    """The library's encoder, read in the caller's project transaction."""
    return encoder_of(chosen_key(await settings.read_values(session, project_id)))


async def library_encoder(project_id: uuid.UUID) -> CoreEncoder:
    """The library's encoder, read in a short transaction of its own."""
    return encoder_of(chosen_key(await library_values(project_id)))


def encoder_for(record: ProjectRecord, values: settings.LibraryValues) -> CoreEncoder:
    """The encoder of the library ``record`` whose settings are ``values``: the built-in ``core``
    library follows the install, any other its own choice."""
    return install_encoder() if record.reserved else encoder_of(chosen_key(values))


async def project_encoder() -> CoreEncoder | None:
    """The encoder of the bound project's library vectors; ``None`` for a workspace (PE, its own
    models). The built-in ``core`` library follows the install."""
    record = current_project().record
    if record.kind != 'library':
        return None
    if record.reserved:
        return install_encoder()
    return await library_encoder(current_project_id())


__all__ = ['chosen_encoder', 'chosen_key', 'encoder_for', 'library_encoder', 'project_encoder']
