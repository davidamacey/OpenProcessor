"""Face recognition per library: the one switch every face decision of a library reads, and the guard of
the people routes while it is off (the purge of what it found is :mod:`~src.services.library.people.face_purge`).

A library's setting ``faces_enabled`` is effective only while the deployment's ``OP_FACES_ENABLED`` is
on; :func:`faces_on` is the one place the two meet. The ingest recipe, the assignment tick, the grouping
chain and the people routes read it. The deployment's own readers (the model choices, the health and
analyze routes) keep :func:`src.config.faces.faces_enabled`: they describe the deployment, not a library.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.faces import faces_enabled
from src.db.session import async_session_factory, project_tx
from src.domain import people_words as words
from src.services.library import settings
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def faces_on(values: settings.LibraryValues) -> bool:
    """Whether the library detects and groups faces: the deployment's switch and the library's."""
    return faces_enabled() and values.faces_enabled


def off_sentence(values: settings.LibraryValues) -> str | None:
    """Why face recognition is off for the library, or ``None`` while it is on."""
    if faces_on(values):
        return None
    return words.FACES_OFF_LIBRARY if not values.faces_enabled else words.FACES_OFF_DEPLOYMENT


async def library_values(project: uuid.UUID) -> settings.LibraryValues:
    """The project's stored library settings, read in a short transaction of its own (for a caller
    that holds no session of the project: an ingest service being built)."""
    async with async_session_factory()() as session, project_tx(session, project):
        return await settings.read_values(session, project)


async def require_faces_on(session: AsyncSession, project: uuid.UUID) -> None:
    """The guard of the people routes: face recognition is on for the library.

    Raises:
        RequestRejectedError: 409 ``faces_off`` with the sentence that says which switch is off.
    """
    async with project_tx(session, project):
        values = await settings.read_values(session, project)
    sentence = off_sentence(values)
    if sentence is not None:
        raise rejection(409, 'faces_off', sentence)
