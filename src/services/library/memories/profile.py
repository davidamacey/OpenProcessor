"""The library's ``memories_profile``: the stored document, or the defaults while it never saved one.

Split from the builder so the Events list can read the standout bar without importing the whole memories
build (which reaches library search, which reaches the events list).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import config as config_repo
from src.schemas.curation.memories_profile import MemoriesProfileBody


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PROFILE_KIND = 'memories_profile'
PROFILE_DOCUMENT = 'default'


class ProfileError(RuntimeError):
    """The stored ``memories_profile`` no longer fits its model: nothing is built (fail closed)."""


async def load_profile(session: AsyncSession, project: uuid.UUID) -> MemoriesProfileBody:
    """The library's memories profile, the defaults while it never saved one.

    Raises:
        ProfileError: the stored document does not fit the body model.
    """
    doc = await config_repo.get_config(
        session, project_id=project, kind=PROFILE_KIND, name=PROFILE_DOCUMENT
    )
    if doc is None:
        return MemoriesProfileBody()
    try:
        return MemoriesProfileBody.model_validate(doc.body)
    except ValueError as exc:
        msg = f'the stored {PROFILE_KIND} {PROFILE_DOCUMENT!r} no longer fits its model'
        raise ProfileError(msg) from exc
