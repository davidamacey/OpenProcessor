"""The library's culling profile: the document ``default`` of kind ``culling_profile``, else defaults.

Read inside the caller's project transaction with the caller's session, so the request scope can carry
the blur limit without a second connection. A library that never saved the document gets the default
profile at revision 0; a stored body the model no longer accepts refuses (fail closed) rather than
falling back to numbers the person never chose.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import ValidationError

from src.db.repos import config as config_repo
from src.schemas.curation.culling_profile import CullingProfileBody


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

KIND: Final = 'culling_profile'
DOCUMENT: Final = 'default'
_LOG = logging.getLogger(__name__)


class StoredProfileError(RuntimeError):
    """The stored culling profile does not fit the body model (save it again to repair it)."""


@dataclass(frozen=True)
class Profile:
    """The profile at the revision read; ``revision`` 0 is the default, never saved."""

    body: CullingProfileBody
    revision: int


async def load(session: AsyncSession, project_id: uuid.UUID) -> Profile:
    """The bound library's profile."""
    doc = await config_repo.get_config(session, project_id=project_id, kind=KIND, name=DOCUMENT)
    if doc is None:
        return Profile(CullingProfileBody(), 0)
    try:
        return Profile(CullingProfileBody.model_validate(doc.body), doc.revision)
    except ValidationError as exc:
        msg = f'the stored {KIND} {DOCUMENT!r} (revision {doc.revision}) no longer fits its model'
        raise StoredProfileError(msg) from exc


async def blur_limit(session: AsyncSession, project_id: uuid.UUID) -> float | None:
    """The ``blur_max`` the library's quality filter draws its line at; ``None`` when the stored
    profile is unreadable, so only a request that needs the limit refuses, not every list."""
    try:
        return (await load(session, project_id)).body.thresholds.blur_max
    except StoredProfileError:
        _LOG.warning(
            'culling profile of %s is unreadable; the quality filter is refused', project_id
        )
        return None
