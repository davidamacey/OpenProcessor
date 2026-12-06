"""The estimate shown before plate reading is turned on: how many photos hold a vehicle large enough to read.

A count of the library's photos, never a text. The sentence is served so the screen renders it as it is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.library_identity_text import IDENTITY_TEXT_VEHICLE_MIN_PX, VEHICLE_CLASSES
from src.db.repos import library_identity_text_estimate as repo
from src.db.session import project_tx
from src.schemas.curation.library_photo_identity_text import IdentityTextEstimate


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def sentence(photos: int) -> str:
    """What the count says: how many photos reading would look at, and the reading is done in the background."""
    if photos == 0:
        return 'No photo holds a vehicle large enough to read a plate yet.'
    noun = 'photo holds' if photos == 1 else 'photos hold'
    return (
        f'{photos:,} {noun} a vehicle large enough to read a plate. '
        'Reading runs in the background and your photos stay usable meanwhile.'
    )


async def estimate(session: AsyncSession, project: uuid.UUID) -> IdentityTextEstimate:
    """The photos plate reading would look at."""
    async with project_tx(session, project):
        photos = await repo.photos_with_vehicles(
            session, project, VEHICLE_CLASSES, IDENTITY_TEXT_VEHICLE_MIN_PX
        )
    return IdentityTextEstimate(photos=photos, sentence=sentence(photos))
