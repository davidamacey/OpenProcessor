"""What the in-app pictures that stand for a photo carry to be covered: the cover of a collection, a neighbour's
thumbnail, a photo along a track (plan 15 sections 4.2, 4.9).

A tile page asks :func:`~src.services.privacy.redact_boxes.redact_for_photos` for its own photos. A cover is the
thumbnail of one photo that the card names, so the same answer is read here for the photos a page of cards names:
one read of the surface's styles and one batched read of boxes per page, never one per card. Under ``show`` (no
style) nothing more is read and every answer is empty. A cover whose photo cannot be found in the library is
``pending``: the picture stays covered.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.photos import photo_keys_by_image_id
from src.schemas.curation.privacy_display import PictureRedaction
from src.services.curation.plate_text_mode import project_is_library
from src.services.privacy.redact_boxes import (
    PhotoRedaction,
    redact_for_frames,
    redact_for_photos,
    surface_styles,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.redact_box_reads import Frame

NOT_FOUND = PhotoRedaction(pending=True)
"""A cover whose photo is not in the library: nothing says what it shows, so it is covered."""


async def covers_by_key(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int | None]
) -> dict[int, PhotoRedaction]:
    """The boxes and the pending flag of each photo key among ``photo_keys`` (a ``None``, a card with no cover, is
    left out), for the ``in_app`` surface; inside the caller's ``project_tx``."""
    wanted = sorted({k for k in photo_keys if k is not None})
    if not wanted:
        return {}
    styles = await surface_styles(session, project)
    return await redact_for_photos(session, project, wanted, styles)


async def covers_by_frame(
    session: AsyncSession, project: uuid.UUID, frames: Iterable[Frame]
) -> dict[Frame, PhotoRedaction]:
    """The boxes and the pending flag of each frame (photo key and time) of a video among ``frames``: the picture is
    the kept still of the frame, not the video's poster; inside the caller's ``project_tx``."""
    wanted = sorted(set(frames))
    if not wanted:
        return {}
    return await redact_for_frames(session, project, wanted, await surface_styles(session, project))


async def covers_by_image_id(
    session: AsyncSession, project: uuid.UUID, image_ids: Iterable[str | None]
) -> dict[str, PhotoRedaction]:
    """:func:`covers_by_key` for the photos a card names by wire id: one more batched read maps the ids to
    keys, and only while a subject is covered."""
    wanted = sorted({i for i in image_ids if i is not None})
    if not wanted:
        return {}
    styles = await surface_styles(session, project)
    if not styles:
        return {i: PhotoRedaction() for i in wanted}
    keys = await photo_keys_by_image_id(session, project, wanted)
    found = await redact_for_photos(session, project, list(keys.values()), styles)
    return {i: found[keys[i]] if i in keys else NOT_FOUND for i in wanted}


async def faces_covered(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the in-app action of faces is ``blur`` or ``hide`` (and faces are on): a picture that is a face
    crop shows the covered subject whole, so it is not served."""
    return 'face' in await surface_styles(session, project)


async def plate_crops_covered(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether a crop of a plate reading is withheld: the in-app action of plates is ``blur`` or ``hide`` (and plate
    reading is on) in a library. A crop of a plate shows the covered subject whole, as a face crop does. A
    workspace is training data and is never covered, so its labeler always sees the crops it labels."""
    return 'plate' in await surface_styles(session, project) and await project_is_library(
        session, project
    )


def cover_of[K](covers: Mapping[K, PhotoRedaction], key: K | None) -> PhotoRedaction:
    """The redaction of a card's cover: nothing to draw for a card with no cover; a cover that was not asked
    for is a bug and raises."""
    return PhotoRedaction() if key is None else covers[key]


def served(redaction: PhotoRedaction) -> dict[str, Any]:
    """The two fields of a model that carries the redaction of its picture (:class:`~src.schemas.curation.privacy_display.PictureRedaction`)."""
    return {'redact': list(redaction.boxes), 'redact_pending': redaction.pending}


def picture_of(redaction: PhotoRedaction) -> PictureRedaction:
    """The redaction of one picture of a list that carries one per picture (a neighbour, a shot)."""
    return PictureRedaction(redact=list(redaction.boxes), redact_pending=redaction.pending)
