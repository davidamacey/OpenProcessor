"""Reads the training export makes of the current run's groups (no writes, no commits).

An image-level member is a ``photo_key``; the export names frames by wire ``image_id``, so the read
turns the wire ids into keys through ``uq_photos_image_id`` (the run's project) and answers by wire id.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import select

from src.db.models.near_dup import NearDupMember, NearDupRun
from src.db.models.photos import Photo
from src.domain.near_dup import Seat
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

    from sqlalchemy.ext.asyncio import AsyncSession

# Ids per read: a lookup size for an expanding ``IN`` list (one parameter per id, far under the
# 65,535 limit of ``src.db.params``), not a size derived from the limit.
MEMBER_CHUNK = 4000


async def dedup_seats(
    session: AsyncSession, run_id: uuid.UUID, image_ids: Iterable[str]
) -> dict[str, Seat]:
    """The dedup-group seat of each frame of ``image_ids`` (wire ids) grouped in ``run_id``."""
    ids = sorted({to_uuid(i) for i in image_ids})
    project = select(NearDupRun.project_id).where(NearDupRun.id == run_id).scalar_subquery()
    seats: dict[str, Seat] = {}
    for start in range(0, len(ids), MEMBER_CHUNK):
        rows = await session.execute(
            select(
                Photo.image_id,
                NearDupMember.group_id,
                NearDupMember.is_representative,
                NearDupMember.cosine_to_rep,
            )
            .join(Photo, Photo.photo_key == NearDupMember.member_id)
            .where(
                NearDupMember.run_id == run_id,
                NearDupMember.purpose == 'dedup',
                Photo.project_id == project,
                Photo.image_id.in_(ids[start : start + MEMBER_CHUNK]),
            )
        )
        for r in rows:
            seats[to_wire(r.image_id)] = Seat(
                str(r.group_id), r.is_representative, float(r.cosine_to_rep)
            )
    return seats
