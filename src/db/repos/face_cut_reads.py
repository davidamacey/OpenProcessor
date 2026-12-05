"""The faces the people screens show, with the photo each is cut from: the read of the face thumbnail job.

One statement per page, by face key (keyset, never ``OFFSET``): the primary key of ``face_state`` from the
last key on, its person state filtered, the face and photo by their primary keys, the video frame (a video
face is cut from the still kept for its frame) by its primary key. A photo in the locked folder is left out
(its tiles are never kept). The session is inside the job's ``project_tx``; nothing is written.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy import ARRAY, Text, bindparam, text

from src.db.repos.photo_reads import PhotoSource, photo_source_of


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

SHOWN_STATES: Final = ('assigned', 'confirmed', 'suggested')
"""The person states a face tile is drawn for: a person's faces and the faces the review band asks about."""

_FACES_TO_CUT = text(
    'SELECT fs.face_key, f.bbox, vf.still_key, p.photo_key, p.image_id, p.storage_key, p.size_bytes, '
    'p.imohash, p.content_sha256, p.width, p.height, p.media_kind, false AS locked '
    'FROM face_state fs JOIN faces f ON f.face_key = fs.face_key '
    'JOIN photos p ON p.photo_key = f.photo_key '
    'LEFT JOIN video_frames vf ON vf.video_frame_key = f.video_frame_key '
    'WHERE fs.project_id = :p AND fs.face_key > :after AND fs.person_state = ANY(:states) '
    'AND NOT EXISTS (SELECT 1 FROM photo_state ps WHERE ps.photo_key = p.photo_key AND ps.locked) '
    'ORDER BY fs.face_key LIMIT :limit'
).bindparams(bindparam('states', type_=ARRAY(Text())))


@dataclass(frozen=True)
class FaceCut:
    """A face to cut: its key, its box in the frame it was found in and the photo (and for a video face,
    the kept still of the frame, ``None`` when it was not kept)."""

    face_key: int
    bbox: tuple[float, float, float, float]
    photo: PhotoSource
    still_key: str | None


async def faces_to_cut(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: int,
    limit: int,
    states: Sequence[str] = SHOWN_STATES,
) -> list[FaceCut]:
    """The next ``limit`` faces of ``states`` above face key ``after``, in key order."""
    rows = (
        await session.execute(
            _FACES_TO_CUT, {'p': project, 'after': after, 'limit': limit, 'states': list(states)}
        )
    ).mappings()
    cuts = []
    for row in rows:
        x1, y1, x2, y2 = (float(v) for v in row['bbox'])
        cuts.append(
            FaceCut(row['face_key'], (x1, y1, x2, y2), photo_source_of(row), row['still_key'])
        )
    return cuts
