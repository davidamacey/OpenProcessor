"""What the viewer's focus targets read, for one photo or a few at once (plan 17 section 4).

Each statement takes ``photo_key = ANY`` over the photos asked about and answers every photo in one round trip, so a
compare of four photos reads no more than a detail of one. The faces read is ``ix_faces_photo_key``; the main-subject
read is ``ix_detections_photo_key`` (``fk_index('detections', 'photo_key')``) with a sort of the photo's own
detections. The statements are module constants so the plan test reads the very text the code sends. Every function
runs inside the caller's ``project_tx``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.types import BigInteger

from src.domain.focus_targets import Box, FaceFacts, SubjectFacts


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))

FOCUS_FACES_SQL = text(
    'SELECT f.photo_key, f.face_key, f.bbox, f.sharpness, f.side_px FROM faces f '
    'WHERE f.project_id = :project AND f.photo_key = ANY(:keys) AND f.video_frame_key IS NULL '
    'ORDER BY f.photo_key, f.face_key'
).bindparams(_KEYS)
"""The faces found in the photos themselves (a video's frame faces are not a photo's)."""

MAIN_SUBJECT_SQL = text(
    'SELECT DISTINCT ON (d.photo_key) d.photo_key, d.class_name, d.bbox FROM detections d '
    'WHERE d.project_id = :project AND d.photo_key = ANY(:keys) AND d.bbox IS NOT NULL '
    'ORDER BY d.photo_key, '
    '((d.bbox[3] - d.bbox[1]) * (d.bbox[4] - d.bbox[2]) * COALESCE(d.confidence, 0)) DESC, d.detection_key'
).bindparams(_KEYS)
"""The detection of each photo with the largest area times confidence; a tie goes to the earlier detection."""


def _box(values: Sequence[float]) -> Box:
    x1, y1, x2, y2 = values
    return (x1, y1, x2, y2)


async def focus_faces(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, list[FaceFacts]]:
    """The faces of each photo asked about; a photo with none has no entry."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        FOCUS_FACES_SQL, {'project': project_id, 'keys': sorted(set(photo_keys))}
    )
    found: dict[int, list[FaceFacts]] = {}
    for r in rows:
        found.setdefault(r.photo_key, []).append(
            FaceFacts(r.face_key, _box(r.bbox), r.sharpness, r.side_px)
        )
    return found


async def main_subjects(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, SubjectFacts]:
    """The main detection of each photo asked about; a photo with no detection has no entry."""
    if not photo_keys:
        return {}
    rows = await session.execute(
        MAIN_SUBJECT_SQL, {'project': project_id, 'keys': sorted(set(photo_keys))}
    )
    return {r.photo_key: SubjectFacts(r.class_name, _box(r.bbox)) for r in rows}
