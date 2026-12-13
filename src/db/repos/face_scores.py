"""The stored faces a photo's blink and smile scores are judged on, and the write of those scores onto the faces.

The ``expressions`` scope of the reprocess (:mod:`src.services.curation.reprocess_expressions`) judges the faces a photo
already has with no detector run, so each face keeps its row, its key, its person and its claims: it reads the box
and the five points the detector found (a face a person drew has no points and is never judged) and writes only the two
score columns of a face that is there. One read and one write per chunk of photos; no statement per face.

Statements, with the index each uses (the plan test is ``tests/db/test_face_score_plans.py``, run as the application
role): ``STORED_FACES`` ``ix_faces_photo_key`` and each photo by its primary key; ``SET_SCORES`` ``pk_faces``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, Float, bindparam, text

from src.db.repos.faces import lock_faces
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

STORED_FACES = text(
    'SELECT f.photo_key, f.face_key, f.bbox, f.landmarks, p.width, p.height FROM faces f '
    'JOIN photos p ON p.photo_key = f.photo_key '
    'WHERE f.project_id = :project AND f.photo_key = ANY(:keys) AND f.video_frame_key IS NULL '
    'ORDER BY f.photo_key, f.face_key'
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
SET_SCORES = text(
    'UPDATE faces f SET eyes_closed = v.eyes_closed, smile = v.smile '
    'FROM unnest(:keys, :eyes, :smiles) AS v(face_key, eyes_closed, smile) '
    'WHERE f.project_id = :project AND f.face_key = v.face_key '
    'AND (f.eyes_closed IS DISTINCT FROM v.eyes_closed OR f.smile IS DISTINCT FROM v.smile)'
).bindparams(
    bindparam('keys', type_=ARRAY(BigInteger())),
    bindparam('eyes', type_=ARRAY(Float(24))),
    bindparam('smiles', type_=ARRAY(Float(24))),
)


@dataclass(frozen=True)
class StoredFace:
    """A still photo's face as the scores need it: its box and five points as stored (fractions of the displayed frame)
    and the frame's size."""

    photo_key: int
    face_key: int
    bbox: tuple[float, float, float, float]
    landmarks: tuple[float, ...] | None
    """``None`` for a face a person drew: it has no detection, so it is not judged."""
    width: int
    height: int


async def stored_faces(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Sequence[int]
) -> list[StoredFace]:
    """The still-photo faces of ``photo_keys`` in photo and face key order (``ix_faces_photo_key``)."""
    keys = sorted(set(photo_keys))
    if not keys:
        return []
    rows = await session.execute(STORED_FACES, {'project': project_id, 'keys': keys})
    return [
        StoredFace(
            r.photo_key,
            r.face_key,
            (r.bbox[0], r.bbox[1], r.bbox[2], r.bbox[3]),
            None if r.landmarks is None else tuple(r.landmarks),
            r.width,
            r.height,
        )
        for r in rows
    ]


async def put_scores(
    session: AsyncSession,
    project_id: uuid.UUID,
    scores: Sequence[tuple[int, float | None, float | None]],
) -> int:
    """Set ``(face_key, eyes_closed, smile)`` on the faces that are still there, ``None`` where the engine did not
    judge a face (a score it had is then removed: absent, never zero). The faces are locked first (rank 7, in key
    order). Rows that already hold the values are not written. Returns the faces changed."""
    if not scores:
        return 0
    held = set(await lock_faces(session, [k for k, _, _ in scores]))
    rows = sorted(s for s in scores if s[0] in held)
    if not rows:
        return 0
    result = await session.execute(
        SET_SCORES,
        {
            'project': project_id,
            'keys': [k for k, _, _ in rows],
            'eyes': [e for _, e, _ in rows],
            'smiles': [s for _, _, s in rows],
        },
    )
    return rows_affected(result)
