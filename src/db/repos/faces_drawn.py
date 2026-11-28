"""The rows of a face a person drew: its analyser, the face row, and the removal of all of it.

Every function takes a session inside ``project_tx`` and never commits. The face row is written
under the locks the caller took (``human.lock_gallery``); the removal holds the face
(rank 7, the last lock) and deletes what names it: the explicit entries (edges, gaps, cluster
members) and the row, whose ``face_state`` cascades. The vector is deleted by the caller first
(``services.erasure.catalogue.vector_delete_statement``), as the erasure does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import delete, insert

from src.db.models.items import Face
from src.db.repos.analysers import get_or_create_analyser
from src.db.repos.erasure import FACE_ENTRIES, ChunkRows, delete_explicit
from src.db.repos.faces import lock_faces


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

ANALYSER_KIND = 'face_drawn'
ANALYSER_NAME = 'face_drawn'
ANALYSER_VERSION = '1'


@dataclass(frozen=True)
class DrawnFace:
    """One face row. ``landmarks`` and ``det_score`` are both ``None`` for a face no detection
    found (``ck_faces_detection_pair``)."""

    face_id: uuid.UUID
    photo_key: int
    bbox: Sequence[float]
    landmarks: Sequence[float] | None
    det_score: float | None
    quality: float | None
    yaw_deg: float | None
    side_px: int


async def drawn_analyser(session: AsyncSession) -> int:
    """The analyser a drawn face names (``faces.analyser_id``); a person is its only parameter-free
    source, so one row serves every drawn face."""
    return await get_or_create_analyser(
        session, kind=ANALYSER_KIND, name=ANALYSER_NAME, version=ANALYSER_VERSION, params={}
    )


async def insert_face(
    session: AsyncSession, project: uuid.UUID, analyser_id: int, face: DrawnFace
) -> int:
    """The new face row (the caller holds its photo); its key."""
    result = await session.execute(
        insert(Face)
        .values(
            project_id=project,
            photo_key=face.photo_key,
            face_id=face.face_id,
            analyser_id=analyser_id,
            bbox=list(face.bbox),
            landmarks=None if face.landmarks is None else list(face.landmarks),
            det_score=face.det_score,
            quality=face.quality,
            yaw_deg=face.yaw_deg,
            side_px=face.side_px,
        )
        .returning(Face.face_key)
    )
    return int(result.scalar_one())


async def delete_face(session: AsyncSession, project: uuid.UUID, face_key: int) -> bool:
    """Hold the face, delete what names it and the row; ``False`` when it is already gone (a repeated
    undo)."""
    if not await lock_faces(session, [face_key]):
        return False
    rows = ChunkRows((), (), (), (face_key,), (), (), (), ())
    await delete_explicit(session, project, rows, only=FACE_ENTRIES)
    await session.execute(delete(Face).where(Face.project_id == project, Face.face_key == face_key))
    return True
