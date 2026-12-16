"""Faces by key: lock, look up by wire id, and what a face claim names.

Every function takes a session inside ``project_tx`` and never commits. The lock is rank 7 of the
lock order (15a section 7), the last one: after the entities and the photos.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import delete, select

from src.db.models.items import Face
from src.db.repos.upserts import any_of
from src.domain.fold_gallery_state import FaceRef
from src.domain.wire_ids import to_uuid, to_wire


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


async def lock_faces(session: AsyncSession, face_keys: Iterable[int]) -> list[int]:
    """``FOR NO KEY UPDATE`` on the faces, in key order (rank 7); the keys still there.

    SQLAlchemy's ``with_for_update(key_share=True)`` without ``read`` renders ``FOR NO KEY
    UPDATE``, which conflicts with itself: a person's act and a machine writer on one face run
    one after the other."""
    wanted = sorted(set(face_keys))
    if not wanted:
        return []
    rows = await session.execute(
        select(Face.face_key)
        .where(any_of(Face.face_key, wanted))
        .order_by(Face.face_key)
        .with_for_update(key_share=True)
    )
    return [r.face_key for r in rows]


async def face_keys_by_id(
    session: AsyncSession, project: uuid.UUID, face_ids: Sequence[str]
) -> dict[str, int]:
    """The key of each face wire id of the project (``uq_faces_face_id``); an unknown id is absent."""
    wanted = sorted({to_uuid(f) for f in face_ids})
    if not wanted:
        return {}
    rows = await session.execute(
        select(Face.face_id, Face.face_key).where(
            Face.project_id == project, any_of(Face.face_id, wanted)
        )
    )
    return {to_wire(r.face_id): r.face_key for r in rows}


async def face_refs(session: AsyncSession, face_keys: Iterable[int]) -> dict[int, FaceRef]:
    """The wire id and photo of each face that exists (the primary key)."""
    wanted = sorted(set(face_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(Face.face_key, Face.face_id, Face.photo_key).where(any_of(Face.face_key, wanted))
    )
    return {r.face_key: FaceRef(to_wire(r.face_id), r.photo_key) for r in rows}


async def delete_faces_of_photos(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> None:
    """Delete every face of the given photos (``ix_faces_photo_key``), for a project whose faces carry no person,
    vector or claim: a workspace's, which a refreshed photo writes again. The faces are held first, in key order
    (:func:`lock_faces`, rank 7), as the purge and :func:`~src.db.repos.photo_refresh.delete_faces` hold them."""
    if not photo_keys:
        return
    keys = await session.scalars(
        select(Face.face_key).where(
            Face.project_id == project, any_of(Face.photo_key, sorted(set(photo_keys)))
        )
    )
    held = await lock_faces(session, keys)
    if held:
        await session.execute(
            delete(Face).where(Face.project_id == project, any_of(Face.face_key, held))
        )
