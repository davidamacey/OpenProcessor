"""The reads and the one write behind the face regions of files (``library_face_regions``) and their export.

Every function takes a session inside ``project_tx`` and never commits. Every statement filters its
own table by ``project_id`` and pages or selects by keys: no ``OFFSET``, no statement per photo.

Statements, with the index each uses (the plan test is ``test_face_regions_plans`` in
``tests/db/test_library9_plans.py``, run as the application role):

* ``F1`` :data:`PHOTOS_PAGE` the next photos above a mark with their face ledger state:
  ``photos_pkey`` in key order, ``analysis_ledger_pkey`` per photo;
* ``F2`` :data:`FACES` the faces of a page of photos: ``ix_faces_photo_key``;
* ``F3`` :data:`PEOPLE_BY_NAME` the live people of a page's names: ``ix_entity_state_list``
  (``project_id``, ``kind``) filtered by ``name_key``;
* ``F4`` :data:`NAMED_PHOTOS` the next photos with a confirmed named face (the export's walk):
  ``ix_faces_photo_key`` then ``face_state_pkey``;
* ``F5`` :data:`NAMED_FACES` the confirmed named faces of a chunk of photos: ``ix_faces_photo_key``,
  ``face_state_pkey``, ``entity_state_pkey``;
* ``F6`` :data:`SIZES` the displayed size and orientation of a chunk of photos: ``photos_pkey``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, String, bindparam, text

from src.db.repos.results import ResultWrite, upsert_results


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PHOTOS_PAGE = text(
    """SELECT p.photo_key, p.image_id, p.storage_key, p.width, p.height, p.frame,
       coalesce(l.state, 'pending') AS ledger
FROM photos p
LEFT JOIN analysis_ledger l ON l.photo_key = p.photo_key AND l.kind = 'face_detector'
WHERE p.project_id = :project AND p.media_kind = 'photo' AND p.photo_key > :after
ORDER BY p.photo_key LIMIT :limit"""
)
FACES = text(
    """SELECT f.photo_key, f.face_key, f.face_id, f.bbox, fs.person_state, fs.person_entity_key
FROM faces f LEFT JOIN face_state fs ON fs.face_key = f.face_key
WHERE f.project_id = :project AND f.photo_key = ANY(:keys)
ORDER BY f.photo_key, f.face_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
PEOPLE_BY_NAME = text(
    """SELECT es.name_key, es.entity_key, e.entity_id
FROM entity_state es JOIN entities e ON e.entity_key = es.entity_key
WHERE es.project_id = :project AND es.kind = 'person' AND es.name_key = ANY(:names)
  AND es.merged_into IS NULL AND NOT es.hidden
ORDER BY es.name_key, es.member_count DESC, es.entity_key"""
).bindparams(bindparam('names', type_=ARRAY(String())))
NAMED_PHOTOS = text(
    """SELECT DISTINCT f.photo_key
FROM faces f
JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = 'confirmed'
JOIN entity_state es ON es.entity_key = fs.person_entity_key AND es.name IS NOT NULL
WHERE f.project_id = :project AND f.photo_key > :after
ORDER BY f.photo_key LIMIT :limit"""
)
NAMED_FACES = text(
    """SELECT f.photo_key, f.bbox, es.name
FROM faces f
JOIN face_state fs ON fs.face_key = f.face_key AND fs.person_state = 'confirmed'
JOIN entity_state es ON es.entity_key = fs.person_entity_key AND es.name IS NOT NULL
WHERE f.project_id = :project AND f.photo_key = ANY(:keys)
ORDER BY f.photo_key, f.face_key"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))
SIZES = text(
    """SELECT photo_key, width, height, frame FROM photos
WHERE project_id = :project AND photo_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=ARRAY(BigInteger())))


@dataclass(frozen=True)
class PhotoRow:
    """A photo of the import's walk: where its file is, its displayed size and the orientation the
    engine applied, and whether the face detector has answered for it (``ledger``)."""

    photo_key: int
    image_id: uuid.UUID
    storage_key: str
    width: int
    height: int
    frame: int
    ledger: str


@dataclass(frozen=True)
class FaceRow:
    """A detected or imported face and what the library decided about it."""

    photo_key: int
    face_key: int
    face_id: uuid.UUID
    bbox: tuple[float, float, float, float]
    person_state: str | None
    person_entity_key: int | None


@dataclass(frozen=True)
class PersonRef:
    """A live person found by its name key."""

    entity_key: int
    entity_id: uuid.UUID


async def photos_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[PhotoRow]:
    """``F1``: the next ``limit`` photos above ``after``, in key order."""
    rows = await session.execute(PHOTOS_PAGE, {'project': project, 'after': after, 'limit': limit})
    return [PhotoRow(*r) for r in rows]


async def faces_of(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, list[FaceRow]]:
    """``F2``: the faces of the photos, by photo key, with their decision state."""
    found: dict[int, list[FaceRow]] = {}
    if not photo_keys:
        return found
    rows = await session.execute(FACES, {'project': project, 'keys': sorted(set(photo_keys))})
    for r in rows:
        found.setdefault(r.photo_key, []).append(
            FaceRow(
                r.photo_key,
                r.face_key,
                r.face_id,
                tuple(r.bbox),
                r.person_state,
                r.person_entity_key,
            )
        )
    return found


async def people_by_name(
    session: AsyncSession, project: uuid.UUID, name_keys: Sequence[str]
) -> dict[str, PersonRef]:
    """``F3``: the live person of each name key (the one with most photos when two share a name)."""
    found: dict[str, PersonRef] = {}
    if not name_keys:
        return found
    rows = await session.execute(
        PEOPLE_BY_NAME, {'project': project, 'names': sorted(set(name_keys))}
    )
    for r in rows:
        found.setdefault(r.name_key, PersonRef(r.entity_key, r.entity_id))
    return found


async def insert_faces(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[dict[str, object]]
) -> int:
    """The face rows a file named, by their deterministic ``face_id`` (``uq_faces_face_id``): a row
    that exists is left as it is. Each row has no landmarks and no score (``ck_faces_detection_pair``)."""
    return await upsert_results(session, project, [ResultWrite('faces', list(rows))])


async def named_photo_keys(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int
) -> list[int]:
    """``F4``: the next photos above ``after`` that hold a confirmed face with a named person."""
    rows = await session.execute(NAMED_PHOTOS, {'project': project, 'after': after, 'limit': limit})
    return [r.photo_key for r in rows]


async def named_faces(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, list[tuple[str, tuple[float, ...]]]]:
    """``F5``: per photo, ``(name, bbox)`` of each confirmed face whose person has a name."""
    found: dict[int, list[tuple[str, tuple[float, ...]]]] = {}
    if not photo_keys:
        return found
    rows = await session.execute(NAMED_FACES, {'project': project, 'keys': sorted(set(photo_keys))})
    for r in rows:
        found.setdefault(r.photo_key, []).append((r.name, tuple(r.bbox)))
    return found


async def photo_sizes(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, tuple[int, int, int]]:
    """``F6``: ``(width, height, frame)`` of each photo, the displayed size and the orientation."""
    if not photo_keys:
        return {}
    rows = await session.execute(SIZES, {'project': project, 'keys': sorted(set(photo_keys))})
    return {r.photo_key: (r.width, r.height, r.frame) for r in rows}
