"""The reads the stored ``/persons`` routes need on top of the library's people reads
(:mod:`src.db.repos.library_people_reads`). Every function takes a session inside ``project_tx``
and names the index it uses (checked by ``tests/db/test_core_people_plans.py``):

- faces per person: the partial ``ix_face_state_person_entity_key`` over the persons of one page;
- one person's faces: the same index, then ``faces`` by primary key; the page is bounded by ``limit``;
- under an exclusion rule both test each face's photo by primary key (``faces``, ``photo_state``);
- the box and photo of the cover faces of a page: ``uq_faces_face_id`` over the ids;
- persons with a photo: ``ix_entity_state_list`` (``project_id``, ``kind``, ``member_count``);
- the last finished grouping job: ``ix_jobs_project_recent``, one probe per kind.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, Text, Uuid, bindparam, text

from src.db.repos.library_people_reads import on_kept_photo
from src.db.repos.person_faces import OWNING


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy import TextClause
    from sqlalchemy.ext.asyncio import AsyncSession

_STATES = bindparam('states', type_=ARRAY(Text()))


def face_counts_statement(view: Sequence[str] = ()) -> TextClause:
    """The owned faces of each person of a page, only those on a photo ``view`` keeps."""
    return text(
        'SELECT fs.person_entity_key, count(*) AS n FROM face_state fs '  # nosec B608  constant fragments; values are bound
        'WHERE fs.project_id = :p AND fs.person_entity_key = ANY(:ks) '
        f'AND fs.person_state = ANY(:states){on_kept_photo(view)} GROUP BY fs.person_entity_key'
    ).bindparams(_STATES, bindparam('ks', type_=ARRAY(BigInteger())))


def person_faces_statement(view: Sequence[str] = ()) -> TextClause:
    """Up to ``:limit`` of one person's owned faces by face key, only those on a photo ``view``
    keeps."""
    return text(
        'SELECT f.face_id, f.bbox, f.det_score, f.quality, f.photo_key FROM face_state fs '  # nosec B608  constant fragments; values are bound
        'JOIN faces f ON f.face_key = fs.face_key '
        'WHERE fs.project_id = :p AND fs.person_entity_key = :k AND fs.person_state = ANY(:states)'
        f'{on_kept_photo(view)} ORDER BY fs.face_key LIMIT :limit'
    ).bindparams(_STATES)


_FACE_COUNTS = face_counts_statement()
_PERSON_FACES = person_faces_statement()
_FACES_BY_ID = text(
    'SELECT face_id, bbox, photo_key FROM faces WHERE project_id = :p AND face_id = ANY(:ids)'
).bindparams(bindparam('ids', type_=ARRAY(Uuid())))
_PERSONS_WITH_PHOTOS = text(
    "SELECT count(*) FROM entity_state e WHERE e.project_id = :p AND e.kind = 'person' "
    'AND e.merged_into IS NULL AND e.member_count > 0 AND e.entity_key <> ALL(:hidden)'
).bindparams(bindparam('hidden', type_=ARRAY(BigInteger())))
_LAST_GROUPING = text(
    """SELECT id, finished_at FROM (
  (SELECT id, finished_at FROM jobs WHERE project_id = :p AND kind = :group_kind
   AND status = 'completed' ORDER BY created_at DESC LIMIT 1)
  UNION ALL
  (SELECT id, finished_at FROM jobs WHERE project_id = :p AND kind = :assign_kind
   AND status = 'completed' ORDER BY created_at DESC LIMIT 1)
) t ORDER BY finished_at DESC LIMIT 1"""
)


@dataclass(frozen=True)
class PersonFaceRow:
    face_id: uuid.UUID
    bbox: tuple[float, float, float, float]
    det_score: float | None
    quality: float | None
    photo_key: int


@dataclass(frozen=True)
class FaceBox:
    """A face's stored box and the photo it is on."""

    face_id: uuid.UUID
    bbox: tuple[float, float, float, float]
    photo_key: int


async def face_counts_of_persons(
    session: AsyncSession,
    project: uuid.UUID,
    person_keys: Sequence[int],
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> dict[int, int]:
    """The faces each person owns (``assigned`` or ``confirmed``) on the photos ``view`` keeps
    (conjuncts over ``photo_state s``; all photos while empty), by set; a person with none is absent
    from the answer."""
    if not person_keys:
        return {}
    rows = await session.execute(
        face_counts_statement(view),
        {
            **(view_params or {}),
            'p': project,
            'ks': sorted(set(person_keys)),
            'states': list(OWNING),
        },
    )
    return {r.person_entity_key: int(r.n) for r in rows}


def person_face_row(r: Any) -> PersonFaceRow:
    """One row of ``person_faces_statement``; a face with no detection score (a person's own box)
    keeps ``None``."""
    x1, y1, x2, y2 = (float(v) for v in r.bbox)
    return PersonFaceRow(
        r.face_id,
        (x1, y1, x2, y2),
        None if r.det_score is None else float(r.det_score),
        None if r.quality is None else float(r.quality),
        r.photo_key,
    )


async def faces_of_person_page(
    session: AsyncSession,
    project: uuid.UUID,
    person_key: int,
    limit: int,
    view: Sequence[str] = (),
    view_params: Mapping[str, Any] | None = None,
) -> list[PersonFaceRow]:
    """Up to ``limit`` of the faces the person owns on the photos ``view`` keeps, by face key, each
    with the photo it is on."""
    rows = await session.execute(
        person_faces_statement(view),
        {
            **(view_params or {}),
            'p': project,
            'k': person_key,
            'states': list(OWNING),
            'limit': limit,
        },
    )
    return [person_face_row(r) for r in rows]


async def faces_by_ids(
    session: AsyncSession, project: uuid.UUID, face_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, FaceBox]:
    """The box and photo of each face among ``face_ids`` (``uq_faces_face_id``), by set."""
    if not face_ids:
        return {}
    rows = await session.execute(_FACES_BY_ID, {'p': project, 'ids': sorted(set(face_ids))})
    out: dict[uuid.UUID, FaceBox] = {}
    for r in rows:
        x1, y1, x2, y2 = (float(v) for v in r.bbox)
        out[r.face_id] = FaceBox(r.face_id, (x1, y1, x2, y2), int(r.photo_key))
    return out


async def persons_with_photos(
    session: AsyncSession, project: uuid.UUID, hidden: Sequence[int] = ()
) -> int:
    """The persons that hold at least one photo, without the ``hidden`` ones (the persons a hide
    rule names, at most one per rule): an index range read over the persons of the project, which
    are thousands, not millions."""
    return int(
        (
            await session.execute(_PERSONS_WITH_PHOTOS, {'p': project, 'hidden': list(hidden)})
        ).scalar_one()
    )


async def last_grouping_job(
    session: AsyncSession, project: uuid.UUID, group_kind: str, assign_kind: str
) -> tuple[uuid.UUID, dt.datetime] | None:
    """The id and finish time of the latest completed job of either grouping kind, or ``None``."""
    row: Any = (
        await session.execute(
            _LAST_GROUPING, {'p': project, 'group_kind': group_kind, 'assign_kind': assign_kind}
        )
    ).first()
    return None if row is None else (row.id, row.finished_at)
