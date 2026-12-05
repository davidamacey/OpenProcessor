"""A person's faces, the faces waiting for a yes or a no, and the crop of one face.

``list_person_faces`` serves the faces ``face_state`` gives the person (``assigned``, ``confirmed``, or
one state asked for); ``list_suggestions`` serves the review band, the faces the grouping thinks may be
the person, closest first. The crop is the engine's derived file of the face's stored box, written once
under a key of the box and size (:func:`face_cut`); the face thumbnail job
(:mod:`src.services.library.people.face_thumbs`) writes the crops of the faces the screens show, and a face it has
not reached is cut on its first request.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING, Any

from src.config.project_context import project_api_base
from src.db.repos import library_people_reads as reads
from src.db.session import project_tx
from src.domain.derived_keys import cache_key
from src.domain.list_totals import Total
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_people import FaceCard, Faces, FacesQuery
from src.services.curation.derived_files import CropCut, crop_store_key
from src.services.curation.image_facts import face_thumbnail_url
from src.services.curation.list_cursor import cursor_carry, decode_cursor_state, split_rows
from src.services.library.exclusion_filters import people_filter
from src.services.library.people.listing import require_person
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.keyset import SortSpec
    from src.services.curation.derived_files import DerivedPhoto

FACE_CROP_PAD = 0.25
"""The margin a face crop keeps around the detector's box, a fraction of the box (head and hair)."""
FACE_THUMBNAIL_SIDE = 160
"""The long side of a face tile: the default ``size`` of the thumbnail route, the one size the face
thumbnail job writes and the tiles ask for."""


def face_cut(box: Sequence[float], size: int = FACE_THUMBNAIL_SIDE) -> CropCut:
    """The crop of a face's box at ``size`` pixels with the face margin: the one cut the thumbnail
    route, the face thumbnail job and the stored-thumbnail reads all name, so they share a store key."""
    return CropCut(
        (float(box[0]), float(box[1]), float(box[2]), float(box[3])), FACE_CROP_PAD, 0, size
    )


def _card(row: Mapping[str, Any]) -> FaceCard:
    return FaceCard(
        face_id=to_wire(row['face_id']),
        image_id=to_wire(row['image_id']),
        thumbnail_url=face_thumbnail_url(
            project_api_base(),
            to_wire(row['face_id']),
            cache_key(row['content_sha256'], row['imohash']),
        ),
        score=None if row['score'] is None else float(row['score']),
        state=row['state'],
        quality=None if row['quality'] is None else float(row['quality']),
    )


def _carried(cursor: str | None, sort_id: str) -> Total | None:
    carry = None if cursor is None else cursor_carry(cursor, sort_id=sort_id)
    if carry is None:
        return None
    return Total(int(carry['total']), bool(carry['total_capped']), bool(carry['total_unknown']))


async def _page(
    session: AsyncSession,
    project: uuid.UUID,
    person_id: str,
    sort: SortSpec,
    states: tuple[str, ...],
    q: FacesQuery,
) -> Faces:
    after = None if q.cursor is None else decode_cursor_state(q.cursor, sort).after
    async with project_tx(session, project):
        person = await require_person(session, project, person_id)
        view = await people_filter(session, project)
        total = _carried(q.cursor, sort.sort_id)
        if total is None:
            total = await reads.faces_total(
                session, project, person.entity_key, states, view.where, view.params
            )
        rows = await reads.faces_page(
            session,
            project,
            person.entity_key,
            sort,
            states=states,
            after=after,
            limit=q.limit + 1,
            view=view.where,
            view_params=view.params,
        )
    page, next_cursor = split_rows(rows, sort, q.limit, total.as_wire())
    return Faces(faces=[_card(r) for r in page], next_cursor=next_cursor, **total.as_wire())


async def list_person_faces(
    session: AsyncSession, project: uuid.UUID, person_id: str, q: FacesQuery
) -> Faces:
    """One page of the person's faces by face key; ``q.state`` narrows to one state (``suggested``
    faces are the review band's, asked for by state or through :func:`list_suggestions`).

    Raises:
        CursorError: a cursor of another list (400).
    """
    states = reads.OWNING if q.state is None else (q.state,)
    return await _page(session, project, person_id, reads.FACE_SORT, states, q)


async def list_suggestions(
    session: AsyncSession, project: uuid.UUID, person_id: str, q: FacesQuery
) -> Faces:
    """One page of the faces the grouping suggests for the person, highest score first."""
    return await _page(session, project, person_id, reads.SUGGESTION_SORT, reads.SUGGESTED, q)


def face_uuid(face_id: str) -> uuid.UUID:
    """The key form of a face's wire id (``ValueError`` for anything else)."""
    return uuid.UUID(face_id)


async def face_crop(
    session: AsyncSession, project: uuid.UUID, face_id: uuid.UUID
) -> tuple[reads.FaceForCrop, str]:
    """The stored box of a face and the wire id of its photo; 404 for a face the project lacks.
    The caller closes its session before it asks the engine for the crop."""
    async with project_tx(session, project):
        found = await reads.face_for_crop(session, project, face_id)
    if found is None:
        raise rejection(404, 'not_found', f'no face {to_wire(face_id)} in this library')
    return found, to_wire(found.image_id)


def face_source(photo: DerivedPhoto, found: reads.FaceForCrop) -> DerivedPhoto:
    """The picture a face is cut from: the photo itself, or for a video's face the kept still of the frame it was
    found in (the box is relative to that frame; a video's poster is another frame). The crop is filed under the
    video's own id. A video face whose still was not kept is a 404, never a cut of the poster."""
    if photo.media_kind != 'video':
        return photo
    if found.still_key is None:
        raise rejection(404, 'not_found', 'the frame this face was found in is not kept')
    return dataclasses.replace(
        photo,
        image_path=found.still_key,
        storage_key=found.still_key,
        content=None,
        media_kind='photo',
    )


async def crop_key(photo: DerivedPhoto, found: reads.FaceForCrop, size: int) -> str:
    """The store key of the face's crop at ``size`` pixels on the long side, with the face margin."""
    return await crop_store_key(photo, found.bbox, pad=FACE_CROP_PAD, max_side=size)
