"""The faces a person's act names: ids, or a whole list ("Select all 4,200").

A bulk act on a person's faces names its faces by id (:func:`faces_of`) or by the list the person sees
(:func:`choose`): the person's faces in a state, or its review band, less the faces turned off. The
server reads such a list itself, on the photos the library's view leaves in (a locked or hidden photo's
face is never in it), at most :data:`MAX_FACES`; a longer list is refused with a sentence rather than cut,
so an act never changes fewer faces than the person was told. ``expected_count`` is the count the person
saw in the dry run: a list that changed since is 409 ``confirm_mismatch``, the same check a forget makes.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_people_reads as reads, person_faces, video_face_tracks
from src.db.repos.faces import face_keys_by_id, face_refs
from src.db.session import async_session_factory, project_tx
from src.schemas.curation.library_organise import MAX_SELECTION_IDS
from src.services.library.exclusion_filters import people_filter
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_people import FaceBatch, FaceSelect

MAX_FACES = MAX_SELECTION_IDS
"""The most faces one act changes: one transaction, one operation, one undo."""


@dataclass(frozen=True)
class Chosen:
    keys: list[int]
    """The faces' keys; a video face is its track's exemplar."""
    n_photos: int
    """The photos holding them."""
    owners: dict[int, tuple[int | None, str]]
    """Each face's person and state now."""


async def _describe(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], *, video: bool
) -> Chosen:
    refs = await face_refs(session, keys)
    # a yes or a no on a video face is one on its track: the exemplar is the face the people see
    exemplars = await video_face_tracks.exemplars_of(session, list(keys)) if video else {}
    wanted = sorted({exemplars.get(k, k) for k in keys})
    owners = await person_faces.people_of_faces(session, project, wanted)
    return Chosen(wanted, len({r.photo_key for r in refs.values()}), owners)


async def faces_of(project: uuid.UUID, face_ids: Sequence[str]) -> Chosen:
    """The faces the ids name (404 for one this library lacks)."""
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await face_keys_by_id(session, project, face_ids)
            chosen = await _describe(session, project, list(keys.values()), video=True)
    except ValueError:
        raise rejection(404, 'not_found', 'a face id is not an id') from None
    unknown = sorted({str(uuid.UUID(f)) for f in face_ids} - {str(uuid.UUID(k)) for k in keys})
    if unknown:
        raise rejection(404, 'not_found', f'no face {unknown[0]} in this library')
    return chosen


def _states(select: FaceSelect) -> tuple[str, ...]:
    if select.source == 'suggestions':
        return reads.SUGGESTED
    return person_faces.OWNING if select.state is None else (select.state,)


async def _listed(project: uuid.UUID, person_key: int, select: FaceSelect) -> Chosen:
    try:
        async with async_session_factory()() as session, project_tx(session, project):
            turned_off = await face_keys_by_id(session, project, select.except_face_ids)
            view = await people_filter(session, project)
            keys = await reads.face_keys(
                session,
                project,
                person_key,
                _states(select),
                limit=MAX_FACES + len(turned_off) + 1,
                view=view.where,
                view_params=view.params,
            )
            kept = [k for k in keys if k not in set(turned_off.values())]
            if len(kept) > MAX_FACES:
                raise rejection(
                    422,
                    'validation_failed',
                    f'More than {MAX_FACES:,} faces: choose fewer, or act on part of the list first.',
                )
            return await _describe(session, project, kept, video=False)
    except ValueError:
        raise rejection(404, 'not_found', 'a face id is not an id') from None


async def choose(project: uuid.UUID, person_key: int, batch: FaceBatch) -> Chosen:
    """The faces of ``batch``: its ids, or the list it names read now. A list whose count is not the
    ``expected_count`` the person saw is 409 ``confirm_mismatch`` (a dry run is never refused for it).

    Raises:
        RequestRejectedError: 404 unknown face, 409 ``confirm_mismatch``, 422 for a list over
            :data:`MAX_FACES`.
    """
    if batch.select is None:
        return await faces_of(project, batch.face_ids or [])
    chosen = await _listed(project, person_key, batch.select)
    if not batch.dry_run and len(chosen.keys) != batch.expected_count:
        raise rejection(
            409,
            'confirm_mismatch',
            f'The list changed: {len(chosen.keys):,} faces now, {batch.expected_count:,} when you looked.',
        )
    return chosen
