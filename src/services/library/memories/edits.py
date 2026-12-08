"""A person's edits of a memory: its title, subtitle and state, and taking photos out of it.

Every edit is a claim over the generator's base, so a rebuild keeps it and the library's undo takes it
back: a title is an ``entity_named`` claim, a subtitle an ``entity_described`` claim, a save or dismissal
a ``memory_state_set`` claim (all in one ``memory_edit`` operation, checked against the memory's
``expected_revision`` under its lock), a removal one ``member_removed`` claim per photo that is in the
memory (one ``memory_photos_remove`` operation; a photo that is not in it writes nothing), adding one a
``member_added`` claim per photo that is not in it (``memory_photos_add``, the mirror image: a photo already
in it writes nothing, a photo taken out earlier comes back because the newest claim decides). A photo a person
added is read by the second rule of ``eligibility.py``, not the generator's.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import library_memory_views as views
from src.db.repos.entities import lock_entities
from src.db.repos.photo_reads import pin_image_ids
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import (
    entity_described,
    entity_named,
    member_added,
    member_removed,
)
from src.domain.claim_builders_library_advanced import memory_state_set
from src.domain.wire_ids import WireIdError, parse_dashed
from src.services.library import notes
from src.services.library.memories.detail import get_memory, not_found
from src.services.library.memories.served_row import served_row
from src.services.library.metadata.edits import paged_builder_for
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft
    from src.schemas.curation.library_create import Memory, MemoryPatch, MemoryPhotosRemoveRequest
    from src.schemas.curation.library_today import MemoryPhotosAddRequest

EDIT = 'memory_edit'
REMOVE = 'memory_photos_remove'
ADD = 'memory_photos_add'


def _not_found(memory_id: str) -> Exception:
    return rejection(404, 'not_found', f'no memory {memory_id} in this library')


async def _memory(session: AsyncSession, project: uuid.UUID, memory_id: str) -> views.MemoryRow:
    """The memory by its id (``session`` not inside ``project_tx``): 404 for one the library does not serve."""
    wanted = parse_dashed(memory_id)
    found = None if wanted is None else await served_row(session, project, wanted)
    if found is None:
        raise _not_found(memory_id)
    return found


async def patch_memory(project: uuid.UUID, memory_id: str, body: MemoryPatch) -> Memory:
    """Rename, describe, save or dismiss a memory, as one operation ``memory_edit``.

    Raises:
        RequestRejectedError: 404 ``not_found``; 422 for a title that is only blanks.
        RevisionConflictError: ``expected_revision`` is not the memory's (409).
    """
    title = None if body.title is None else ' '.join(body.title.split())
    if title is not None and not title:
        raise rejection(422, 'validation_failed', 'a memory needs a title')
    async with async_session_factory()() as session:
        row = await _memory(session, project, memory_id)
    key = row.entity_key
    asked = body.model_dump(exclude={'expected_revision', 'note'}, exclude_none=True)
    note_asked = 'note' in body.model_fields_set

    async def make(_session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        def build(_seen: human.GallerySeen) -> list[ClaimDraft]:
            drafts: list[ClaimDraft] = []
            if title is not None:
                drafts.append(entity_named(key, name=title, op_id=op_id))
            if body.subtitle is not None:
                drafts.append(entity_described(key, description=body.subtitle, op_id=op_id))
            if body.state is not None:
                drafts.append(memory_state_set(key, state=body.state, op_id=op_id))
            if note_asked:
                drafts.append(notes.note_claim(key, 'memory', body.note, op_id))
            return drafts

        return build

    done = await human.run_gallery_one(
        project,
        kind=EDIT,
        params={'memory': memory_id, **asked, **(notes.marker(body.note) if note_asked else {})},
        subjects=human.GallerySubjects(entity_keys=(key,)),
        build_for=make,
        expected_revision=body.expected_revision,
    )
    if done.status == 'missing':
        raise _not_found(memory_id)
    async with async_session_factory()() as session:
        return await get_memory(session, project, memory_id)


async def _change_members(
    project: uuid.UUID,
    memory_id: str,
    image_ids: Sequence[str],
    *,
    kind: str,
    in_memory: bool,
    claim: Callable[[int, int, str, str], ClaimDraft],
) -> Memory:
    """One operation ``kind`` over the photos of ``image_ids`` that are (``in_memory``) or are not in the
    memory, one claim each (``claim(memory key, photo key, photo id, op id)``); the others are left alone."""
    async with async_session_factory()() as session:
        row = await _memory(session, project, memory_id)
        async with project_tx(session, project):
            try:
                found = await photo_keys_by_image_id(session, project, image_ids)
            except WireIdError as exc:
                raise rejection(422, 'validation_failed', str(exc)) from exc
            inside = await views.members_among(session, row.entity_key, list(found.values()))
    keys = sorted(k for k in found.values() if (k in inside) == in_memory)
    if keys:

        async def load(session: AsyncSession, page: list[int]) -> dict[int, str]:
            # the memory may have been cleaned since it was read: hold it, or answer 404
            if not await lock_entities(session, [row.entity_key]):
                raise not_found(memory_id)
            return await pin_image_ids(session, page)

        def claims(ids: dict[int, str], page: Sequence[int], op_id: str) -> list[ClaimDraft]:
            return [claim(row.entity_key, k, ids[k], op_id) for k in page if k in ids]

        await human.run_gallery_act(
            project,
            kind=kind,
            params={'memory': memory_id, 'n_photos': len(keys)},
            photo_keys=keys,
            entity_keys=[row.entity_key],
            build_for=paged_builder_for(keys, load, claims),
        )
    async with async_session_factory()() as session:
        return await get_memory(session, project, memory_id)


async def remove_photos(
    project: uuid.UUID, memory_id: str, body: MemoryPhotosRemoveRequest
) -> Memory:
    """Take photos out of a memory, as one operation ``memory_photos_remove``; a photo that is not in the
    memory is left alone.

    Raises:
        RequestRejectedError: 404 ``not_found``; 422 ``validation_failed`` for an id that is not a photo
            id.
    """
    return await _change_members(
        project,
        memory_id,
        body.image_ids,
        kind=REMOVE,
        in_memory=True,
        claim=lambda memory, photo, photo_id, op_id: member_removed(
            memory, photo_key=photo, photo_id=photo_id, op_id=op_id
        ),
    )


async def add_photos(project: uuid.UUID, memory_id: str, body: MemoryPhotosAddRequest) -> Memory:
    """Put photos into a memory, as one operation ``memory_photos_add``; a photo that is already in it is
    left alone. The memory is then read by the second rule for these photos (``eligibility.py``).

    Raises:
        RequestRejectedError: 404 ``not_found``; 422 ``validation_failed`` for an id that is not a photo
            id.
    """
    return await _change_members(
        project,
        memory_id,
        body.image_ids,
        kind=ADD,
        in_memory=False,
        claim=lambda memory, photo, photo_id, op_id: member_added(
            memory, photo_key=photo, photo_id=photo_id, op_id=op_id
        ),
    )
