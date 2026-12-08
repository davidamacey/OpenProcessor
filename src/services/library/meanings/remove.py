"""Taking a wrong match away: "not this" on one photo of one thing.

One ``member_removed`` claim on the meaning entity, written by ``human.run_gallery_one`` as the operation
``keyword_tag`` (undo withdraws the claim). A human removal beats the build's machine edge, so every
re-run leaves it removed. A photo that is not a stored match answers 404 and writes nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos import meaning_reads as reads
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import member_removed
from src.domain.wire_ids import to_uuid, to_wire
from src.schemas.curation.library_organise import LibraryOpResponse
from src.services.library.meanings.browse import not_found
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

OPERATION = 'keyword_tag'


async def remove_match(project: uuid.UUID, meaning_id: str, image_id: str) -> LibraryOpResponse:
    """Take ``image_id`` out of the thing ``meaning_id``; answers the operation to undo.

    Raises:
        RequestRejectedError: no such thing or photo, or the photo is not a match of it (404).
    """
    async with async_session_factory()() as session, project_tx(session, project):
        try:
            meaning = await reads.meaning_row(session, project, meaning_id)
            photos = await photo_keys_by_image_id(session, project, [image_id])
        except ValueError as exc:
            raise not_found(meaning_id) from exc
        wire = to_wire(to_uuid(image_id))
        if meaning is None or wire not in photos:
            raise rejection(404, 'not_found', f'no thing {meaning_id} with photo {image_id}')
        photo_key = photos[wire]
        entity_key = meaning.entity_key

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        held = await reads.members_among(session, entity_key, [photo_key])

        def build(_seen: human.GallerySeen) -> list[ClaimDraft]:
            if photo_key not in held:
                return []
            return [member_removed(entity_key, photo_key=photo_key, photo_id=wire, op_id=op_id)]

        return build

    done = await human.run_gallery_one(
        project,
        kind=OPERATION,
        params={'meaning': meaning_id, 'photo': wire},
        subjects=human.GallerySubjects(photo_keys=(photo_key,), entity_keys=(entity_key,)),
        build_for=make,
    )
    if done.op_id is None:
        raise rejection(404, 'not_found', f'photo {image_id} is not a match of thing {meaning_id}')
    return LibraryOpResponse(
        dry_run=False, n_photos=1, changes={'removed': 1}, op_id=str(done.op_id), job_id=None
    )
