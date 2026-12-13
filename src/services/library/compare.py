"""``GET {L}/compare``: what a compare view of two to four photos is served (plan 17 section 5).

The photos are read together: the photos by their public ids (the one read the file routes make), their folded state
and signals, their faces and main detections, and the in-app redaction boxes. A photo in the locked folder follows the
file routes' locked rule (:func:`~src.services.curation.image_serving.may_read`): a shut folder answers the absent
shape, the same 404 as an id the library does not hold. A video is refused: a compare is of pictures.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.db.repos import library_compare_reads as reads, photo_reads
from src.domain.compare_facts import compare_facts
from src.domain.derived_keys import cache_key_of_hex
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.library_compare import CompareMember, CompareResponse
from src.services.curation.image_serving import may_read
from src.services.library.viewer_facts import faces_are_shown, focus_of, levels_of
from src.services.library.viewer_quality import quality_of, wire_facts
from src.services.privacy.redact_boxes import redact_for_photos, surface_styles
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

MIN_PHOTOS: Final = 2
MAX_PHOTOS: Final = 4


def _absent(image_id: str) -> Exception:
    return rejection(404, 'image_not_found', f'image not found: {image_id}')


async def read_compare(
    session: AsyncSession, project: uuid.UUID, image_ids: Sequence[str]
) -> CompareResponse:
    """The members for ``image_ids`` in the order asked (inside the caller's ``project_tx``).

    Raises:
        RequestRejectedError: 422 for fewer than two, more than four, or repeated ids, or a video; 404
            ``image_not_found`` for an id the library does not hold or a locked photo the session may not read.
    """
    if not MIN_PHOTOS <= len(image_ids) <= MAX_PHOTOS or len(set(image_ids)) != len(image_ids):
        raise rejection(
            422,
            'validation_failed',
            f'Compare {MIN_PHOTOS} to {MAX_PHOTOS} different photos.',
        )
    try:
        wanted = [to_uuid(i) for i in image_ids]
    except WireIdError as exc:
        raise _absent(image_ids[0]) from exc
    found = await photo_reads.photo_sources(session, project, wanted)
    photos = []
    for image_id, public_id in zip(image_ids, wanted, strict=True):
        photo = found.get(public_id)
        if photo is None or not await may_read(photo):
            raise _absent(image_id)
        if photo.media_kind != 'photo':
            raise rejection(422, 'validation_failed', 'Only photos can be compared, not videos.')
        photos.append(photo)
    keys = [p.photo_key for p in photos]
    states = await reads.compare_states(session, project, keys)
    styles = await surface_styles(session, project)
    shown = await faces_are_shown(session, project, styles)
    focus = await focus_of(session, project, keys, faces_shown=shown)
    quality = await quality_of(session, project, keys, faces_shown=shown)
    redaction = await redact_for_photos(session, project, keys, styles)
    prefix = project_api_base()
    members = []
    for photo in photos:
        state = states.get(photo.photo_key)
        looked = focus[photo.photo_key]
        cache = cache_key_of_hex(photo.content_sha256, photo.imohash)
        members.append(
            CompareMember(
                image_id=photo.image_id,
                width=photo.width,
                height=photo.height,
                levels=levels_of(prefix, photo.image_id, cache, photo.width, photo.height),
                focus=looked.targets,
                taken=None
                if state is None or state.taken_local is None
                else state.taken_local.isoformat(),
                facts=wire_facts(
                    compare_facts(
                        None if state is None else state.sharpness,
                        None if state is None else state.exposure,
                        looked.face_sharpness,
                        quality[photo.photo_key].smiles,
                        quality[photo.photo_key].cause,
                    )
                ),
                redact=list(redaction[photo.photo_key].boxes),
                redact_pending=redaction[photo.photo_key].pending,
            )
        )
    return CompareResponse(members=members)
