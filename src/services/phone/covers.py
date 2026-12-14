"""What to draw over the thumbnails of a phone's grid: the cover read (``POST {L}/phone/photos/redaction``).

The sync feed carries no boxes, because a stored box goes stale when a privacy setting or an analysis changes and
the feed resends no row for either. A grid asks here for the photos of its visible cells and gets, for each, what the
photo's detail serves (``redact``, ``redact_pending``), computed from the library's settings and ledger at the time of
the call: one read of the surface's styles and one batched read of boxes for the whole call
(:mod:`src.services.privacy.cover_redaction`).

It fails closed. A photo the library does not hold, one the phone may not see (the phone's view, the rule every phone
read applies), one in the locked folder, and text that is no photo id are answered ``redact_pending``: the phone
covers the picture whole and learns nothing of the photo.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.phone_covers import PhoneCover, PhoneCoverAnswer, PhoneCoverRequest
from src.services.library import query
from src.services.phone.view import phone_view_keys
from src.services.privacy.cover_redaction import NOT_FOUND, covers_by_key, served


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def _wire(image_id: str) -> str | None:
    """The wire form of a photo id, or ``None`` for text that is not one."""
    try:
        return to_wire(to_uuid(image_id))
    except WireIdError:
        return None


async def read(
    session: AsyncSession, project: uuid.UUID, body: PhoneCoverRequest
) -> PhoneCoverAnswer:
    """The cover of each distinct id asked, in the order first asked."""
    asked = list(dict.fromkeys(body.image_ids))
    wires = {i: _wire(i) for i in asked}
    async with project_tx(session, project):
        keys = await photo_keys_by_image_id(session, project, [w for w in wires.values() if w])
        scope = await query.library_scope(session, project, positions=False)
        in_view = await phone_view_keys(session, scope, keys.values())
        found = await covers_by_key(session, project, in_view)
    items = []
    for image_id in asked:
        wire = wires[image_id]
        key = keys.get(wire) if wire else None
        redaction = found[key] if key is not None and key in in_view else NOT_FOUND
        items.append(PhoneCover(image_id=image_id, **served(redaction)))
    return PhoneCoverAnswer(items=items)
