"""The one gate every phone media read passes before any byte is sent (chapter 16 INTERFACE section 6).

A photo is served to a phone only inside the person's view: :func:`~src.services.phone.view.phone_view_keys`,
the same rule the feed applies, is asked on every request and nothing is remembered between requests, so a
rule added after the phone fetched a photo makes the next request ``410 photo_withheld`` with no body of the
photo. A photo that is not there is a 404, as on every library route. The senders themselves (the derived
thumbnail and preview, the kept original, the bundle's member files) are the library's own: the routes call
them after this gate and nothing here sends a byte.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.session import project_tx
from src.domain import phone_words as words
from src.schemas.curation.config_common import error_body
from src.services.curation.image_serving import find_photo
from src.services.library import query
from src.services.phone import view


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def withheld() -> RequestRejectedError:
    """The 410 for a photo outside the phone's view."""
    return RequestRejectedError(
        410, error_body('photo_withheld', words.REFUSAL_WORDS['photo_withheld'])
    )


async def require_in_view(session: AsyncSession, project: uuid.UUID, image_id: str) -> None:
    """Return when the photo is in the phone's view.

    Raises:
        RequestRejectedError: 404 for an id the library does not hold, 410 ``photo_withheld`` for a photo a
            rule, the trash, the hidden state or the lock keeps from phones.
    """
    found = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        scope = await query.library_scope(session, project, positions=False)
        visible = await view.phone_view_keys(session, scope, [found.photo_key])
    if found.photo_key not in visible:
        raise withheld()
