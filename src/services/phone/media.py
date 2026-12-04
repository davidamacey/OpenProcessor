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
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.config_common import error_body
from src.services.curation.image_serving import find_photo
from src.services.library import query
from src.services.phone import view
from src.services.sharing import views as share_views
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.sharing.guard import ShareScope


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


async def require_shared(scope: ShareScope, image_id: str) -> None:
    """Return when the photo is in the shared album and shared now (chapter 15's ``where_shared`` under the
    share's rules), asked on every request like :func:`require_in_view`.

    Raises:
        RequestRejectedError: 404 ``share_not_found`` for an id that is no photo id, 410 ``photo_withheld``
            for a photo the owner's rules, archive, trash or block rule, or an unshare, keep from this
            share.
    """
    try:
        to_uuid(image_id)
    except WireIdError:
        raise not_found('malformed_image_id') from None
    try:
        await share_views.photo_key_of(scope, image_id)
    except RequestRejectedError:
        raise withheld() from None
