"""Remove every plate reading of a library: the button of Settings, Privacy.

It starts the purge job of text on objects (:mod:`src.services.curation.identity_text_purge`), which removes
the stored readings of a project whose effective mode is ``off``, so plate reading must be off first (the
policy route queues the same job when it is turned off; this is for the readings that remain, for instance
when another text job was running then). The job is started under the request's ``Idempotency-Key``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.db.session import project_tx
from src.schemas.curation.library_photo_identity_text import IdentityTextPurge
from src.services.curation.identity_text_mode import project_mode
from src.services.curation.identity_text_policy import PURGE_KIND
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

REQUESTER: Final = 'library-identity-text-remove'


class StillOnError(ValueError):
    """Plate reading is still on, so removing its text would be read again (409 ``identity_text_still_on``)."""


async def remove_all(session: AsyncSession, project: uuid.UUID) -> IdentityTextPurge:
    """Queue the removal of every stored plate reading of the library.

    Raises:
        StillOnError: the library's effective mode is not ``off``.
        RequestRejectedError: 409 ``job_busy`` while another job of the text group runs.
    """
    async with project_tx(session, project):
        if await project_mode(session, project) != 'off':
            raise StillOnError('Turn plate text off first; then its stored text can be removed.')
    started = await start_job(session, PURGE_KIND, project, requested_by=REQUESTER)
    return IdentityTextPurge(job_id=str(started.job.id))
