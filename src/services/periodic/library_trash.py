"""``op.periodic.library_trash_expire``: erase the photos that have been in a library's trash longer
than the retention (``TRASH_RETENTION_DAYS``).

The body probes each library with indexed reads (``ix_photo_state_trashed``, then the two partial trash
indexes of videos and tracks) and starts job ``library_trash_expire`` only when something has expired. The job is the empty-trash job's: the erasure
runner over the trash up to a cutoff, which the idempotency key's day and the stored watermark fix, so
a tick delivered twice or a resumed job erases the same photos. A library with an erase in flight
(group ``library_trash``) answers ``job_busy`` and waits for the next tick.

The same tick finishes erasures that stopped, in every project (``services.erasure.redrive``). The cutoff
is cut to its day, so every tick of a day asks for the same job with the same parameters.
"""

from __future__ import annotations

import datetime as dt

from src.config.advisory_locks import LIBRARY_TRASH_EXPIRE
from src.config.retention import TRASH_RETENTION_DAYS
from src.db.repos.library_media_trash import has_expired_media
from src.db.repos.library_trash import expiry_cutoff, has_expired
from src.db.session import async_session_factory, project_tx
from src.services.erasure import redrive
from src.services.library.trash import erasure_params
from src.services.periodic.runner import (
    TickProject,
    TickReport,
    for_each_project,
    start_job_or_busy,
)


KIND = 'library_trash_expire'


async def expire_one(project: TickProject) -> None:
    """Finish the project's stopped erasures, then start the expiry job of a library that holds a
    photo past the retention."""
    await redrive.tick_project(project.id)
    if project.record.kind != 'library':
        return
    async with async_session_factory()() as session, project_tx(session, project.id):
        cutoff = await expiry_cutoff(session, TRASH_RETENTION_DAYS)
        # down to the start of the day (UTC): never later than the retention allows
        cutoff = cutoff.astimezone(dt.UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        due = await has_expired(session, project.id, cutoff) or await has_expired_media(
            session, project.id, cutoff
        )
    if due:
        day = cutoff.date().isoformat()
        await start_job_or_busy(
            project.id, KIND, f'{KIND}:{project.id}:{day}', params=erasure_params(cutoff)
        )


async def tick() -> TickReport:
    return await for_each_project(
        LIBRARY_TRASH_EXPIRE, expire_one, task='op.periodic.library_trash_expire'
    )
