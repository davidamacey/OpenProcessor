"""The library's own change event: ``library.changed``, one frame per commit group that changes what the timeline
shows (photos added, a photo's file changed, photos trashed or restored).

A screen that lists the library (the web timeline and Phones page) holds a stream of the project's events and reads
the timeline again on this frame, so a photo that lands while the page is open appears without a reload. The row
is written in the commit group's own transaction (:func:`~src.services.events.publish.apublish` with ``session``):
a rolled-back group announces nothing, and the wake-up follows the commit.

The payload is ``{"topic": "library", "revision": n, "added": n, "kind": "photos"}``. ``revision`` is the
revision ``GET {L}/library/timeline/buckets`` answers with for the default month list (the hash of its
``(bucket, count)`` list), read inside the same transaction. It changes exactly when a bucket count changes, so a
client may skip a refetch when it already holds that revision; it does not follow a library setting or hide rule
that narrows the list for one person, so a client that cares reads the route.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Final

from sqlalchemy import text

from src.config.project_context import current_project
from src.db.queries.library_filter import summary_buckets_sql
from src.db.queries.library_filter.visibility import summary_vis
from src.domain.library_filter import UNDATED, UNDATED_BUCKET
from src.services.events.publish import apublish
from src.services.library.timeline import bucket_key, buckets_revision


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

EVENT_TYPE: Final = 'library.changed'
TOPIC: Final = 'library'
KIND_PHOTOS: Final = 'photos'


async def default_revision(session: AsyncSession, project: uuid.UUID) -> int:
    """The revision of the default month list (see the module text), by one read of ``sum_timeline_now``."""
    vis = summary_vis('default')
    assert vis is not None  # the default list is a summary list
    found = await session.execute(
        text(summary_buckets_sql('sum_vis')), {'sum_project': project, 'sum_vis': list(vis)}
    )
    months: dict[dt.datetime, int] = {}
    undated = 0
    for bucket, n in found.all():
        if bucket == UNDATED_BUCKET:
            undated += int(n)
            continue
        start = dt.datetime.combine(dt.date(bucket.year, bucket.month, 1), dt.time())
        months[start] = months.get(start, 0) + int(n)
    served = [(bucket_key(start, 'month'), n) for start, n in sorted(months.items(), reverse=True)]
    if undated:
        served.append((UNDATED, undated))
    return buckets_revision(served)


async def announce_library_changed(
    session: AsyncSession, project: uuid.UUID, *, added: int = 0
) -> None:
    """Publish ``library.changed`` for ``project`` in ``session``'s transaction, when the project is a library
    (a workspace has no timeline). ``added`` counts the photos the group added; 0 for a removal or an edit."""
    if current_project().record.kind != 'library':
        return
    revision = await default_revision(session, project)
    await apublish(
        EVENT_TYPE,
        {'topic': TOPIC, 'revision': revision, 'added': added, 'kind': KIND_PHOTOS},
        project=project,
        session=session,
    )
