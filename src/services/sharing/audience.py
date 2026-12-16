"""Who is told when photos are added to an album that is shared (chapter 15 section 1, "Email": "when photos are
added to a shared album (one digest)").

Every way a photo gets into an album ends in the album writer (``album_members.builder_for``): the owner's
route, a contributor's or editor's upload, an upload link's guest, the job a large selection starts, and an
automation rule. It is given the album's :class:`Audience`, read once before the write, and writes the rows in
the chunk's own transaction (:func:`~src.services.sharing.email.outbox.tell_photos_added`), so a chunk that
rolls back tells no one.

The audience is the people the album's share reaches (``op_share_role``, the one place the grant rule is
written), without the person who added the photos. A person whose account is not active, or who switched this
kind off or unsubscribed, is left to the tick, which reads those facts as the system (a writer cannot read
another person's preferences); the count at send time is taken there under the library's share rule.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from src.db.repos import album_shares
from src.db.session import async_session_factory, project_tx
from src.services.sharing import directory
from src.services.sharing.email.outbox import email_enabled


@dataclass(frozen=True, slots=True)
class Audience:
    """The people told of photos added to one shared album, and the share their email links to."""

    share_id: uuid.UUID
    people: tuple[int, ...]


async def of_album(
    project: uuid.UUID, album_entity_key: int, *, excluding: int | None = None
) -> Audience | None:
    """The audience of an album, or ``None`` when no one is to be told: the server has no mail account, the
    album is not shared, or no one but ``excluding`` (the person adding the photos) is reached by it."""
    async with async_session_factory()() as session, project_tx(session, project):
        if not await email_enabled(session):
            return None
        share = await album_shares.share_of_album(session, project, album_entity_key)
    if share is None:
        return None
    people = tuple(p for p in await directory.audience(share.share_key) if p != excluding)
    return Audience(share.share_id, people) if people else None
