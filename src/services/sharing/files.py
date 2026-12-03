"""The file facts of a photo of a share, for a picture or a download (chapter 15 INTERFACE section 6).

The share rule is checked first, in the same read-only transaction that reads the photo's file facts, so a
photo outside the share or not shared now never reaches the sender of stored pictures.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from src.db.repos import photo_reads, share_reads
from src.domain.wire_ids import to_uuid
from src.services.curation.image_facts import stored_file_name
from src.services.curation.image_serving import may_read
from src.services.sharing.refusals import not_found
from src.services.sharing.views import share_read, shared_photo_key


if TYPE_CHECKING:
    from src.db.repos.photo_reads import PhotoSource
    from src.services.sharing.guard import ShareScope


@dataclasses.dataclass(frozen=True)
class SharedSource:
    """A photo of the share as a picture route needs it."""

    photo: PhotoSource
    file_name: str
    """The name the photo came with; served only to a download that keeps everything."""


async def shared_source(scope: ShareScope, image_id: str) -> SharedSource:
    """The file facts of a photo of the share (S9 first, in the same read-only transaction), for a picture or a
    download. A photo outside the share, not shared now, or whose file no process may read is the one 404."""
    async with share_read(scope) as session:
        key = await shared_photo_key(session, scope, image_id)
        found = await photo_reads.photo_source(session, scope.project_id, to_uuid(image_id))
        parts = await share_reads.file_name_parts(session, key)
    if found is None or not await may_read(found):
        raise not_found('photo_gone')
    return SharedSource(found, stored_file_name(*parts))
