"""``GET {L}/videos/{image_id}/file``: a video's original, with byte ranges.

The row is read inside a short session; the file is sent after the session is closed, from the rooted
store's local path of the row's storage key (a key outside the configured roots is refused), or, for a
``store/...`` original in a bucket, by its key. The bytes and their ranges are sent by
``src/routers/curation/_range_send.py`` or by the Rust front.
"""

from __future__ import annotations

import asyncio
import posixpath
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.clients.photo_path_keys import in_bucket
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.core.cache_headers import UNKEYED_PRIVATE
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_video_reads as reads
from src.services.curation.image_facts import stored_file_name


if TYPE_CHECKING:
    import uuid
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession


# A QuickTime file is served as MP4: the probe uses the same type, and a file the browser's MP4 reader
# cannot read fails at once, is reported by the player and gets a remux that is a real MP4.
_MEDIA_TYPES: Final = {
    '.mp4': 'video/mp4',
    '.m4v': 'video/mp4',
    '.mov': 'video/mp4',
    '.3gp': 'video/3gpp',
}
CACHE_CONTROL: Final = UNKEYED_PRIVATE


@dataclass(frozen=True)
class VideoFile:
    """What the route needs to send one original: its storage key, and where the API sees it. ``path`` is
    ``None`` for an object of a bucket store, which the front sends by key; ``present`` then also says the
    object is in the bucket."""

    path: Path | None
    key: str
    file_name: str
    media_type: str
    present: bool


def media_type_of(name: str) -> str:
    """The content type of a video file by its extension."""
    return _MEDIA_TYPES.get(posixpath.splitext(name)[1].lower(), 'application/octet-stream')


async def find_video_file(
    session: AsyncSession, project_id: uuid.UUID, image_id: uuid.UUID
) -> VideoFile | None:
    """The original of a video, or ``None`` for a video this library does not hold.

    Raises:
        RequestRejectedError: 404 when the row's key names no reachable root.
    """
    video = await reads.video_by_image_id(session, project_id, image_id)
    if video is None:
        return None
    key: str = video['path']
    present = video['source_state'] == 'present'
    path: Path | None = None
    try:
        store = build_rooted_store(storage_root_paths())
        if in_bucket(key):
            present = present and await asyncio.to_thread(store.exists, key)
        else:
            path = store.local_path_for(key)
    except (ValueError, RootNotConfiguredError) as exc:
        raise RequestRejectedError(status_code=404, detail='video file not reachable') from exc
    return VideoFile(
        path,
        key,
        stored_file_name(video['source_identifier'], key),
        media_type_of(posixpath.basename(key)),
        present,
    )
