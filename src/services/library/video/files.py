"""``GET {L}/videos/{video_id}/file``: a video's original, with byte ranges.

The row is read inside a short session; the file is sent after the session is closed, from the rooted
store's local path of the row's storage key (a key outside the configured roots is refused). The bytes
and their ranges are sent by ``src/routers/curation/_range_send.py``.
"""

from __future__ import annotations

import posixpath
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_video_reads as reads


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
CACHE_CONTROL: Final = 'private, max-age=3600'


@dataclass(frozen=True)
class VideoFile:
    """What the route needs to send one original: where the API sees it, and its storage key (the one
    ``path`` was built from, which names the same file to the front proxy)."""

    path: Path
    key: str
    file_name: str
    media_type: str
    present: bool


def media_type_of(name: str) -> str:
    """The content type of a video file by its extension."""
    return _MEDIA_TYPES.get(posixpath.splitext(name)[1].lower(), 'application/octet-stream')


async def find_video_file(
    session: AsyncSession, project_id: uuid.UUID, video_id: uuid.UUID
) -> VideoFile | None:
    """The original of a video, or ``None`` for a video this library does not hold.

    Raises:
        RequestRejectedError: 404 when the row's key names no reachable root.
    """
    video = await reads.video_by_id(session, project_id, video_id)
    if video is None:
        return None
    try:
        path = build_rooted_store(storage_root_paths()).local_path_for(video['path'])
    except (ValueError, RootNotConfiguredError) as exc:
        raise RequestRejectedError(status_code=404, detail='video file not reachable') from exc
    name = posixpath.basename(video['path'])
    return VideoFile(
        path, video['path'], name, media_type_of(name), video['source_state'] == 'present'
    )
