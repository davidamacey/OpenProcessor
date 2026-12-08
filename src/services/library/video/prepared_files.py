"""The prepared versions of a video as files: where the remux MP4 and the HLS playlist and segments are.

Each call reads the row of one mode in a short session (closed before any byte is sent) and answers
where the file is, or why it is not there: a version that is not ready, a segment the job has not
written yet (the job is alive, so the client should ask again: ``retry``), or a version that is
dead, failed or gone. A name is checked against ``video_keys.HLS_NAME`` before any key is built, so
a request can name only ``init.mp4``, ``seg_NNNNN.m4s`` or ``index.m3u8``; ffmpeg's own
``ffmpeg.m3u8`` is never served.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients.photo_path_keys import in_bucket
from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.session import project_tx
from src.domain import video_keys
from src.services.library.video import lifecycle
from src.services.library.video.transcode import INDEX_NAME


if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker


@dataclass(frozen=True)
class PreparedFile:
    """``key`` is the storage key of the file to send and ``path`` where the API sees it (``None`` for an
    object of a bucket store, which the front sends by key). ``key`` is ``None`` with ``retry`` set when the
    job is alive and has not written the file yet (503 ``Retry-After``), else the file is not there (404)."""

    path: Path | None
    key: str | None = None
    retry: bool = False


async def _view(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    mode: str,
) -> lifecycle.PlayableView | None:
    async with session_factory() as session, project_tx(session, project):
        return await lifecycle.view_of_video(session, project, image_id, mode)


async def file_answer(key: str, *, retry: bool = False) -> PreparedFile:
    """The file ``key`` names when it exists, else the answer for a file that is not there.

    An object of a bucket store has no path: it is answered by its key alone (``path`` is ``None``).
    """
    path: Path | None = None
    try:
        store = build_rooted_store(storage_root_paths())
        if in_bucket(key):
            here = await asyncio.to_thread(store.exists, key)
        else:
            path = store.local_path_for(key)
            here = await asyncio.to_thread(path.is_file)
    except (ValueError, RootNotConfiguredError) as exc:
        raise RequestRejectedError(status_code=404, detail='prepared video not reachable') from exc
    return PreparedFile(path, key) if here else PreparedFile(None, retry=retry)


async def _single_file_answer(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    mode: str,
    file_of: Callable[[str], str],
) -> PreparedFile | None:
    view = await _view(session_factory, project, image_id, mode)
    if view is None:
        return None
    if view.state != 'ready' or view.playable_key is None:
        return PreparedFile(None)
    folder = video_keys.playable_folder(current_project_key(), image_id, mode, view.playable_key)
    return await file_answer(file_of(folder))


async def remux_answer(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, image_id: uuid.UUID
) -> PreparedFile | None:
    """The remuxed MP4 once its row is ``ready``; ``None`` for a video this library does not hold."""
    return await _single_file_answer(
        session_factory, project, image_id, 'remux', video_keys.remux_file
    )


async def preview_answer(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, image_id: uuid.UUID
) -> PreparedFile | None:
    """The hover preview MP4 once its row is ``ready``; ``None`` for a video this library does not hold."""
    return await _single_file_answer(
        session_factory, project, image_id, 'preview', video_keys.preview_file
    )


async def hls_answer(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    name: str,
) -> PreparedFile | None:
    """A file of the HLS folder; ``None`` for a video this library does not hold.

    Raises:
        RequestRejectedError: 404 for a name that is not ``init.mp4``, ``seg_NNNNN.m4s`` or
            ``index.m3u8`` (before any key is built or any row read).
    """
    if not video_keys.HLS_NAME.fullmatch(name):
        raise RequestRejectedError(status_code=404, detail='not a prepared video file')
    view = await _view(session_factory, project, image_id, 'transcode')
    if view is None:
        return None
    if view.state not in ('preparing', 'ready') or view.playable_key is None:
        return PreparedFile(None)
    folder = video_keys.playable_folder(
        current_project_key(), image_id, 'transcode', view.playable_key
    )
    return await file_answer(
        video_keys.hls_file(folder, name), retry=view.state == 'preparing' and name != INDEX_NAME
    )
