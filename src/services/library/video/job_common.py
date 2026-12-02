"""The shell both preparation jobs share (remux and HLS transcode): the row, the folder, progress,
the closed failure reasons and how every way of ending is stored.

A job is written against the row's ``job_id``: a row that was replaced while the job waited matches
nothing and the job ends quietly. The job writes only inside its attempt's own folder; a failure
removes the folder and stores a closed reason (``ffmpeg``'s text goes to the log only, never to the
row or to a served sentence). What differs per mode is the ``convert`` coroutine the caller passes
and the ``measure`` function its progress uses.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import errno
import logging
import os
import posixpath
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.storage.roots import RootNotConfiguredError
from src.clients.storage.scratch import remove_inside
from src.db.repos import video_playables as repo
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.storage_keys import STORE_ROOT, parse_key
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import STORE_ERRORS, require_room, scratch_folder
from src.services.library.video import ffmpeg


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from src.clients.storage.base import BlobStat
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

PROGRESS_EVERY_S: Final = 5.0
_PROGRESS_WRITE_WAIT_S: Final = 10.0

SENTENCES: Final = {
    'source_unreadable': 'the original video could not be read',
    'unsupported_input': 'the original video is in a form the server cannot convert',
    'out_of_space': 'there was no room to prepare the video',
    'timeout': 'preparing the video took too long',
    'encoder_unavailable': 'the media service cannot convert video here',
    'cancelled': 'preparing the video was cancelled',
    'store_unavailable': 'the file store could not be reached to prepare the video',
}


class Store(Protocol):
    """The part of the rooted store a preparation job uses."""

    def local_path_for(self, key: str, *, write: bool = False) -> Path: ...

    def reserve_path(self, key: str) -> Path: ...

    def commit(self, part_key: str, final_key: str) -> None: ...

    def delete_prefix(self, prefix: str) -> int: ...

    def write_atomic(self, key: str, data: bytes) -> None: ...

    def remote(self, root: str) -> bool: ...

    def fetch(self, key: str, dest_file: Path) -> None: ...

    def stat(self, key: str) -> BlobStat: ...


Convert = Callable[['JobContext', repo.JobPlayable, str, Store], Awaitable[dict[str, Any]]]
Measure = Callable[[float], tuple[float, int]]


def failure(reason: str) -> JobFailedError:
    """The failed job of a closed ``reason`` (the sentence is for the log)."""
    return JobFailedError(reason, SENTENCES[reason])


def path_bytes(path: Path) -> int:
    """The size of a file, or of the files directly inside a folder; ``0`` for a path not there yet."""
    try:
        if not path.is_dir():
            return path.stat().st_size
        total = 0
        with os.scandir(path) as entries:
            for entry in entries:
                try:
                    total += entry.stat().st_size
                except FileNotFoundError:  # a temp file renamed between listing and stat
                    continue
        return total
    except FileNotFoundError:
        return 0


class Progress:
    """Throttled writes of the playable seconds and the bytes, called from the thread that reads
    ffmpeg's output; a row that no longer prepares stops the run.

    ``measure(seconds)`` answers ``(ready_s, bytes)`` for the write: the remux reports ffmpeg's own
    seconds and its part file, the transcode what its playlist lists and its folder.
    """

    def __init__(self, ctx: JobContext, playable_key: int, measure: Measure) -> None:
        self._ctx = ctx
        self._key = playable_key
        self._measure = measure
        self._loop = asyncio.get_running_loop()
        self._last = time.monotonic()
        self.row_gone = False

    def __call__(self, seconds: float) -> None:
        now = time.monotonic()
        if now - self._last < PROGRESS_EVERY_S:
            return
        self._last = now
        ready_s, size_bytes = self._measure(seconds)
        written = asyncio.run_coroutine_threadsafe(self.write(ready_s, size_bytes), self._loop)
        try:
            if not written.result(timeout=_PROGRESS_WRITE_WAIT_S):
                self.row_gone = True
        except concurrent.futures.TimeoutError:  # progress is advisory: skip this write
            written.cancel()

    async def write(self, ready_s: float, size_bytes: int) -> bool:
        """One short transaction; ``False`` when the row no longer prepares."""
        async with self._ctx.session() as session:
            return await repo.set_progress(session, self._key, ready_s, size_bytes)

    def stop_requested(self) -> bool:
        return self.row_gone or self._ctx.cancelled()


async def finish(
    ctx: JobContext, playable_key: int, store: Store, folder: str, reason: str | None, **ready: Any
) -> None:
    """Store the outcome; a failure removes the folder first, so no bytes outlive a failed row.

    A success the row no longer takes (it was replaced while the job ran) removes the folder too:
    nothing else knows it.
    """
    if reason is not None:
        try:
            await asyncio.to_thread(store.delete_prefix, folder)
        except STORE_ERRORS as exc:
            # a store that is down cannot be cleaned now; the row must still say why it failed, and the
            # next attempt's supersede removes this folder
            logger.warning(
                'video_folder_not_removed folder=%s error=%s', folder, type(exc).__name__
            )
    stored = True
    async with ctx.session() as session:
        if reason is None:
            stored = await repo.set_ready(session, playable_key, ready['ready_s'], ready['bytes'])
        else:
            await repo.set_failed(session, playable_key, reason)
    if not stored:
        await asyncio.to_thread(store.delete_prefix, folder)


def drop_scratch_file(store: Store, path: Path) -> None:
    """Remove a file or folder a bucket store handed out through ``reserve_path`` (it lives in the
    scratch root); nothing for a folder store, whose files are the stored ones."""
    if store.remote(STORE_ROOT):
        remove_inside(path)


def _local_source(store: Store, path: str) -> Path:
    try:
        src = store.local_path_for(path)
    except (RootNotConfiguredError, ValueError, OSError):
        raise failure('source_unreadable') from None
    if not src.is_file():
        raise failure('source_unreadable')
    return src


def _fetch_source(store: Store, key: str, folder: Path) -> Path:
    dest = folder / (posixpath.basename(key) or 'original')
    require_room(folder, store.stat(key).size)
    store.fetch(key, dest)
    return dest


@asynccontextmanager
async def source_file(store: Store, path: str, source_state: str) -> AsyncIterator[Path]:
    """The local file of the original a job reads, from its ``path`` and the video row's ``source_state``.

    A ``source/...`` original, or a ``store/...`` one on a folder, is read in place. A ``store/...``
    original in a bucket is fetched into a scratch folder this job owns, which is removed on exit
    (success, failure or cancel), after a check that the volume has room for it.

    Raises:
        JobFailedError: ``source_unreadable``: no root holds the key, or the file is gone or moved;
            ``out_of_space`` (as ``OSError`` ``ENOSPC``, mapped by :func:`execute`) when the volume
            cannot hold the fetched copy.
    """
    if source_state != 'present':
        raise failure('source_unreadable')
    try:
        in_bucket = parse_key(path).root == STORE_ROOT and store.remote(STORE_ROOT)
    except ValueError:
        raise failure('source_unreadable') from None
    if not in_bucket:
        yield await asyncio.to_thread(_local_source, store, path)
        return
    async with scratch_folder('video-source') as folder:
        try:
            src = await asyncio.to_thread(_fetch_source, store, path, folder)
        except FileNotFoundError:
            raise failure('source_unreadable') from None
        yield src


def project_of(ctx: JobContext) -> uuid.UUID:
    if ctx.project_id is None:
        raise ValueError('a prepared video belongs to a project')
    return ctx.project_id


def image_id_of(ctx: JobContext) -> uuid.UUID:
    return uuid.UUID(str(ctx.params['image_id']))


async def execute(
    ctx: JobContext, *, mode: str, project_key: int, store: Store, convert: Convert
) -> dict[str, Any]:
    """Prepare the ``mode`` version the job was started for with ``convert`` and store the outcome.

    A refusal is a failed row with a closed reason and a failed job; a cancel (a project delete)
    removes the folder and ends the job quietly.
    """
    image_id = image_id_of(ctx)
    async with ctx.session() as session:
        playable = await repo.get_for_job(session, project_of(ctx), image_id, mode, ctx.job_id)
    if playable is None:
        return {'skipped': 'the row of this job was replaced'}
    folder = video_keys.playable_folder(project_key, image_id, mode, playable.playable_key)
    try:
        outcome = await convert(ctx, playable, folder, store)
    except JobFailedError as failed:
        reason = failed.code
        await finish(ctx, playable.playable_key, store, folder, reason)
        if reason == 'cancelled':
            return {'cancelled': True}
        raise
    except ffmpeg.InputRefusedError as refused:
        await finish(ctx, playable.playable_key, store, folder, refused.reason)
        raise failure(refused.reason) from None
    except ffmpeg.FfmpegUnavailableError:
        await finish(ctx, playable.playable_key, store, folder, 'encoder_unavailable')
        raise failure('encoder_unavailable') from None
    except OSError as exc:
        reason = 'out_of_space' if exc.errno == errno.ENOSPC else 'source_unreadable'
        await finish(ctx, playable.playable_key, store, folder, reason)
        raise failure(reason) from None
    except STORE_ERRORS as exc:
        logger.warning('video_store_unavailable job_id=%s error=%s', ctx.job_id, type(exc).__name__)
        await finish(ctx, playable.playable_key, store, folder, 'store_unavailable')
        raise failure('store_unavailable') from None
    await finish(ctx, playable.playable_key, store, folder, None, **outcome)
    return outcome


async def run_bound(ctx: JobContext, *, mode: str, convert: Convert) -> dict[str, Any]:
    """The body of a preparation job kind: bind the project, build the store, run :func:`execute`."""
    from src.clients.storage.roots import build_rooted_store
    from src.config.project_context import current_project_key
    from src.config.storage import storage_root_paths

    async with bound_job_project(ctx):
        return await execute(
            ctx,
            mode=mode,
            project_key=current_project_key(),
            store=build_rooted_store(storage_root_paths()),
            convert=convert,
        )
