"""The lifecycle of a prepared version of a video (INTERFACE 15.4 "Lifecycle"), for both modes.

One row per (photo, mode) in ``video_playables``: a video's own versions, and a Live still's clip's. The row is inserted first, then the
job starts with the idempotency key ``video-playable:<playable_key>``: ``uq_jobs_idempotency``
covers finished jobs too, so every attempt gets a fresh row (and key) instead of reusing a failed
one. A row is *dead* when it prepares and its job cannot finish (ended any way but completed,
interrupted, gone, or never recorded within :data:`PLAYABLE_START_GRACE_S`); it is served as
``failed`` with reason ``job_lost`` and replaced by the next ask. A failure that retrying can fix
(:data:`RETRYABLE`) or that is older than :data:`PLAYABLE_RETRY_AFTER_S` is replaced too; any other
recent failure is served as it is, so a broken file is not re-run on every poll.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

from src.config.media import MediaSettings
from src.core.exceptions import RequestRejectedError
from src.db.repos import video_playables as repo
from src.db.session import project_tx
from src.domain import prepare_retry, video_keys
from src.domain.video_codec import PREVIEW_BITRATE, PREVIEW_SECONDS
from src.services.jobs.service import start_job


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from src.domain.video_codec import VideoFacts

#: The job kind that makes each mode (a preview is a mode of the transcode kind): the one map a request and the
#: prepare-ahead pass both start a version through.
KIND_OF: Final = {
    'remux': 'library_video_remux',
    'transcode': 'library_video_transcode',
    'preview': 'library_video_transcode',
}
PLAYABLE_START_GRACE_S: Final = 60
PLAYABLE_RETRY_AFTER_S: Final = 600
RETRYABLE: Final = frozenset(
    {'job_lost', 'timeout', 'cancelled', 'out_of_space', 'store_unavailable'}
)
#: The size a transcode is assumed to take per second of video (a 12 Mbit/s stream).
TRANSCODE_BYTES_PER_S: Final = 12_000_000 // 8
#: The most a preview can take: its seconds at its bit rate (a video shorter than that takes less).
PREVIEW_BYTES_MAX: Final = PREVIEW_SECONDS * PREVIEW_BITRATE // 8
_GB: Final = 1024**3

PlayableState = Literal['none', 'preparing', 'ready', 'failed']


class Store(Protocol):
    def delete_prefix(self, prefix: str) -> int: ...


@dataclass(frozen=True)
class PlayableSource:
    """The video (or Live clip) a version is made from: its keys and the stream facts the size rule reads."""

    photo_key: int
    image_id: uuid.UUID
    facts: VideoFacts


@dataclass(frozen=True)
class PlayableView:
    """What a client may be told about one mode of one video.

    ``state`` is ``none`` when no row exists. A dead row is ``failed`` with ``failure='job_lost'``.
    ``can_retry`` is true exactly when asking again starts a new attempt; ``refused`` is set by
    :func:`prepare` when the version would not fit the cache (nothing was started).
    """

    state: PlayableState
    playable_key: int | None = None
    failure: str | None = None
    ready_s: float | None = None
    bytes: int = 0
    dead: bool = False
    can_retry: bool = True
    refused: bool = False


def cache_cap_bytes() -> int:
    """``OP_MEDIA_CACHE_MAX_GB`` in bytes.

    Raises:
        src.config.env.EnvError: the variable is set to something unusable.
    """
    return MediaSettings.from_env().cache_max_gb * _GB


def expected_bytes(facts: VideoFacts, mode: str) -> int:
    """What a version of ``mode`` is expected to take in the cache.

    A remux is about the size of the original; a transcode is estimated from the duration; a preview is
    its few seconds at the preview bit rate.
    """
    if mode == 'remux':
        return facts.size_bytes or 0
    if mode == 'preview':
        return PREVIEW_BYTES_MAX
    return int((facts.duration_s or 0.0) * TRANSCODE_BYTES_PER_S)


def refuse_size(facts: VideoFacts, mode: str, cap_bytes: int) -> bool:
    """A version over half the cache bound is never started: it could evict everything else."""
    return expected_bytes(facts, mode) > cap_bytes // 2


def _restartable(row: repo.PlayableRow, digest: str | None = None) -> bool:
    """A dead row, a retryable or old failure, or (with ``digest``, the facts now) a failure at other facts."""
    if row.dead:
        return True
    if row.state != 'failed':
        return False
    return (
        row.failure in RETRYABLE
        or row.since_update_s >= PLAYABLE_RETRY_AFTER_S
        or (digest is not None and row.facts_digest != digest)
    )


def _present(row: repo.PlayableRow | None) -> PlayableView:
    if row is None:
        return PlayableView('none')
    can_retry = _restartable(row)
    if row.dead:
        return PlayableView('failed', row.playable_key, 'job_lost', None, 0, True, can_retry)
    if row.state == 'failed':
        return PlayableView('failed', row.playable_key, row.failure, None, 0, False, can_retry)
    return PlayableView(
        row.state,  # type: ignore[arg-type]  # the table's CHECK keeps it to preparing and ready
        row.playable_key,
        None,
        row.ready_s,
        row.bytes,
        False,
        False,
    )


async def view(
    session: AsyncSession, project: uuid.UUID, photo_key: int, mode: str
) -> PlayableView:
    """The state of one mode of one photo's video or clip: one statement over the row and its job."""
    row = await repo.view(session, project, photo_key, mode, grace_s=PLAYABLE_START_GRACE_S)
    return _present(row)


async def view_of_video(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID, mode: str
) -> PlayableView | None:
    """:func:`view` of the video or Live clip ``image_id`` names, in the same statement that finds it;
    ``None`` when the library holds neither."""
    found = await repo.view_by_image_id(
        session, project, image_id, mode, grace_s=PLAYABLE_START_GRACE_S
    )
    return None if found is None else _present(found[1])


async def record_play(session: AsyncSession, project: uuid.UUID, photo_key: int, mode: str) -> bool:
    """Record a play (``last_played_at`` only), so the cache keeps what is being watched."""
    return await repo.mark_played(session, project, photo_key, mode)


async def _read(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, photo_key: int, mode: str
) -> repo.PlayableRow | None:
    async with session_factory() as session, project_tx(session, project):
        return await repo.view(session, project, photo_key, mode, grace_s=PLAYABLE_START_GRACE_S)


async def _new_attempt(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    source: PlayableSource,
    mode: str,
    old: repo.PlayableRow | None,
    project_key: int,
    store: Store,
    digest: str,
) -> int | None:
    """The key of a fresh row this call made, or ``None`` when another caller made or replaced it.

    The old attempt's folder goes first, then in one transaction its row is deleted and the next
    inserted: a crash in between leaves a row with no folder, never a folder with no row.
    """
    async with session_factory() as session, project_tx(session, project):
        if old is None:
            key, created = await repo.insert_or_get(
                session, project, source.photo_key, mode, digest
            )
            return key if created else None
    folder = video_keys.playable_folder(project_key, source.image_id, mode, old.playable_key)
    await asyncio.to_thread(store.delete_prefix, folder)
    async with session_factory() as session, project_tx(session, project):
        key, created = await repo.supersede(
            session, project, old.playable_key, source.photo_key, mode, digest
        )
    return key if created else None


async def _start(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    source: PlayableSource,
    mode: str,
    kind: str,
    playable_key: int,
) -> None:
    async def record(session: AsyncSession, job: Any) -> None:
        await repo.set_job(session, playable_key, job.id)

    async with session_factory() as session:
        try:
            await start_job(
                session,
                kind,
                project,
                params={'image_id': str(source.image_id), 'mode': mode},
                idempotency_key=f'video-playable:{playable_key}',
                with_rows=record,
            )
        except RequestRejectedError as exc:
            # Another job of this video and kind is live (a stale view): its row is read next.
            if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
                raise


async def prepare(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    source: PlayableSource,
    mode: str,
    kind: str,
    *,
    project_key: int,
    store: Store,
    cap_bytes: int | None = None,
) -> PlayableView:
    """Start or join the preparation of ``mode`` for ``source`` and answer its state.

    ``cap_bytes`` is the cache bound the size rule reads; ``None`` reads ``OP_MEDIA_CACHE_MAX_GB`` (a job in a
    media worker, which has no ``.env``, passes the bound its tick sent).

    A row that prepares or is ready is returned as it is (the repeat of a POST joins the job). A
    dead row, a retryable failure or an old failure is replaced by a new attempt. Nothing starts,
    and ``refused`` is set, when the version would be over half the cache bound.

    Raises:
        src.core.exceptions.RequestRejectedError: the job queue refused the start (503, 422).
    """
    old = await _read(session_factory, project, source.photo_key, mode)
    digest = prepare_retry.facts_digest(source.facts)
    if old is not None and not _restartable(old, digest):
        return _present(old)
    if refuse_size(source.facts, mode, cache_cap_bytes() if cap_bytes is None else cap_bytes):
        return replace(_present(old), refused=True)
    key = await _new_attempt(
        session_factory, project, source, mode, old, project_key, store, digest
    )
    if key is not None:
        await _start(session_factory, project, source, mode, kind, key)
    return _present(await _read(session_factory, project, source.photo_key, mode))
