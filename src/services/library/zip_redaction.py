"""What a zip packs of each item while a redaction applies (plan 15 sections 4.10 and 4.12).

A zip is sent to a person outside the owner's account, or out of the app, so no entry is ever the unburned file of an
item with a face or a plate to cover. The library zip takes the ``export`` styles and the share zip the download styles
(``share_file``). Per slice of a job :func:`slice_sources` answers, for the items that need it, the entry to pack:

* a **picture** with a box to cover: the burned ``full.jpg`` of its copy. The zip job makes the copies that are missing
  itself (the picture job's own function, :func:`~src.services.privacy.redact_job.make_copies`; the rows are written, so
  a later send reuses them); it never waits for another job. A photo whose analysis is not settled, or whose copy
  failed, is left out and counted (a photo is never packed unburned);
* a **video**: the burned copy while a redaction applies; else its own file when the zip's choice is ``keep`` and every
  style is ``show``; else the share copy, a metadata-free stream copy or full encode, so no position and no embedded
  tag leaves in a choice that removes them (:func:`~src.services.privacy.outbound.video_send_for`). A video whose copy is
  not ready at the job's start is left out and counted as ``video_redaction_pending``.

An item that is not in the answer is packed as it always was. The zip's **start** reads the same state before any job
exists (:func:`refuse_while_pending`, the copy state in slices of :data:`START_SLICE`): while a video's copy is not
ready it starts the burns once (their idempotency key is the copy's) and answers 409 ``zip_redaction_pending`` with
``Retry-After``; a photo that cannot be checked yet answers the same.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.core.exceptions import RequestRejectedError
from src.db.repos import photo_reads
from src.db.session import async_session_factory, project_tx
from src.domain import export_words as words
from src.domain.outbound_keys import FULL, picture_key, video_key
from src.domain.redaction import PENDING_ANALYSIS
from src.domain.wire_ids import to_wire
from src.schemas.curation.config_common import error_body
from src.services.jobs.service import Outbox
from src.services.privacy import outbound, redact_job


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_zip import PhotoFile
    from src.db.repos.photo_reads import PhotoSource
    from src.domain.redaction import Send
    from src.tasks.runtime.context import JobContext

START_SLICE: Final = 500
"""Photos whose copy state the zip's start reads in one pass (the repository slices its own statement)."""
PHOTO_PENDING: Final = 'photo_redaction_pending'
PHOTO_FAILED: Final = 'photo_redaction_failed'
VIDEO_PENDING: Final = 'video_redaction_pending'
VIDEO_FAILED: Final = 'video_redaction_failed'
"""The reasons a zip leaves an item out for, as the manifest names them."""


@dataclass(frozen=True)
class Burned:
    """A ready copy's file to pack as it is: its store key and the extension its entry carries."""

    key: str
    extension: str


@dataclass(frozen=True)
class OwnVideo:
    """The video's own file: nothing is covered and the zip's choice keeps the original."""


@dataclass(frozen=True)
class LeftOut:
    """The item cannot be packed now: ``reason`` is one of the closed list above."""

    reason: str


Source = Burned | OwnVideo | LeftOut


def _picture_source(project_key: int, file: PhotoFile, copy: outbound.Copy) -> Source | None:
    match copy:
        case outbound.Ready(copy_id):
            return Burned(
                picture_key(project_key, to_wire(file.image_id), copy_id, f'{FULL}.jpg'), '.jpg'
            )
        case outbound.Pending():
            return LeftOut(PHOTO_PENDING)
        case outbound.Failed():
            return LeftOut(PHOTO_FAILED)
        case outbound.Unredacted():
            return None
    raise AssertionError(copy)  # pragma: no cover


async def _photo_sources(
    ctx: JobContext,
    project: uuid.UUID,
    project_key: int,
    files: Mapping[int, PhotoFile],
    keys: Sequence[int],
    sends: Send,
) -> dict[int, Source]:
    """The burned picture of each photo of the slice that has a box to cover; the missing copies are made here."""
    async with ctx.session() as session:
        state = await outbound.page_state(session, project, keys, sends, create=True)
    if state.pending:
        await redact_job.make_copies(ctx, project, sorted(set(state.pending.values())))
        async with ctx.session() as session:
            state = await outbound.page_state(session, project, keys, sends, create=False)
    found = (
        (key, _picture_source(project_key, files[key], copy)) for key, copy in state.copies.items()
    )
    return {key: source for key, source in found if source is not None}


def _video_source(
    project_key: int, video: PhotoSource, sent: outbound.Copy | outbound.Original
) -> Source:
    match sent:
        case outbound.Ready(copy_id):
            return Burned(video_key(project_key, video.image_id, copy_id), '.mp4')
        case outbound.Original():
            return OwnVideo()
        case outbound.Failed():
            return LeftOut(VIDEO_FAILED)
        case (
            outbound.Pending() | outbound.Unredacted()
        ):  # an unredacted answer is never taken for a copy
            return LeftOut(VIDEO_PENDING)
    raise AssertionError(sent)  # pragma: no cover


async def _video_sources(
    ctx: JobContext,
    project: uuid.UUID,
    project_key: int,
    keys: Sequence[int],
    sends: Send,
    *,
    original_video: bool,
) -> dict[int, Source]:
    outbox = Outbox()
    found: dict[int, Source] = {}
    async with ctx.session() as session:
        if original_video and await outbound.original_allowed(session, project, sends):
            return dict.fromkeys(keys, OwnVideo())
        sources = await photo_reads.photo_sources_by_key(session, project, list(keys))
        for key in keys:
            video = sources.get(key)
            if video is None:
                found[key] = LeftOut(VIDEO_PENDING)
                continue
            sent = await outbound.video_send_for(
                session, project, video, sends, outbox, original_may_go=original_video
            )
            found[key] = _video_source(project_key, video, sent)
    async with ctx.session() as session:
        await outbox.send(session, project)
    return found


async def slice_sources(
    ctx: JobContext,
    project: uuid.UUID,
    project_key: int,
    files: Mapping[int, PhotoFile],
    sends: Send,
    *,
    original_video: bool,
) -> dict[int, Source]:
    """What to pack for the items of one slice that are not packed as they always were, by photo key (inside a job:
    the missing picture copies are made here; a video's missing copy is asked for and left out)."""
    photos = [k for k, f in files.items() if f.media_kind == 'photo']
    videos = [k for k, f in files.items() if f.media_kind != 'photo']
    found: dict[int, Source] = {}
    if photos:
        found.update(await _photo_sources(ctx, project, project_key, files, photos, sends))
    if videos:
        found.update(
            await _video_sources(
                ctx, project, project_key, videos, sends, original_video=original_video
            )
        )
    return found


# --- the zip's start --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Unready:
    """How many items of a zip cannot be packed yet: videos whose covered copy is not ready, photos not yet checked."""

    videos: int
    photos: int

    def __bool__(self) -> bool:
        return bool(self.videos or self.photos)


async def _unready_videos(
    session: AsyncSession,
    project: uuid.UUID,
    keys: Sequence[int],
    sends: Send,
    outbox: Outbox,
    *,
    original_video: bool,
) -> int:
    if not keys or (original_video and await outbound.original_allowed(session, project, sends)):
        return 0
    unready = 0
    sources = await photo_reads.photo_sources_by_key(session, project, list(keys))
    for video in sources.values():
        sent = await outbound.video_send_for(
            session, project, video, sends, outbox, original_may_go=original_video
        )
        unready += isinstance(sent, outbound.Pending)
    return unready


async def unready_at_start(
    project: uuid.UUID, photo_keys: Sequence[int], sends: Send, *, original_video: bool
) -> Unready:
    """The items of the zip that are not ready now, starting the burns of the videos that have no copy yet (their jobs
    are sent after the commit). The copy state of the photos is read in slices of :data:`START_SLICE` and starts
    nothing: the zip job makes the pictures itself."""
    outbox = Outbox()
    videos = photos = 0
    keys = sorted(set(photo_keys))
    async with async_session_factory()() as session:
        async with project_tx(session, project):
            for start in range(0, len(keys), START_SLICE):
                page = keys[start : start + START_SLICE]
                kinds = await photo_reads.pin_media_kinds(session, page)
                state = await outbound.page_state(
                    session,
                    project,
                    [k for k in page if kinds.get(k) == 'photo'],
                    sends,
                    create=False,
                )
                photos += sum(
                    isinstance(c, outbound.Pending) and c.reason == PENDING_ANALYSIS
                    for c in state.copies.values()
                )
                videos += await _unready_videos(
                    session,
                    project,
                    [k for k in page if kinds.get(k) != 'photo' and k in kinds],
                    sends,
                    outbox,
                    original_video=original_video,
                )
        await outbox.send(session, project)
    return Unready(videos, photos)


async def refuse_while_pending(
    project: uuid.UUID, photo_keys: Sequence[int], sends: Send, *, original_video: bool
) -> None:
    """Refuse the start of a zip while something it must hold is not ready.

    Raises:
        RequestRejectedError: 409 ``zip_redaction_pending`` with ``Retry-After`` and the served sentence.
    """
    unready = await unready_at_start(project, photo_keys, sends, original_video=original_video)
    if unready:
        sentence = (
            words.ZIP_REDACTION_PENDING_WORDS
            if unready.videos
            else words.ZIP_ANALYSIS_PENDING_WORDS
        )
        raise RequestRejectedError(
            409,
            error_body('zip_redaction_pending', sentence),
            headers={'Retry-After': str(words.ZIP_REDACTION_RETRY_AFTER_S)},
        )
