"""The body of job kind ``library_video_transcript``: send the sound of one video to the person's OpenTranscribe
server, and store the transcript that comes back (chapter 14).

A state machine over the database, safe to repeat: the ``video_transcript`` ledger row says which step the video is at
(``uploading``: the file id is known and bytes may or may not have landed; ``submitted``: the sound is with
OpenTranscribe), so a restart goes on from there: it asks OpenTranscribe whether the bytes landed before it sends any.
The job never waits for OpenTranscribe: it sends and ends, and the two-minute sweep
(``services/library/video/transcript_link.py``) starts it again when the file is finished. Only the sound leaves this
server (``-vn``: no picture), copied when it is AAC and encoded to AAC otherwise.

The transcript is stored as the ``speech`` caption track of the video (``video_captions``, ``video_caption_text``);
the track has no cue, so is not offered, until the transcript has come back.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Protocol

from src.clients.opentranscribe import (
    CONTENT_TYPE,
    Captions,
    TranscribeAnswerError,
    TranscribeBusyError,
    TranscribeError,
    TranscribeNotConfiguredError,
    TranscribeRefusedError,
    TranscribeTooLargeError,
    TranscribeUnreachableError,
)
from src.clients.storage.roots import build_rooted_store
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths
from src.db.repos import video_captions as captions_repo, video_transcripts as repo
from src.db.repos.analysers import get_or_create_analyser
from src.domain import video_keys
from src.domain.job_failure import JobFailedError
from src.domain.video_transcript import (
    FILE_COMPLETED,
    FILE_FAILED,
    REASON_BUSY,
    REASON_DELETED,
    REASON_FAILED,
    REASON_LOCKED,
    REASON_NO_AUDIO,
    REASON_NOT_ALLOWED,
    REASON_NOT_CONNECTED,
    REASON_SUBMITTED,
    REASON_TOO_LARGE,
    REASON_UPLOADING,
    TAG,
    speech_track,
)
from src.domain.webvtt import CaptionRefusedError
from src.services.jobs.bound import bound_job_project
from src.services.library.video import captions, ffmpeg, job_common, transcript_link


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from src.clients.opentranscribe import OpenTranscribeClient
    from src.domain.webvtt import Cue
    from src.tasks.runtime.context import JobContext

logger = logging.getLogger(__name__)

ANALYSER_KIND: Final = repo.KIND
ANALYSER_NAME: Final = 'opentranscribe'
TRANSCRIPT_VERSION: Final = '1'
AUDIO_BITRATE: Final = '128k'
EXTRACT_TIMEOUT_S: Final = 480
"""The soft limit of the kind is 600 s; what is left after the child is the upload's own."""
AUDIO_FOLDER: Final = 'transcript'
AUDIO_NAME: Final = 'audio.m4a'


def audio_argv(container: str | None, audio_codec: str | None, src: Path, dst: Path) -> list[str]:
    """The ffmpeg argv that writes the first audio stream of ``src`` to ``dst`` (``.m4a``) and nothing else.

    No picture, subtitle or data stream and no metadata is written; the stream is copied when it is AAC and
    encoded to AAC otherwise.

    Raises:
        ffmpeg.InputRefusedError: the scan stored no container, or ``src`` is not absolute.
    """
    codec = ['-c:a', 'copy'] if audio_codec == 'aac' else ['-c:a', 'aac', '-b:a', AUDIO_BITRATE]
    return [
        '-y',
        *ffmpeg.input_args(container, src),
        '-vn',
        '-sn',
        '-dn',
        '-map',
        '0:a:0',
        '-map_metadata',
        '-1',
        *codec,
        str(dst),
    ]


def file_hash_of(project_id: uuid.UUID, image_id: uuid.UUID) -> str:
    """OpenProcessor's idempotency key for the video in OpenTranscribe: the hex SHA-256 of the two ids. It is
    not a content fingerprint: OpenTranscribe matches it among the same user's live files only, so a send
    repeated after a lost row finds the file instead of transcribing twice, and two videos with the same bytes in
    two libraries never share a file that one erasure would delete from under the other."""
    return hashlib.sha256(project_id.bytes + image_id.bytes).hexdigest()


class Db(Protocol):
    """The statements of one video of the bound project, each in its own short transaction."""

    async def video(self, image_id: uuid.UUID) -> repo.VideoRow | None: ...

    async def switch_on(self) -> bool: ...

    async def state(
        self, photo_key: int
    ) -> tuple[repo.LedgerRow | None, repo.SpeechRow | None]: ...

    async def set_ledger(self, photo_key: int, state: str, reason: str | None) -> None: ...

    async def begin_send(self, video: repo.VideoRow, file_id: str, reason: str) -> None:
        """Write the video's ``speech`` row for ``file_id`` with no cue, and set the ledger to
        ``pending``/``reason``, in one transaction."""

    async def store_track(
        self,
        video: repo.VideoRow,
        speech: repo.SpeechRow,
        vtt: str,
        cues: tuple[Cue, ...],
        language: str | None,
    ) -> None:
        """Write the track's file (when it has cues), then its row and cues and the ledger ``done``, then remove
        the file the row held before when it is no longer the row's."""


class Link(Protocol):
    async def usable(self) -> bool:
        """Whether OpenTranscribe is configured and the sweep last found it connected."""

    async def busy(self) -> bool:
        """Whether OpenTranscribe said a moment ago that it has no free place."""

    async def hold(self, seconds: int) -> None:
        """Record that it has none for ``seconds``."""

    async def refuse(self, code: str) -> None:
        """Record that OpenTranscribe refused this server (a refused sign-in or processing gate)."""


class Media(Protocol):
    def audio(self, video: repo.VideoRow) -> contextlib.AbstractAsyncContextManager[Path]:
        """The ``.m4a`` of the video's sound, removed on exit."""


@dataclass(frozen=True)
class Ports:
    project_id: uuid.UUID
    db: Db
    link: Link
    media: Media
    client: Callable[[], Any]
    """An awaitable of the delivery's :class:`~src.clients.opentranscribe.OpenTranscribeClient`; called only
    after every refusal that needs no connection."""


def _skipped(why: str) -> dict[str, Any]:
    return {'skipped': why}


async def _refusal(
    ports: Ports, video: repo.VideoRow, ledger: repo.LedgerRow | None
) -> dict[str, Any] | None:
    """The reasons to end before any request, each written to the ledger (a finished transcript is kept)."""
    done = ledger is not None and ledger.state == 'done'
    if video.locked:
        if not done:
            await ports.db.set_ledger(video.photo_key, 'skipped', REASON_LOCKED)
        return _skipped('the video is in a locked folder')
    if video.audio_codec is None:
        if not done:
            await ports.db.set_ledger(video.photo_key, 'skipped', REASON_NO_AUDIO)
        return _skipped('the video has no sound')
    if not await ports.link.usable():
        if ledger is None or (ledger.state == 'pending' and ledger.reason == REASON_NOT_CONNECTED):
            await ports.db.set_ledger(video.photo_key, 'pending', REASON_NOT_CONNECTED)
        return _skipped('OpenTranscribe is not connected')
    return None


async def _extract_failure(
    video: repo.VideoRow, ports: Ports, failure: JobFailedError
) -> dict[str, Any]:
    """A sound the server cannot read is no transcript to wait for; a full disk or a store that is down is tried
    again, so the failure goes on."""
    if failure.code in (
        'cancelled',
        'out_of_space',
        'timeout',
        'store_unavailable',
        'encoder_unavailable',
    ):
        raise failure
    await ports.db.set_ledger(video.photo_key, 'skipped', REASON_NO_AUDIO)
    return _skipped('the sound of the video cannot be read')


async def _prepare(
    ports: Ports, video: repo.VideoRow, client: OpenTranscribeClient, size: int, file_hash: str
) -> str | None:
    """Prepare the file and write its id; the id when its bytes are still to be sent, ``None`` when OpenTranscribe
    has them. A crash between the two leaves an empty file there, which the next prepare calls a duplicate."""
    stem = video.path.rsplit('/', 1)[-1].rsplit('.', 1)[0] or 'video'
    prepared = await client.prepare(
        filename=f'{stem}.m4a',
        file_size=size,
        content_type=CONTENT_TYPE,
        file_hash=file_hash,
        tag_names=[TAG],
    )
    held = await client.info(prepared.file_id) if prepared.is_duplicate else None
    to_send = held.awaits_upload if held is not None else not prepared.is_duplicate
    await ports.db.begin_send(
        video, prepared.file_id, REASON_UPLOADING if to_send else REASON_SUBMITTED
    )
    return prepared.file_id if to_send else None


async def _withdraw(client: OpenTranscribeClient, file_id: str) -> dict[str, Any]:
    """Erase a file that no row names: its video was erased here while the sound was being sent.

    Raises:
        JobFailedError: OpenTranscribe did not take the deletion; the message names the file, because nothing
            else does.
    """
    try:
        await client.delete(file_id)
        await client.purge(file_id)
    except TranscribeError as refused:
        raise JobFailedError(
            'transcript_recording_left',
            f'The video was erased while its sound was being sent, and OpenTranscribe did not delete the file '
            f'{file_id}: delete it there by hand.',
        ) from refused
    return {'gone': 'the video was erased while its sound was being sent'}


async def _wait_for_a_place(ports: Ports, video: repo.VideoRow) -> dict[str, Any]:
    """Leave the video to the sweep. The row says so, or a video older than the newest ones the sweep looks through
    for unsent videos would never be found again."""
    await ports.db.set_ledger(video.photo_key, 'pending', REASON_BUSY)
    return {'busy': 'OpenTranscribe has no free place'}


async def _send(ports: Ports, video: repo.VideoRow, file_id: str | None) -> dict[str, Any]:
    """Extract the sound and upload it: to ``file_id`` when an interrupted send left one that still waits for its
    bytes, else to a file prepared now."""
    client: OpenTranscribeClient = await ports.client()
    file_hash = file_hash_of(ports.project_id, video.image_id)
    if file_id is not None:
        held = await client.info(file_id)
        if held is None:
            file_id = None  # OpenTranscribe removes the record of an upload that failed
        elif not held.awaits_upload:
            await ports.db.set_ledger(video.photo_key, 'pending', REASON_SUBMITTED)
            return {'sent': 'the file was already in OpenTranscribe'}
    if file_id is None and await ports.link.busy():
        return await _wait_for_a_place(ports, video)
    try:
        async with ports.media.audio(video) as audio:
            if file_id is None:
                size = (await asyncio.to_thread(audio.stat)).st_size
                try:
                    file_id = await _prepare(ports, video, client, size, file_hash)
                except TranscribeBusyError as busy:
                    await ports.link.hold(busy.retry_after_s)
                    return await _wait_for_a_place(ports, video)
                if file_id is None:
                    return {'sent': 'the file was already in OpenTranscribe'}
            uploaded = await client.upload(file_id, audio, file_hash)
    except JobFailedError as failure:
        return await _extract_failure(video, ports, failure)
    except ffmpeg.InputRefusedError:
        await ports.db.set_ledger(video.photo_key, 'skipped', REASON_NO_AUDIO)
        return _skipped('the sound of the video cannot be read')
    if uploaded.file_id == file_id:
        await ports.db.set_ledger(video.photo_key, 'pending', REASON_SUBMITTED)
    elif await ports.db.video(video.image_id) is None:
        return await _withdraw(client, uploaded.file_id)
    else:
        await ports.db.begin_send(video, uploaded.file_id, REASON_SUBMITTED)
    return {'sent': 'the sound was uploaded'}


async def _read(
    ports: Ports,
    video: repo.VideoRow,
    speech: repo.SpeechRow,
    ledger: repo.LedgerRow | None,
) -> dict[str, Any]:
    """Ask OpenTranscribe where the file stands and, when it is finished, store its captions."""
    client: OpenTranscribeClient = await ports.client()
    done = ledger is not None and ledger.state == 'done'
    info = await client.info(speech.external_ref)
    if info is None:
        await ports.db.set_ledger(video.photo_key, 'done' if done else 'failed', REASON_DELETED)
        return {'gone': 'OpenTranscribe no longer holds the file'}
    if info.status in FILE_FAILED:
        if not done:
            await ports.db.set_ledger(video.photo_key, 'failed', REASON_FAILED)
        return {'failed': info.status}
    if info.status != FILE_COMPLETED:
        return {'waiting': info.status}
    captions = await client.captions(speech.external_ref)
    if captions is Captions.NOT_READY:
        return {'waiting': 'the captions are not ready'}
    try:
        track = speech_track('' if captions is Captions.NONE else captions)
    except CaptionRefusedError as refused:
        await ports.db.set_ledger(video.photo_key, 'done' if done else 'failed', REASON_FAILED)
        return {'failed': refused.reason}
    await ports.db.store_track(video, speech, track.vtt, track.cues, info.language)
    return {'stored': len(track.cues)}


async def _step(
    ports: Ports,
    video: repo.VideoRow,
    ledger: repo.LedgerRow | None,
    speech: repo.SpeechRow | None,
    *,
    refresh: bool,
) -> dict[str, Any]:
    failed = ledger is not None and ledger.state == 'failed'
    if failed and not refresh:
        return _skipped('the transcript failed; refresh it to send the sound again')
    held = ledger is not None and ledger.reason == REASON_BUSY
    if speech is None or failed or held:
        return await _send(ports, video, None)
    if ledger is not None and ledger.reason == REASON_UPLOADING:
        return await _send(ports, video, speech.external_ref)
    return await _read(ports, video, speech, ledger)


async def transcribe(ports: Ports, image_id: uuid.UUID, *, refresh: bool = False) -> dict[str, Any]:
    """Take the video one step further; the answer says which."""
    video = await ports.db.video(image_id)
    if video is None or video.trashed:
        return _skipped('the video is gone')
    if not await ports.db.switch_on():
        return _skipped('transcripts are off for this library')
    ledger, speech = await ports.db.state(video.photo_key)
    done = ledger is not None and ledger.state == 'done'
    if done and not refresh:
        return _skipped('already transcribed')

    async def fail(reason: str) -> None:
        """A finished transcript stays finished: only a new text replaces it. Its row is written again as it was,
        which moves its date, so the sweep reads it again in a week and not at the next refresh."""
        if ledger is not None and ledger.state == 'done':
            await ports.db.set_ledger(video.photo_key, 'done', ledger.reason)
        else:
            await ports.db.set_ledger(video.photo_key, 'failed', reason)

    refused = await _refusal(ports, video, ledger)
    if refused is not None:
        return refused
    try:
        return await _step(ports, video, ledger, speech, refresh=refresh)
    except (TranscribeUnreachableError, TranscribeNotConfiguredError):
        return {'unreachable': 'OpenTranscribe did not answer; the sweep tries again'}
    except TranscribeTooLargeError:
        await fail(REASON_TOO_LARGE)
    except TranscribeRefusedError as refusal:
        of_one_file = done and refusal.code == 'transcribe_not_allowed'
        if not of_one_file:
            await ports.link.refuse(refusal.code)
        if refusal.code == 'transcribe_not_allowed':
            await fail(REASON_NOT_ALLOWED)
    except TranscribeAnswerError:
        logger.warning('transcribe_answer image_id=%s', image_id)
        await fail(REASON_FAILED)
    return {'refused': True}


# --- the real ports --------------------------------------------------------------------------


class _Db:
    def __init__(self, ctx: JobContext, project: uuid.UUID, project_key: int, store: Any) -> None:
        self._ctx = ctx
        self._project = project
        self._project_key = project_key
        self._store = store

    async def video(self, image_id: uuid.UUID) -> repo.VideoRow | None:
        async with self._ctx.session() as session:
            return await repo.video_row(session, self._project, image_id)

    async def switch_on(self) -> bool:
        from src.services.library.settings import read_values

        async with self._ctx.session() as session:
            return (await read_values(session, self._project)).video_transcript

    async def state(self, photo_key: int) -> tuple[repo.LedgerRow | None, repo.SpeechRow | None]:
        async with self._ctx.session() as session:
            return await repo.ledger_row(session, photo_key), await repo.speech_row(
                session, photo_key
            )

    async def _analyser(self, session: Any) -> int:
        return await get_or_create_analyser(
            session,
            kind=ANALYSER_KIND,
            name=ANALYSER_NAME,
            version=TRANSCRIPT_VERSION,
            params={},
        )

    async def set_ledger(self, photo_key: int, state: str, reason: str | None) -> None:
        async with self._ctx.session() as session:
            await repo.set_ledger(
                session, self._project, photo_key, await self._analyser(session), state, reason
            )

    def _key(self, image_id: uuid.UUID, language: str | None) -> str:
        return captions.vtt_key(
            self._project_key, image_id, captions.caption_wire_id(image_id, 'speech', language)
        )

    async def _write(
        self,
        video: repo.VideoRow,
        file_id: str,
        language: str | None,
        cues: tuple[Cue, ...],
        ledger: tuple[str, str | None],
    ) -> str | None:
        """The row of the track and the ledger in one transaction; the key of the file the row held before and
        that is no longer served from (to be removed after the commit), else ``None``."""
        key = self._key(video.image_id, language)
        async with self._ctx.session() as session:
            tracks = await captions_repo.tracks_of(
                session, self._project, video.photo_key, min_cues=0
            )
            before = next((t for t in tracks if t.source == 'speech'), None)
            await captions_repo.write_track(
                session,
                self._project,
                video.photo_key,
                existing=before,
                source='speech',
                language=language,
                label=captions.track_label('speech', language),
                vtt_key=key,
                cues=cues,
                external_ref=file_id,
            )
            state, reason = ledger
            await repo.set_ledger(
                session,
                self._project,
                video.photo_key,
                await self._analyser(session),
                state,
                reason,
            )
        if before is not None and before.cue_count > 0 and (not cues or before.vtt_key != key):
            return before.vtt_key
        return None

    async def begin_send(self, video: repo.VideoRow, file_id: str, reason: str) -> None:
        stale = await self._write(video, file_id, None, (), ('pending', reason))
        if stale is not None:
            await asyncio.to_thread(self._store.delete_prefix, stale)

    async def store_track(
        self,
        video: repo.VideoRow,
        speech: repo.SpeechRow,
        vtt: str,
        cues: tuple[Cue, ...],
        language: str | None,
    ) -> None:
        if cues:
            await asyncio.to_thread(
                self._store.write_atomic, self._key(video.image_id, language), vtt.encode()
            )
        stale = await self._write(video, speech.external_ref, language, cues, ('done', None))
        if stale is not None:
            await asyncio.to_thread(self._store.delete_prefix, stale)


class _Media:
    def __init__(
        self, ctx: JobContext, project_key: int, store: job_common.Store, run: Callable[..., Any]
    ) -> None:
        self._ctx = ctx
        self._project_key = project_key
        self._store = store
        self._run = run

    @contextlib.asynccontextmanager
    async def audio(self, video: repo.VideoRow) -> AsyncIterator[Path]:
        folder = f'{video_keys.video_folder(self._project_key, video.image_id)}/{AUDIO_FOLDER}'
        part = self._store.reserve_path(f'{folder}/{AUDIO_NAME}')
        try:
            async with job_common.source_file(self._store, video.path, video.source_state) as src:
                argv = audio_argv(video.container, video.audio_codec, src, part)
                result = await asyncio.to_thread(
                    lambda: self._run(
                        argv, timeout_s=EXTRACT_TIMEOUT_S, cancelled=self._ctx.cancelled
                    )
                )
                if not result.ok:
                    raise job_common.failure(
                        ffmpeg.classify(
                            result.returncode,
                            result.stderr_tail,
                            result.timed_out,
                            result.cancelled,
                        )
                    )
                yield part
        finally:
            await asyncio.to_thread(job_common.drop_scratch_file, self._store, part)
            with contextlib.suppress(OSError):
                await asyncio.to_thread(self._store.delete_prefix, folder)


class _Link:
    async def usable(self) -> bool:
        return await transcript_link.link_usable()

    async def busy(self) -> bool:
        return await transcript_link.server_busy()

    async def hold(self, seconds: int) -> None:
        await transcript_link.hold_sends(seconds)

    async def refuse(self, code: str) -> None:
        await transcript_link.record_refusal(code)


CLIENT: Final = 'opentranscribe'


async def open_delivery_client() -> OpenTranscribeClient:
    """The client of this delivery (closed by the task wrapper with the other clients)."""
    return await transcript_link.open_client()


async def run_job(ctx: JobContext) -> dict[str, Any]:
    """Take the video ``params['image_id']`` names one step further (``params['refresh']`` asks to read a
    finished transcript again, or to send a failed video again)."""
    image_id = uuid.UUID(str(ctx.params['image_id']))
    refresh = str(ctx.params.get('refresh', '')).lower() == 'true'
    async with bound_job_project(ctx) as project:
        project_key = current_project_key()
        store = build_rooted_store(storage_root_paths())
        ports = Ports(
            project,
            _Db(ctx, project, project_key, store),
            _Link(),
            _Media(ctx, project_key, store, ffmpeg.run),
            lambda: ctx.client(CLIENT),
        )
        return await transcribe(ports, image_id, refresh=refresh)
