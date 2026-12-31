"""The connection to the person's OpenTranscribe server and the duties of the two-minute sweep (chapter 14).

The connection is one per deployment, set in ``.env`` (``src/config/opentranscribe.py``), not a config-store
document: the password must never land in a revisioned, cloneable document. What the sweep last found out about it
is the deployment setting ``opentranscribe_link`` (state, code, when, which address and user, how many files are
still to delete there). Only the sweep and a refused sign-in write it; a page read never calls OpenTranscribe.

The one access token is shared by every worker through Valkey (``op:opentranscribe:token``), with a time to live
shorter than the token's own. Refresh tokens are not used: OpenTranscribe rotates them and revokes the whole
family when one is used twice, which two workers sharing one would do. A worker that finds no token signs in;
two that do at once both get a valid token.

After a refused sign-in nothing signs in again until the address or the user changes or an hour has passed, so a
wrong password never walks OpenTranscribe's lock-out (five failures lock the account).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from redis.exceptions import RedisError
from sqlalchemy.exc import SQLAlchemyError

from src.clients.opentranscribe import (
    FileInfo,
    OpenTranscribeClient,
    TranscribeAnswerError,
    TranscribeBusyError,
    TranscribeHeldError,
    TranscribeNotConfiguredError,
    TranscribeRefusedError,
    TranscribeUnreachableError,
)
from src.config.opentranscribe import PASSWORD_FILE_ENV, URL_ENV, USERNAME_ENV, TranscribeSettings
from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    config as config_repo,
    jobs as jobs_repo,
    library_video_reads as library_reads,
    settings as settings_repo,
    video_transcripts as repo,
)
from src.db.repos.analysers import get_or_create_analyser
from src.db.session import async_session_factory, project_tx
from src.domain.video_transcript import (
    FILE_FINISHED,
    LINK_RETRY_AFTER_S,
    LINK_STATES,
    LINK_WRITE_EVERY_S,
    MAX_QUEUED,
    MAX_SPEAKERS,
    READ_AGAIN_AFTER_S,
    REASON_STUCK,
    REASON_SUBMITTED,
    REFRESH_AFTER_S,
    REFRESH_PER_PROJECT,
    SEND_PER_SWEEP,
    STUCK_AFTER_S,
    SWEEP_BATCH,
    UNREACHABLE_BEFORE_STOP,
    TranscriptFacts,
    link_words,
    transcript_view,
)
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_video_analysis import (
    CaptionTrack,
    TranscriptState,
    VideoTranscript,
)
from src.services.config_store import documents
from src.services.jobs.service import start_job
from src.services.labeling.vlm_url_policy import (
    UrlSyntaxError,
    compute_locality,
    parse_endpoint_url,
    sends_images_externally,
)
from src.services.library.video.engine_state import analysis_running
from src.services.periodic.runner import start_job_or_busy
from src.services.resource_links import valkey_client


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.db.repos.erasure import JobRow

logger = logging.getLogger(__name__)

LINK_KEY: Final = 'opentranscribe_link'
TOKEN_KEY: Final = 'op:opentranscribe:token'
BUSY_KEY: Final = 'op:opentranscribe:busy'
JOB_KIND: Final = 'library_video_transcript'
JOB_LABEL: Final = 'Video transcript'
SWEEP_KIND: Final = 'library_video_transcript_sweep'
UPLOAD_STALE_S: Final = 300
"""An upload with no news this long is taken up again by the sweep."""
MISSING_CODES: Final = {USERNAME_ENV: 'missing_user', PASSWORD_FILE_ENV: 'missing_login'}
_SETTING_ATTEMPTS: Final = 3
_LINK_READ_ERRORS: Final = (TimeoutError, OSError, RuntimeError, SQLAlchemyError)


@dataclass(frozen=True)
class Link:
    """What the sweep last found out about the connection."""

    state: str
    code: str | None
    """Why it is refused or not configured; while connected, why OpenTranscribe refuses deletions, if it does."""
    checked_at: dt.datetime
    config_id: str
    transcripts_left: int = 0

    def __post_init__(self) -> None:
        if self.state not in LINK_STATES:
            raise ValueError(f'not a link state: {self.state!r}')

    def as_value(self) -> dict[str, Any]:
        return {
            'state': self.state,
            'code': self.code,
            'checked_at': self.checked_at.isoformat(),
            'config_id': self.config_id,
            'transcripts_left': self.transcripts_left,
        }

    @classmethod
    def from_value(cls, value: dict[str, Any]) -> Link:
        return cls(
            state=str(value['state']),
            code=value.get('code'),
            checked_at=dt.datetime.fromisoformat(value['checked_at']),
            config_id=str(value['config_id']),
            transcripts_left=int(value.get('transcripts_left', 0)),
        )


class ValkeyTokenCache:
    """The one access token of the deployment in Valkey (https://valkey.io/commands/set/, ``EX``). A Valkey that
    does not answer is a miss: the worker signs in itself."""

    async def get(self) -> str | None:
        client = valkey_client()
        try:
            value = await client.get(TOKEN_KEY)
        except (RedisError, OSError):
            return None
        finally:
            await client.aclose()
        return (
            None if value is None else (value.decode() if isinstance(value, bytes) else str(value))
        )

    async def set(self, token: str, ttl_s: int) -> None:
        client = valkey_client()
        try:
            await client.set(TOKEN_KEY, token, ex=ttl_s)
        except (RedisError, OSError):
            logger.warning('opentranscribe_token_not_cached')
        finally:
            await client.aclose()

    async def delete(self) -> None:
        client = valkey_client()
        try:
            await client.delete(TOKEN_KEY)
        except (RedisError, OSError):
            logger.warning('opentranscribe_token_not_dropped')
        finally:
            await client.aclose()


async def server_busy() -> bool:
    """Whether OpenTranscribe said within its ``Retry-After`` that it has no free place. A Valkey that does not
    answer is a no: the job asks OpenTranscribe itself."""
    client = valkey_client()
    try:
        return bool(await client.exists(BUSY_KEY))
    except (RedisError, OSError):
        return False
    finally:
        await client.aclose()


async def hold_sends(seconds: int) -> None:
    """Let no job of the deployment extract a sound for ``seconds``: it would find no place either."""
    client = valkey_client()
    try:
        await client.set(BUSY_KEY, '1', ex=seconds)
    except (RedisError, OSError):
        logger.warning('opentranscribe_hold_not_stored')
    finally:
        await client.aclose()


def check_local(url: str) -> None:
    """Refuse an address that is not on this server or the person's own network: the sound is sent to no other
    host (a name that resolves to a public address counts as one, and so does a name that does not resolve).

    Raises:
        TranscribeRefusedError: ``transcribe_url_remote``.
    """
    try:
        parse_endpoint_url(url)
    except UrlSyntaxError:
        raise TranscribeRefusedError('transcribe_url_remote') from None
    if sends_images_externally(compute_locality(url)):
        raise TranscribeRefusedError('transcribe_url_remote')


async def open_client(
    settings: TranscribeSettings | None = None,
    cache: Any = None,
    *,
    transport: Any = None,
) -> OpenTranscribeClient:
    """The client of this deployment's OpenTranscribe, after the checks that need no request.

    Only the address is needed to open it: a worker with no password (the media workers) sends with the token the
    sweep keeps in Valkey, and the client itself names the missing user or password when it must sign in.

    Raises:
        TranscribeNotConfiguredError: the address is not set.
        TranscribeRefusedError: ``transcribe_url_remote``: the address is not local.
    """
    found = settings if settings is not None else TranscribeSettings.from_env()
    if not found.configured:
        raise TranscribeNotConfiguredError(URL_ENV)
    await asyncio.to_thread(check_local, found.url)
    return OpenTranscribeClient(
        found, cache if cache is not None else ValkeyTokenCache(), transport=transport
    )


# --- the link row ----------------------------------------------------------------------------


async def read_link() -> Link | None:
    """The stored link, or ``None`` before the first sweep."""
    async with documents.tx('read the OpenTranscribe link') as session:
        row = await config_repo.get_deployment_setting(session, LINK_KEY)
    return None if row is None or not row.value else Link.from_value(dict(row.value))


async def write_link(link: Link) -> None:
    """Store the link (optimistic: a concurrent writer is read again and its value replaced)."""
    for _ in range(_SETTING_ATTEMPTS):
        async with documents.tx('write the OpenTranscribe link') as session:
            current = await config_repo.get_deployment_setting(session, LINK_KEY)
            try:
                await config_repo.put_deployment_setting(
                    session,
                    key=LINK_KEY,
                    value=link.as_value(),
                    expected_revision=current.revision if current else None,
                )
            except config_repo.RevisionConflictError:
                continue
            return
    raise config_repo.RevisionConflictError(None)


def link_state_of(settings: TranscribeSettings) -> tuple[str, str | None] | None:
    """``('not_configured', code)`` when the settings are incomplete, else ``None``."""
    missing = settings.missing()
    if missing is None:
        return None
    return 'not_configured', MISSING_CODES.get(missing)


def should_write(old: Link | None, new: Link, now: dt.datetime) -> bool:
    """Write the link when its meaning changed, or when its ``checked_at`` is older than the write interval."""
    if old is None:
        return True
    changed = (old.state, old.code, old.config_id) != (new.state, new.code, new.config_id)
    return changed or (now - old.checked_at).total_seconds() > LINK_WRITE_EVERY_S


def refusal_stands(old: Link | None, settings: TranscribeSettings, now: dt.datetime) -> bool:
    """Whether a refused sign-in is still waiting out its hour: same address and user, less than an hour ago."""
    return (
        old is not None
        and old.state == 'refused'
        and old.config_id == settings.config_id
        and (now - old.checked_at).total_seconds() < LINK_RETRY_AFTER_S
    )


async def probe(
    settings: TranscribeSettings,
    old: Link | None,
    now: dt.datetime,
    *,
    opener: Callable[..., Any] = open_client,
) -> tuple[Link, OpenTranscribeClient | None]:
    """Find out whether OpenTranscribe can be used now: the settings, a local address, its readiness, a sign-in.

    Returns the new link and, when it is ``connected``, the open client (the caller closes it). A refusal that
    is still waiting out its hour is returned unchanged, with no request and no sign-in.
    """
    config_id = settings.config_id
    incomplete = link_state_of(settings)
    if incomplete is not None:
        return Link(incomplete[0], incomplete[1], now, config_id, _left(old)), None
    if refusal_stands(old, settings, now):
        assert old is not None
        return old, None
    client: OpenTranscribeClient | None = None
    try:
        client = await opener(settings)
        if not await client.ready():
            result = Link('unreachable', None, now, config_id, _left(old))
        else:
            await client.authenticate()
            return Link(
                'connected', _delete_note(old, config_id), now, config_id, _left(old)
            ), client
    except TranscribeRefusedError as refused:
        result = Link('refused', refused.code, now, config_id, _left(old))
    except TranscribeUnreachableError:
        result = Link('unreachable', None, now, config_id, _left(old))
    if client is not None:
        await client.aclose()
    return result, None


def _delete_note(old: Link | None, config_id: str) -> str | None:
    """What a connected link says about refused deletions, kept until the sweep has asked again: a readiness check
    learns nothing about it. A new address, user or token starts with none."""
    if old is None or old.state != 'connected' or old.config_id != config_id:
        return None
    return old.code


def _left(old: Link | None) -> int:
    return 0 if old is None else old.transcripts_left


async def record_refusal(code: str, *, now: dt.datetime | None = None) -> None:
    """A refused sign-in or processing gate met by a job: the link becomes ``refused`` until the hour passes or
    the address or user changes."""
    settings = TranscribeSettings.from_env()
    moment = now if now is not None else dt.datetime.now(dt.UTC)
    old = await read_link()
    await write_link(Link('refused', code, moment, settings.config_id, _left(old)))


async def link_usable() -> bool:
    """Whether OpenTranscribe is configured and the sweep last found it connected."""
    settings = TranscribeSettings.from_env()
    if not settings.configured:
        return False
    link = await read_link()
    return link is not None and link.state == 'connected' and link.config_id == settings.config_id


# --- the duties of the sweep, per project ----------------------------------------------------


def _hour(now: dt.datetime) -> str:
    return now.astimezone(dt.UTC).strftime('%Y%m%d%H')


async def _analyser(session: Any) -> int:
    return await get_or_create_analyser(
        session, kind=repo.KIND, name='opentranscribe', version='1', params={}
    )


async def poll_waiting(
    project_id: uuid.UUID,
    client: OpenTranscribeClient,
    now: dt.datetime,
    deadline: float,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Ask OpenTranscribe about the files sent and not answered, oldest first, one after another, and start the
    video's job for each one that is finished or gone. A file waiting more than 48 hours fails (``ot_stuck``).
    The job's key changes every :data:`READ_AGAIN_AFTER_S`: a job that found the captions not ready has ended, and
    with an unchanged key it would be handed back finished instead of a new one. Two are never live at once (the
    kind is exclusive per video), and the 48 hours, which a read that found nothing does not move, end the asking.
    At most :data:`SWEEP_BATCH` files, and none once ``clock()`` has passed ``deadline`` (the sweep's poll
    budget, :data:`SWEEP_POLL_BUDGET_S`, counted from its start). A file that cannot be asked about is passed
    over (it stays waiting); a refused sign-in or a request to slow down ends the asking, and so does a server
    that did not answer about :data:`UNREACHABLE_BEFORE_STOP` files in a row and does not say it is ready
    (raises :class:`TranscribeUnreachableError`). Returns the jobs started."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        waiting = await repo.waiting(session, project_id, SWEEP_BATCH)
    started = unreachable = 0
    for item in waiting:
        if clock() >= deadline:
            break
        if (now - item.updated_at).total_seconds() > STUCK_AFTER_S:
            await _fail_stuck(project_id, item.photo_key)
            continue
        try:
            info = await _file_info(client, item.external_ref)
        except (TranscribeAnswerError, TranscribeHeldError, TranscribeUnreachableError) as exc:
            if isinstance(exc, TranscribeBusyError):
                raise
            unreachable = unreachable + 1 if isinstance(exc, TranscribeUnreachableError) else 0
            if unreachable >= UNREACHABLE_BEFORE_STOP:
                # A few files the server cannot serve answer like a lost server: its own word tells them apart.
                if not await client.ready():
                    raise
                unreachable = 0
            logger.warning(
                'opentranscribe_file_not_read image_id=%s error=%s',
                item.image_id,
                type(exc).__name__,
            )
            continue
        unreachable = 0
        status = 'gone' if info is None else info.status
        if info is not None and status not in FILE_FINISHED:
            continue
        slot = int(now.timestamp()) // READ_AGAIN_AFTER_S
        key = f'{JOB_KIND}:{item.image_id}:{item.external_ref}:{status}:{slot}'
        if await start_job_or_busy(
            project_id, JOB_KIND, key, params={'image_id': str(item.image_id)}
        ):
            started += 1
    return started


async def _file_info(client: OpenTranscribeClient, file_id: str) -> FileInfo | None:
    """:meth:`~src.clients.opentranscribe.OpenTranscribeClient.info`, where a refusal of this one file (403) is an
    answer that cannot be used and not a refusal of this server."""
    try:
        return await client.info(file_id)
    except TranscribeRefusedError as refused:
        if refused.code != 'transcribe_not_allowed':
            raise
        raise TranscribeAnswerError('this file may not be read') from refused


async def _fail_stuck(project_id: uuid.UUID, photo_key: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project_id):
        await repo.set_ledger(
            session, project_id, photo_key, await _analyser(session), 'failed', REASON_STUCK
        )


async def _queue_unsent(project_id: uuid.UUID, image_id: uuid.UUID, now: dt.datetime) -> bool:
    """Start the job of a video still to send; ``False`` when it has one already, live or of this hour."""
    key = f'{JOB_KIND}:{image_id}:retry:{_hour(now)}'
    params = {'image_id': str(image_id)}
    return await start_job_or_busy(project_id, JOB_KIND, key, params=params, new_only=True)


async def queue_unsent(project_id: uuid.UUID, now: dt.datetime) -> int:
    """Start the job of the analysed videos that have no transcript row yet, or wait for the connection, or whose
    upload was interrupted: those among the newest videos first, then those among the next :data:`SWEEP_BATCH`
    further down the library (``transcripts_before``, a machine key, which moves past the videos taken and starts
    again from the top after the oldest), so every video is reached in time and a tick costs the same in any
    library size. It only fills the library's queue of this job kind up to :data:`MAX_QUEUED`, and queues
    nothing while :data:`SEND_PER_SWEEP` videos wait for a free place: a server with no place to give gets no
    more. Returns the jobs started."""
    from src.services.library.settings import read_values

    stale = now - dt.timedelta(seconds=UPLOAD_STALE_S)
    async with async_session_factory()() as session, project_tx(session, project_id):
        held = await repo.held(session, project_id, SEND_PER_SWEEP)
        live = await session.run_sync(
            lambda sync: jobs_repo.active_param_values(sync, JOB_KIND, 'image_id')
        )
        room = MAX_QUEUED - len(live)
        if room <= 0 or len(held) >= SEND_PER_SWEEP:
            return 0
        before = (await read_values(session, project_id)).transcripts_before
        rows = await repo.to_send(session, project_id, stale, SWEEP_BATCH)
        older, after = await repo.unsent_below(session, project_id, before, SWEEP_BATCH)
    started = 0
    for _, image_id in rows:
        if started == room:
            break
        started += await _queue_unsent(project_id, image_id, now)
    reached = before
    for video_key, image_id in older:
        if started == room:
            break
        started += await _queue_unsent(project_id, image_id, now)
        reached = video_key
    else:
        reached = after
    if reached != before:
        async with async_session_factory()() as session, project_tx(session, project_id):
            await settings_repo.merge_library_keys(
                session, project_id, {'transcripts_before': reached}, by=SWEEP_KIND
            )
    return started


async def queue_held(project_id: uuid.UUID, now: dt.datetime) -> int:
    """Start the job of up to :data:`SEND_PER_SWEEP` videos OpenTranscribe had no free place for, newest first. The
    key carries the minute: a place frees whenever a file is finished, so every sweep asks again. Returns the jobs
    started."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        rows = await repo.held(session, project_id, SEND_PER_SWEEP)
    minute = now.astimezone(dt.UTC).strftime('%Y%m%d%H%M')
    started = 0
    for _, image_id in rows:
        key = f'{JOB_KIND}:{image_id}:busy:{minute}'
        if await start_job_or_busy(project_id, JOB_KIND, key, params={'image_id': str(image_id)}):
            started += 1
    return started


async def queue_refreshes(project_id: uuid.UUID, now: dt.datetime) -> int:
    """Start a refresh for the transcripts read more than a week ago (speakers may have been named in
    OpenTranscribe since), at most :data:`REFRESH_PER_PROJECT` of them, by ``caption_key``."""
    before = now - dt.timedelta(seconds=REFRESH_AFTER_S)
    started, after = 0, 0
    while started < REFRESH_PER_PROJECT:
        async with async_session_factory()() as session, project_tx(session, project_id):
            page = await repo.to_refresh(
                session, project_id, after, before, min(SWEEP_BATCH, REFRESH_PER_PROJECT - started)
            )
        if not page:
            break
        for caption_key, image_id in page:
            key = f'{JOB_KIND}:{image_id}:refresh:{now.date().isoformat()}'
            params = {'image_id': str(image_id), 'refresh': 'true'}
            if await start_job_or_busy(project_id, JOB_KIND, key, params=params):
                started += 1
            after = caption_key
    return started


async def pending_transcript_rows(project_id: uuid.UUID) -> list[JobRow]:
    """The erasure rows of the project that still hold OpenTranscribe files to delete."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        return await repo.pending_rows(session, project_id, SWEEP_BATCH)


# --- what a page and the health report say -----------------------------------------------------


async def read_transcript(session: Any, project_id: uuid.UUID, photo_key: int) -> VideoTranscript:
    """Where a video's transcript stands, in served words: its ledger row, whether its ``speech`` row names a
    file, whether it was analysed, the library's switch, the settings and the link the sweep last stored. Reads only; it never calls
    OpenTranscribe."""
    from src.services.library.settings import read_values

    switch_on = (await read_values(session, project_id)).video_transcript
    settings = TranscribeSettings.from_env()
    row = await repo.detail_row(session, photo_key)
    stored = await read_link() if settings.configured else None
    current = stored if stored is not None and stored.config_id == settings.config_id else None
    state, words = transcript_view(
        TranscriptFacts(
            switch_on=switch_on,
            configured=settings.configured,
            link_state=None if current is None else current.state,
            link_code=None if current is None else current.code,
            ledger_state=row.ledger_state,
            ledger_reason=row.ledger_reason,
            speech_row=row.speech_row,
            analysis_missing=not row.analysed and not await analysis_running(),
        )
    )
    return VideoTranscript(state=cast('TranscriptState', state), words=words)


async def with_speakers(
    session: Any, photo_key: int, tracks: list[CaptionTrack]
) -> list[CaptionTrack]:
    """The tracks with the speaker names of a ``speech`` track (in order of first speech, at most
    :data:`MAX_SPEAKERS`); one read for all of the video's transcript, none when it has no such track."""
    if not any(t.source == 'speech' for t in tracks):
        return tracks
    names = await repo.speakers(session, photo_key, MAX_SPEAKERS)
    return [t.model_copy(update={'speakers': names}) if t.source == 'speech' else t for t in tracks]


TRANSCRIPT_PROBLEMS: Final = {
    'off': 'transcript_off',
    'not_connected': 'transcript_not_connected',
    'no_audio': 'transcript_no_audio',
}
"""The error a refresh answers for a state that has nothing to read or send again."""


async def refresh(project_id: uuid.UUID, image_id: uuid.UUID) -> JobRefWire:
    """Read a transcript now (a finished one again, speakers named in OpenTranscribe since; or one whose sound is
    there and whose captions were not ready), send a failed video's sound again, or send that of an analysed video
    never sent: the answer is the video's job.

    Raises:
        RequestRejectedError: 404 ``video_not_found`` (no such video in this library, in its trash or in the
            locked folder: the one resolver of the video routes); 409 ``transcript_busy`` while the sound
            is being sent, or waits for its analysis, the connection or a free place; 409 ``transcript_off`` / ``transcript_not_connected`` /
            ``transcript_no_audio`` with the served words when there is nothing to do.
    """
    async with async_session_factory()() as session, project_tx(session, project_id):
        video = await library_reads.video_by_image_id(session, project_id, image_id)
        if video is None:
            raise RequestRejectedError(404, {'error': 'video_not_found'})
        shown = await read_transcript(session, project_id, video['photo_key'])
        row = await repo.detail_row(session, video['photo_key'])
    sent = row.ledger_reason == REASON_SUBMITTED
    never_sent = row.ledger_state is None and row.analysed
    if (shown.state == 'waiting' and not never_sent) or (
        shown.state == 'transcribing' and not sent
    ):
        raise RequestRejectedError(409, {'error': 'transcript_busy', 'message': shown.words})
    if shown.state in TRANSCRIPT_PROBLEMS:
        raise RequestRejectedError(
            409, {'error': TRANSCRIPT_PROBLEMS[shown.state], 'message': shown.words}
        )
    minute = dt.datetime.now(dt.UTC).strftime('%Y%m%d%H%M')
    async with async_session_factory()() as session:
        started = await start_job(
            session,
            JOB_KIND,
            project_id,
            params={'image_id': str(image_id), 'refresh': 'true'},
            requested_by='api',
            idempotency_key=f'{JOB_KIND}:{image_id}:refresh:{minute}',
        )
    return JobRefWire(kind=JOB_KIND, kind_label=JOB_LABEL, id=str(started.job.id), label=JOB_LABEL)


async def health_entry() -> dict[str, Any]:
    """The ``services.opentranscribe`` entry of the readiness report: informational, it never changes
    readiness (OpenTranscribe is optional) and never calls OpenTranscribe."""
    settings = TranscribeSettings.from_env()
    if not settings.configured:
        return {
            'configured': False,
            'state': 'not_configured',
            'detail': link_words('not_configured', None),
            'checked_at': None,
            'transcripts_left': 0,
        }
    try:
        stored = await read_link()
    except _LINK_READ_ERRORS as exc:
        return {
            'configured': True,
            'state': 'unknown',
            'detail': f'link state unknown: {type(exc).__name__}',
            'checked_at': None,
            'transcripts_left': 0,
        }
    if stored is None or stored.config_id != settings.config_id:
        return {
            'configured': True,
            'state': 'unknown',
            'detail': 'Not checked yet.',
            'checked_at': None,
            'transcripts_left': 0,
        }
    return {
        'configured': True,
        'state': stored.state,
        'detail': link_words(stored.state, stored.code),
        'checked_at': stored.checked_at.isoformat(),
        'transcripts_left': stored.transcripts_left,
    }
