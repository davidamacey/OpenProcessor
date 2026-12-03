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
from typing import TYPE_CHECKING, Any, Final

from redis.exceptions import RedisError

from src.clients.opentranscribe import (
    OpenTranscribeClient,
    TranscribeNotConfiguredError,
    TranscribeRefusedError,
    TranscribeUnreachableError,
)
from src.config.opentranscribe import PASSWORD_ENV, USERNAME_ENV, TranscribeSettings
from src.db.repos import config as config_repo, video_transcripts as repo
from src.db.repos.analysers import get_or_create_analyser
from src.db.session import async_session_factory, project_tx
from src.domain.video_transcript import (
    FILE_FINISHED,
    LINK_RETRY_AFTER_S,
    LINK_STATES,
    LINK_WRITE_EVERY_S,
    REASON_STUCK,
    REFRESH_AFTER_S,
    REFRESH_PER_PROJECT,
    STUCK_AFTER_S,
    SWEEP_BATCH,
)
from src.services.config_store import documents
from src.services.labeling.vlm_url_policy import (
    UrlSyntaxError,
    compute_locality,
    parse_endpoint_url,
    sends_images_externally,
)
from src.services.periodic.runner import start_job_or_busy
from src.services.resource_links import valkey_client


if TYPE_CHECKING:
    from collections.abc import Callable

    from src.db.repos.erasure import JobRow

logger = logging.getLogger(__name__)

LINK_KEY: Final = 'opentranscribe_link'
TOKEN_KEY: Final = 'op:opentranscribe:token'
JOB_KIND: Final = 'library_video_transcript'
SWEEP_KIND: Final = 'library_video_transcript_sweep'
UPLOAD_STALE_S: Final = 300
"""An upload with no news this long is taken up again by the sweep."""
MISSING_CODES: Final = {USERNAME_ENV: 'missing_user', PASSWORD_ENV: 'missing_login'}
_SETTING_ATTEMPTS: Final = 3


@dataclass(frozen=True)
class Link:
    """What the sweep last found out about the connection."""

    state: str
    code: str | None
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

    Raises:
        TranscribeNotConfiguredError: the address, user or password is not set.
        TranscribeRefusedError: ``transcribe_url_remote``: the address is not local.
    """
    found = settings if settings is not None else TranscribeSettings.from_env()
    missing = found.missing()
    if missing is not None:
        raise TranscribeNotConfiguredError(missing)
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
            return Link('connected', None, now, config_id, _left(old)), client
    except TranscribeRefusedError as refused:
        result = Link('refused', refused.code, now, config_id, _left(old))
    except TranscribeUnreachableError:
        result = Link('unreachable', None, now, config_id, _left(old))
    if client is not None:
        await client.aclose()
    return result, None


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
    At most :data:`SWEEP_BATCH` files, and none once ``clock()`` has passed ``deadline`` (the sweep's poll
    budget, :data:`SWEEP_POLL_BUDGET_S`, counted from its start). Returns the jobs started."""
    async with async_session_factory()() as session, project_tx(session, project_id):
        waiting = await repo.waiting(session, project_id, SWEEP_BATCH)
    started = 0
    for item in waiting:
        if clock() >= deadline:
            break
        if (now - item.updated_at).total_seconds() > STUCK_AFTER_S:
            await _fail_stuck(project_id, item.photo_key)
            continue
        info = await client.info(item.external_ref)
        status = 'gone' if info is None else info.status
        if info is not None and status not in FILE_FINISHED:
            continue
        key = f'{JOB_KIND}:{item.image_id}:{item.external_ref}:{status}'
        if await start_job_or_busy(
            project_id, JOB_KIND, key, params={'image_id': str(item.image_id)}
        ):
            started += 1
    return started


async def _fail_stuck(project_id: uuid.UUID, photo_key: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project_id):
        await repo.set_ledger(
            session, project_id, photo_key, await _analyser(session), 'failed', REASON_STUCK
        )


async def queue_unsent(project_id: uuid.UUID, now: dt.datetime) -> int:
    """Start the job of up to :data:`SWEEP_BATCH` analysed videos that have no transcript row yet, or wait for
    the connection, or whose upload was interrupted. Returns the jobs started."""
    stale = now - dt.timedelta(seconds=UPLOAD_STALE_S)
    async with async_session_factory()() as session, project_tx(session, project_id):
        rows = await repo.to_send(session, project_id, 0, stale, SWEEP_BATCH)
    started = 0
    for _, image_id in rows:
        key = f'{JOB_KIND}:{image_id}:retry:{_hour(now)}'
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
