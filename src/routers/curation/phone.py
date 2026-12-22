"""Curation router sub-module: the phone app's server side (the change feed, devices, backup checks and
the phone's media).

- ``GET    {L}/phone/config``               the upload address, limits, feed kinds and refusal sentences
- ``GET    {L}/phone/connect``              the address and library slug the web page draws as a QR code
- ``PUT    {L}/phone/devices/{device_id}``   a phone registers or reports (only its own key)
- ``GET    {L}/phone/devices``               the Phones list, most recently seen first
- ``DELETE {L}/phone/devices/{device_id}``   forget a phone: its rows deleted, its key ended (kept with
  ``keep_key=true``, which only the phone's own key may ask)
- ``POST   {L}/phone/backup/check``          which of these files the library holds (planning only)
- ``POST   {L}/phone/backup/verify``         whether each stored copy is safe (the only proof)
- ``GET    {L}/phone/photos/{image_id}/thumbnail|preview|original|members/{role}``  the photo's bytes,
  only inside the person's view (410 ``photo_withheld`` otherwise); ``original`` and the members answer one
  ``Range`` (RFC 9110 section 14: ``206``, ``416``, ``Accept-Ranges``) so a video plays by byte ranges

- ``POST   {L}/phone/photos/redaction``      what to draw over the thumbnails of up to 200 photos (hidden faces, plates)

- ``POST   {L}/phone/sync/stream``, ``POST`` and ``DELETE {L}/phone/sync/ack``  the change feed (lane L-SF)

Chapter 16's lanes append their routes here, each a thin adapter over one service function. The wire
models are in ``src/schemas/curation/phone.py``. ``{L}`` is ``/library`` under the bound project.

The feed's stream takes no ``DbSessionDep``. Its dependency opens the stream in one short transaction and
refuses there (404 ``device_not_found``, 422 ``sync_type_unknown``, 503 when the pool has no connection),
before the answer starts; the lines are then written from a generator, each page read in its own
transaction (``src/services/phone/feed.py``). FastAPI streams a generator route as ``application/jsonl``
(https://fastapi.tiangolo.com/tutorial/stream-json-lines/). Annotations are not postponed in this module:
FastAPI reads the body models and the stream's item type at runtime.

Assumed until chapter 13 joins this line (its ``Principal``, ``request_context`` and key service are not on
it yet): :func:`device_caller` and :class:`AccountsCredentials` are the only two places that name them.
At the join ``device_caller`` becomes ``PrincipalDep`` and the lazy imports become module imports.
"""

import datetime as dt
import uuid
from collections.abc import AsyncIterable
from typing import Annotated, Any, Literal

from fastapi import Depends, Query, Request, Response
from fastapi.responses import FileResponse
from starlette.types import Receive, Scope, Send

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathCallError, PhotoPathUnavailableError
from src.config.phone import PhoneSettings
from src.config.project_context import current_project, current_project_id, current_project_key
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.domain import phone_words as words
from src.routers.curation import images, library_photos
from src.routers.curation._api_error import api_error
from src.routers.curation._common import router
from src.routers.curation._common_models import CacheKeyQ
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._range_send import first_range_scope
from src.routers.curation._server_settings_dep import ServerSettingsDep
from src.routers.curation.sharing._pictures import send_download, send_picture
from src.routers.curation.sharing.scopes import AlbumScopeDep
from src.schemas.curation.phone import (
    DeviceId,
    DeviceReport,
    HintBatch,
    HintBatchAnswer,
    PhoneConfig,
    PhoneConnect,
    PhoneDevice,
    PhoneDevices,
    SyncAckRequest,
    SyncLine,
    SyncResetRequest,
    SyncStreamRequest,
)
from src.schemas.curation.phone_backup import (
    BackupCheckAnswer,
    BackupCheckRequest,
    VerifyAnswer,
    VerifyRequest,
)
from src.schemas.curation.phone_covers import PhoneCoverAnswer, PhoneCoverRequest
from src.schemas.curation.phone_titles import TitleDraftAnswer, TitleDraftBatch, TitleRequests
from src.services.curation.list_cursor import CursorError
from src.services.library.scope import require_library, require_unreserved_library
from src.services.phone import (
    acks,
    backup,
    config as phone_config,
    covers,
    devices,
    feed,
    hints,
    media,
    titles,
)


TAG = 'Phone'


def require_phone_library(_library: Annotated[None, Depends(require_library)] = None) -> None:
    """The dependency of every phone route: a library, and not the reserved built-in one."""
    require_unreserved_library()


LIBRARY = [Depends(require_phone_library)]
MAX_PAGE = 100
DEFAULT_PAGE = 50


async def _opened(body: SyncStreamRequest, request: Request) -> feed.Opened:
    principal: Any = getattr(request.state, 'principal', None)
    person = None if principal is None else principal.user_key
    return await feed.open_stream(current_project_id(), body, None, person)


@router.post('/library/phone/sync/stream', tags=[TAG], dependencies=LIBRARY)
async def phone_sync_stream(
    opened: Annotated[feed.Opened, Depends(_opened)],
) -> AsyncIterable[SyncLine]:
    """What changed since the device's last ack, one `SyncLine` per line (`application/jsonl`): each
    requested kind in the order asked, then `sync.complete.v1` whose acks move every checkpoint to the
    horizon. A photo, album or member the phone may not see (hidden, trashed, locked, kept out by a hide
    rule, gone) is a delete line. The only line is `sync.reset.v1` when the app asks for it or its
    checkpoints can no longer be continued (ahead of a restored database, below the pruned floor, a kind
    no longer served): the app clears its store and asks again. 404 `device_not_found`, 422
    `sync_type_unknown`."""
    async for line in feed.lines(opened):
        yield line


@router.post('/library/phone/sync/ack', status_code=204, tags=[TAG], dependencies=LIBRARY)
async def phone_sync_ack(body: SyncAckRequest) -> Response:
    """Store the last ack of each kind the app has saved. A checkpoint only moves forward: an ack sent
    twice, or an older one, changes nothing. 404 `device_not_found`, 422 `sync_type_unknown`."""
    await acks.post_acks(current_project_id(), body, None)
    return Response(status_code=204)


@router.delete('/library/phone/sync/ack', status_code=204, tags=[TAG], dependencies=LIBRARY)
async def phone_sync_reset(body: SyncResetRequest) -> Response:
    """Drop the device's checkpoints of these kinds (the app's own reset): its next stream of them
    starts from the beginning. 404 `device_not_found`."""
    await acks.drop_acks(current_project_id(), body, None)
    return Response(status_code=204)


def device_caller(request: Request) -> devices.DeviceCaller:
    """Who asks, from what the chapter 13 ``authenticate`` dependency put on the request."""
    principal: Any = getattr(request.state, 'principal', None)
    if principal is None or principal.user_key is None:
        raise api_error(401, 'credential_refused', words.REFUSAL_WORDS['credential_refused'])
    return devices.DeviceCaller(user_key=principal.user_key, api_key_id=principal.api_key_id)


CallerDep = Annotated[devices.DeviceCaller, Depends(device_caller)]


class AccountsCredentials:
    """:class:`~src.services.phone.devices.CredentialPort` over chapter 13's key service and audit."""

    def __init__(self, request: Request) -> None:
        self._request = request

    async def revoke(self, caller: devices.DeviceCaller, credential: uuid.UUID) -> None:
        from src.core.auth import request_context
        from src.services.accounts import api_keys

        try:
            await api_keys.revoke_key(caller.user_key, credential, request_context(self._request))
        except api_keys.KeyRequestError as exc:
            if (
                exc.code != 'key_not_found'
            ):  # ended already: the retry of a forget that stopped half way
                raise

    async def audit_forgotten(
        self, caller: devices.DeviceCaller, project: uuid.UUID, device_id: uuid.UUID
    ) -> None:
        from src.core.auth import request_context
        from src.services.accounts import audit

        await audit.record(
            'device_forgotten',
            'ok',
            request_context(self._request),
            subject_user_key=caller.user_key,
            project_id=project,
            detail={'device_id': str(device_id)},
        )


def credential_port(request: Request) -> devices.CredentialPort:
    return AccountsCredentials(request)


PortDep = Annotated[devices.CredentialPort, Depends(credential_port)]


@router.get('/library/phone/config', response_model=PhoneConfig, dependencies=LIBRARY, tags=[TAG])
async def get_phone_config(session: DbSessionDep, server: ServerSettingsDep) -> PhoneConfig:
    """What the app needs once it is connected: the upload address (from the server's settings, never the
    request's `Host`), the size limits, the feed kinds and page size, the default cache cap and the
    served sentence of every refusal it may show, and the kinds of reading the library keeps (a kind the
    server would drop is one the app does not read)."""
    project = current_project_id()
    async with project_tx(session, project):
        kinds = await hints.kept_kinds(session, project)
    return phone_config.phone_config(PhoneSettings.from_env(), server.phones, kinds)


@router.get('/library/phone/connect', response_model=PhoneConnect, dependencies=LIBRARY, tags=[TAG])
async def get_phone_connect() -> PhoneConnect:
    """The server address and the library slug, the payload of the QR code the web page draws. It holds no
    credential: the app connects through the sign-in flow."""
    return phone_config.phone_connect(PhoneSettings.from_env(), current_project().record.slug)


@router.put(
    '/library/phone/devices/{device_id}',
    response_model=PhoneDevice,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def put_phone_device(
    device_id: DeviceId, body: DeviceReport, caller: CallerDep, session: DbSessionDep
) -> PhoneDevice:
    """A phone registers itself or reports after a run: its counts, switches and last error. Only the
    key the phone connected with may write its row (404 `device_not_found` for any other)."""
    return await devices.report_device(
        session, current_project_id(), device_id, caller, body, now=dt.datetime.now(dt.UTC)
    )


@router.get('/library/phone/devices', response_model=PhoneDevices, dependencies=LIBRARY, tags=[TAG])
async def get_phone_devices(
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
) -> PhoneDevices:
    """The phones of the library, most recently seen first, each with served words for its state, and
    a served sentence while the feed is held back by a transaction left open on the server."""
    try:
        return await devices.list_devices(
            session, current_project_id(), cursor=cursor, limit=limit, now=dt.datetime.now(dt.UTC)
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.delete(
    '/library/phone/devices/{device_id}',
    response_model=PhoneDevice,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def delete_phone_device(
    device_id: DeviceId,
    caller: CallerDep,
    port: PortDep,
    session: DbSessionDep,
    keep_key: Annotated[bool, Query()] = False,
) -> PhoneDevice:
    """Forget a phone: its key is ended (its next request is a 401), its row and checkpoints are deleted
    and the act is audited. The photos it backed up stay. Answers the device that was forgotten.

    `keep_key=true` (change library) does the same but leaves the key working, so the phone can register in
    another library. Only the phone's own key may ask for it; a browser session or another key is answered
    404 `device_not_found` and nothing is deleted. It is the one write an archived or read-only library
    takes (every other is 409), so leaving such a library never leaves a row behind."""
    return await devices.forget_device(
        session,
        current_project_id(),
        device_id,
        caller,
        port,
        keep_key=keep_key,
        now=dt.datetime.now(dt.UTC),
    )


@router.post(
    '/library/phone/backup/check',
    response_model=BackupCheckAnswer,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def post_backup_check(
    body: BackupCheckRequest, caller: CallerDep, session: DbSessionDep
) -> BackupCheckAnswer:
    """Which of up to 1,000 files the library holds, by the content id the phone computed: `present` or
    `absent` for each, in the order asked. `present` is a plan, never a proof; only verify lets a phone
    delete."""
    return await backup.check(session, current_project_id(), caller, body)


@router.post(
    '/library/phone/backup/verify',
    response_model=VerifyAnswer,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def post_backup_verify(
    body: VerifyRequest, caller: CallerDep, session: DbSessionDep
) -> VerifyAnswer:
    """Prove the stored copies of up to 500 files: `kept` only when the library holds the photo, its
    SHA-256 equals the phone's and the stored original is there; else `missing`, `different` or
    `not_stored`. 503 `image_engine_unavailable` when the front cannot be asked."""
    try:
        return await backup.verify(
            session,
            current_project_id(),
            current_project_key(),
            caller,
            body,
            get_photo_path_client(),
        )
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        raise api_error(503, 'image_engine_unavailable', str(exc)) from exc


@router.post(
    '/library/phone/photos/redaction',
    response_model=PhoneCoverAnswer,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def post_phone_covers(body: PhoneCoverRequest, session: DbSessionDep) -> PhoneCoverAnswer:
    """What to draw over the thumbnails of up to 200 photos (422 above): each answer carries the `redact` boxes
    and `redact_pending` the photo's detail serves, read from the library's privacy settings now. A photo the
    phone may not see, or the library does not hold, answers `redact_pending`: the picture stays covered."""
    return await covers.read(session, current_project_id(), body)


@router.post(
    '/library/phone/hints', response_model=HintBatchAnswer, dependencies=LIBRARY, tags=[TAG]
)
async def post_phone_hints(
    body: HintBatch, caller: CallerDep, server: ServerSettingsDep
) -> HintBatchAnswer:
    """What the phone read in up to 200 photos (text, labels, a quality or aesthetics score), kept as a
    second opinion beside the server's own values. Photos outside the phone's view are dropped and counted.
    409 `hints_off` while the server does not keep them; 404 `device_not_found`."""
    return await hints.store(current_project_id(), body, caller.api_key_id, server.phones)


@router.get(
    '/library/phone/title_requests',
    response_model=TitleRequests,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def get_phone_title_requests(
    device_id: DeviceId, caller: CallerDep, server: ServerSettingsDep, cursor: CursorQ = None
) -> TitleRequests:
    """The memories that want a title draft from this phone (at most 50), each with its facts as words and
    the revision to send back with the draft. 409 `title_drafts_off`; 404 `device_not_found`."""
    try:
        return await titles.requests(
            current_project_id(), device_id, cursor, caller.api_key_id, server.phones
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc


@router.post(
    '/library/phone/title_drafts',
    response_model=TitleDraftAnswer,
    dependencies=LIBRARY,
    tags=[TAG],
)
async def post_phone_title_drafts(
    body: TitleDraftBatch, caller: CallerDep, server: ServerSettingsDep
) -> TitleDraftAnswer:
    """Up to 50 one-line title drafts, each kept as `offered` while its memory is still at the revision the
    phone read; the others come back in `refused` as `title_facts_changed`. A draft becomes a title only
    when the person uses it. 409 `title_drafts_off`; 404 `device_not_found`."""
    return await titles.store(current_project_id(), body, caller.api_key_id, server.phones)


class _FirstRange(Response):
    """A file answer that serves the first range of a multi-range request (RFC 9110 section 14.2 lets a
    server do so): a media element asks for one range and a client can never make the server build a
    multipart body. The store's own files are sent by the front, which serves one range."""

    def __init__(self, inner: Response) -> None:
        super().__init__()
        self._inner = inner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._inner(first_range_scope(scope), receive, send)


def _one_range(sent: Response) -> Response:
    """``sent`` as it is for a file of the store; a file read in place from a folder, one range only."""
    return _FirstRange(sent) if isinstance(sent, FileResponse) else sent


async def _in_view(session: DbSessionDep, image_id: str) -> None:
    await media.require_in_view(session, current_project_id(), image_id)


_WITHHELD: dict[int | str, dict[str, Any]] = {
    410: {'description': "the photo is outside the phone's view (`photo_withheld`)"}
}


@router.get(
    '/library/phone/photos/{image_id}/thumbnail',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_thumbnail(
    image_id: str,
    session: DbSessionDep,
    size: Annotated[
        int, Query(ge=32, le=512, description='Longest edge of the thumbnail, in pixels.')
    ] = 256,
    c: CacheKeyQ = None,
) -> Response:
    """The photo's thumbnail (the library's own, written once and kept), only while the photo is in the
    phone's view."""
    del c  # a cache key for the client: the picture is named by the photo
    await _in_view(session, image_id)
    return await images.image_thumbnail(image_id, session, size)


@router.get(
    '/library/phone/photos/{image_id}/preview',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_preview(
    image_id: str,
    session: DbSessionDep,
    c: CacheKeyQ = None,
) -> Response:
    """The photo's 1600 px preview (a video's poster), only while the photo is in the phone's view."""
    del c  # a cache key for the client: the picture is named by the photo
    await _in_view(session, image_id)
    return await library_photos.get_photo_preview(image_id)


@router.get(
    '/library/phone/photos/{image_id}/original',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_original(
    image_id: str,
    session: DbSessionDep,
    c: CacheKeyQ = None,
) -> Response:
    """The stored original, byte for byte (never a re-encode), answering one `Range` (`206`, `416`), only
    while the photo is in the phone's view. A video plays from this route by byte ranges."""
    del c  # a cache key for the client: the picture is named by the photo
    await _in_view(session, image_id)
    return _one_range(await images.image_file(image_id, session, None))


@router.get(
    '/library/phone/photos/{image_id}/members/{role}',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_member(
    image_id: str, role: Literal['motion', 'edited'], session: DbSessionDep
) -> Response:
    """The photo's Live Photo clip (`motion`) or edited copy (`edited`) as stored, answering one `Range`,
    only while the photo is in the phone's view."""
    await _in_view(session, image_id)
    return _one_range(await library_photos.get_member_file(image_id, role, 0))


@router.get(
    '/library/phone/shared/{share_id}/photos/{image_id}/thumbnail',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_shared_thumbnail(
    image_id: str,
    scope: AlbumScopeDep,
    size: Annotated[Literal[256, 512], Query()] = 256,
    c: CacheKeyQ = None,
) -> Response:
    """A photo of an album shared with the person at 256 or 512 pixels, the share's own picture (never the
    owner's route), only while the photo is shared now (410 `photo_withheld` otherwise)."""
    del c  # a cache key for the client: the picture is named by the photo
    await media.require_shared(scope, image_id)
    return await send_picture(scope, image_id, 'thumbnail', size=size)


@router.get(
    '/library/phone/shared/{share_id}/photos/{image_id}/preview',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_shared_preview(
    image_id: str, scope: AlbumScopeDep, c: CacheKeyQ = None
) -> Response:
    """The 1600 px preview of a photo of an album shared with the person, only while it is shared now."""
    del c  # a cache key for the client: the picture is named by the photo
    await media.require_shared(scope, image_id)
    return await send_picture(scope, image_id, 'preview')


@router.get(
    '/library/phone/shared/{share_id}/photos/{image_id}/download',
    response_class=Response,
    dependencies=LIBRARY,
    tags=[TAG],
    responses=_WITHHELD,
)
async def get_phone_shared_download(image_id: str, scope: AlbumScopeDep) -> Response:
    """A photo of an album shared with the person as a file, only when the share allows downloads (404
    otherwise): the original for `keep`, a stripped copy for any other choice."""
    await media.require_shared(scope, image_id)
    return await send_download(scope, image_id)


__all__ = ['TAG', 'phone_sync_ack', 'phone_sync_reset', 'phone_sync_stream', 'router']
