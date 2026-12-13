"""The three hooks of tusd that the phone upload service answers (chapter 16, lane L-UP).

* ``pre-create``: checks the credential, the library, the device, the part, the size and the quota
  before a byte is stored, and gives the upload its id ``<device_key>-<uuid4>``.
* ``pre-finish``: after the last byte and before tusd answers the phone: checks the credential again,
  keeps the file (the front's ``adopt_upload`` and ``keep``), records that the upload was accepted and queues the
  job that analyses it (``upload_accept.py``), then sets the final response's headers ``OP-Image-Id`` and
  ``OP-Result``. It never ingests: the answer comes within a fraction of a second whatever the engine is doing.
* ``post-terminate``: logged; tusd removes its own files.

tusd docs read: https://tus.github.io/tusd/advanced-topics/hooks/ (hook JSON, which response field
applies to which hook: ``ChangeFileInfo`` and ``RejectUpload`` to ``pre-create`` only, ``HTTPResponse`` to
``pre-create`` and ``pre-finish``; a non-2xx answer of the hook is an internal failure) and the tus 1.0
protocol https://tus.io/protocols/resumable-upload (creation, ``Upload-Length``, ``Upload-Metadata``).

A database session is never held across the front's adopt or keep call: each read or write opens its own short
transaction and closes it before the next call (the checks come first, the writes last).
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import TYPE_CHECKING, Final

from src.config.phone import processing_max_pending, upload_max_bytes
from src.core.logging import get_logger
from src.domain.account_words import ACCOUNT_REFUSALS
from src.schemas.curation.config_common import error_body
from src.schemas.curation.phone_upload_hooks import (
    HookFileInfoChanges,
    HookHTTPResponse,
    HookRequest,
    HookResponse,
)
from src.services.phone import upload_facts
from src.services.phone.upload_accept import accept_upload
from src.services.phone.upload_admission import (
    Binder,
    admit,
    member_admission,
    refuse_while_backlogged,
)
from src.services.phone.upload_refusal import UploadRefusedError, invalid_request


if TYPE_CHECKING:
    from src.services.accounts import AccountRefusalError
    from src.services.phone.upload_access import UploadAccess

logger = get_logger(__name__)

FINISH_BUDGET_S: Final = 80
"""The most ``pre-finish`` may take; below the ``-hooks-http-timeout`` of the compose service (90 s), so
tusd never gives up on a hook that is still working (a test reads both numbers)."""

PRE_CREATE: Final = 'pre-create'
PRE_FINISH: Final = 'pre-finish'
POST_TERMINATE: Final = 'post-terminate'


def _elapsed_ms(started: float) -> int:
    """Milliseconds since ``started`` (``time.monotonic``): the server's half of the time a phone waits for its
    last request."""
    return round((time.monotonic() - started) * 1000)


def _refused(error: UploadRefusedError, *, reject: bool) -> HookResponse:
    return HookResponse(http_response=error.to_http_response(), reject_upload=reject)


def _canonical_metadata(given: dict[str, str], facts: upload_facts.UploadFacts) -> dict[str, str]:
    """The client's own metadata with our facts under their canonical names (tusd replaces the whole
    map, and the client may have written the names in another case)."""
    ours = facts.as_metadata()
    taken = {name.lower() for name in ours}
    kept = {k: v for k, v in given.items() if k.lower() not in taken}
    return {**kept, **ours}


async def pre_create(
    hook: HookRequest, authorization: str | None, *, access: UploadAccess, bind: Binder
) -> HookResponse:
    """Admit or refuse a new upload before anything is stored."""
    upload = hook.event.upload
    try:
        facts = upload_facts.read_facts(hook.event.http_request.header, upload.metadata)
        size = upload.size
        if size is None or upload.size_is_deferred or size < 1:
            raise invalid_request('Upload-Length')
        admitted = await admit(authorization, facts, access=access, bind=bind)
        if size > upload_max_bytes():
            raise UploadRefusedError('upload_too_large')
        if facts.of is not None:
            await member_admission(admitted, facts.of)
        await refuse_while_backlogged(admitted, processing_max_pending())
        left = await access.bytes_left(admitted.principal, admitted.project_id)
        if left is not None and size > left:
            raise UploadRefusedError('quota_exceeded')
    except UploadRefusedError as error:
        logger.info('phone_upload_refused', hook=PRE_CREATE, code=error.code)
        return _refused(error, reject=True)
    return HookResponse(
        change_file_info=HookFileInfoChanges(
            id=f'{admitted.device_key}-{uuid.uuid4()}',
            metadata=_canonical_metadata(upload.metadata, facts),
        )
    )


async def pre_finish(
    hook: HookRequest,
    authorization: str | None,
    *,
    access: UploadAccess,
    bind: Binder,
) -> HookResponse:
    """Keep the finished file, record that it was accepted and answer the phone with the result in its headers."""
    started = time.monotonic()
    upload = hook.event.upload
    try:
        facts = upload_facts.read_facts({}, upload.metadata)
        admitted = await admit(authorization, facts, access=access, bind=bind)
        if upload.storage is None or not upload.storage.path:
            raise invalid_request('Storage.Path')
        try:
            async with asyncio.timeout(FINISH_BUDGET_S):
                outcome = await accept_upload(admitted, upload.storage.path)
        except TimeoutError:
            raise UploadRefusedError('storage_unavailable') from None
    except UploadRefusedError as error:
        logger.info(
            'phone_upload_refused',
            hook=PRE_FINISH,
            code=error.code,
            elapsed_ms=_elapsed_ms(started),
        )
        return _refused(error, reject=False)
    logger.info(
        'phone_upload_finished',
        role=facts.role,
        result=outcome.result,
        elapsed_ms=_elapsed_ms(started),
    )
    return HookResponse(
        http_response=HookHTTPResponse(
            header={'OP-Image-Id': outcome.image_id, 'OP-Result': outcome.result}
        )
    )


KEY_REFUSED_STATUSES: Final = (401, 403)


def sign_in_refusal(refused: AccountRefusalError, hook_type: str) -> HookResponse:
    """The hook answer for a call the app's sign-in check refused before the hook ran.

    A 401 or 403 means the forwarded key will never be taken (none, dead, not active, without ``upload``):
    the phone gets ``credential_refused``, the answer the service gives such a key itself. Any other refusal
    (429, 503) reaches the phone with its own status, body and ``Retry-After``."""
    reject = hook_type == PRE_CREATE
    if refused.status in KEY_REFUSED_STATUSES:
        return _refused(UploadRefusedError('credential_refused'), reject=reject)
    header = {'Content-Type': 'application/json'}
    if refused.retry_after is not None:
        header['Retry-After'] = str(refused.retry_after)
    body = {'detail': error_body(refused.code, ACCOUNT_REFUSALS[refused.code])}
    sent = HookHTTPResponse(status_code=refused.status, body=json.dumps(body), header=header)
    return HookResponse(http_response=sent, reject_upload=reject)


def post_terminate(hook: HookRequest) -> HookResponse:
    """tusd has removed the upload's files; nothing of ours is kept, so this is only logged."""
    logger.info('phone_upload_terminated', upload_id=hook.event.upload.id)
    return HookResponse()


async def handle_hook(
    hook: HookRequest,
    authorization: str | None,
    *,
    access: UploadAccess,
    bind: Binder,
) -> HookResponse:
    """Answer one hook; an event the service does not use (it is not enabled in compose) is ignored."""
    if hook.type == PRE_CREATE:
        return await pre_create(hook, authorization, access=access, bind=bind)
    if hook.type == PRE_FINISH:
        return await pre_finish(hook, authorization, access=access, bind=bind)
    if hook.type == POST_TERMINATE:
        return post_terminate(hook)
    logger.warning('phone_upload_hook_ignored', hook=hook.type)
    return HookResponse()
