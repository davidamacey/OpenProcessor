"""What happens to a finished upload (``pre-finish``, plan ``docs/design/phone_async_ingest_plan.md`` sections 2, 3 and 6.1).

The hook keeps the bytes safely, writes down that the upload was accepted and answers the phone; it never analyses the
file. The front's ``adopt_upload`` moves the file into landing and reads it once for its SHA-256 and imohash (a SHA-256
that is not the one the phone declared is refused and the file removed), the front's ``keep`` links it into the store
under its content key, and one short transaction records the upload in ``phone_uploads`` and queues the job
``phone_upload_process`` that analyses it. The decode, the models, every derived write, a Live clip's stream facts and
a video's registration are that job's (``src/services/phone/upload_process.py``).

* an ``original`` the library already holds is a ``duplicate`` (its photo's id; no row, no job). Any other original is
  ``accepted`` under the id its content gives (``content_image_id`` of its imohash, or of its SHA-256 when another
  photo or accepted original holds the imohash's id with other bytes), and a repeat of the same bytes answers the same
  id and never a second row;
* a member (an edited render, its recipe, a Live clip) is ``member``: its row waits for its original when that is
  accepted and not stored yet, and is queued when the photo is stored. A member whose bytes the photo already holds
  writes nothing.

A 2xx means the bytes are in the store under their content key, their SHA-256 is the one declared, the server holds an
accepted-upload row under the answered id and processing is queued; it does not mean the photo is in the library. The
row, and the job's outbox entry, are written in one transaction under the original's hash lock, the recorder side of the
erasure protocol (``ingest_index._originals_gone``): an original an erasure forgot is kept again once, then refused
``storage_unavailable``, so no row ever names a bytes-less original.

tusd's ``post-finish`` cannot be the hand-off: it runs after tusd answered, cannot change the answer and is not retried
(https://tus.github.io/tusd/advanced-topics/hooks/), so a crash after the answer would lose a photo the phone believes
is safe. A database that is busy answers 503 ``storage_unavailable`` with ``Retry-After``; the phone sends the file
again and the content-addressed keep and the unique content key keep that from doubling anything.

The front is called with no database session open, except the one documented ``originals_present`` read under the
original's lock.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from sqlalchemy.exc import OperationalError, TimeoutError as PoolTimeoutError

from src.clients import photo_path
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.db.repos import phone_uploads as uploads
from src.db.repos.phone_devices import verify_rows
from src.db.repos.photos import lock_original_hashes
from src.db.session import async_session_factory, project_tx
from src.domain import phone_processing, phone_words
from src.domain.content_ref import ContentRef
from src.domain.wire_ids import to_uuid, to_wire
from src.services.accounts import AccountRefusalError, quota
from src.services.curation.ingest_dedup import resolve_stored_contents
from src.services.jobs.service import Outbox, start_job
from src.services.near_duplicates.content_key import content_image_id
from src.services.phone import backup
from src.services.phone.upload_admission import Admitted, member_admission, member_original
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import KeptFile
    from src.schemas.curation.phone import AdoptAnswer

logger = get_logger(__name__)

DRAIN_KIND: Final = 'phone_upload_process'
REQUESTER: Final = 'phone'
"""``jobs.requested_by`` of the drain a phone's upload starts."""
CONTENT_REFUSALS: Final = (phone_processing.FORMAT_UNDETECTED, phone_processing.PHOTO_TOO_LARGE)
"""The codes a failed row keeps when the file itself is at fault: the same bytes are refused again, with the same
words, and never queued a second time."""
_DB_BUSY = (OperationalError, PoolTimeoutError)


@dataclass(frozen=True)
class UploadOutcome:
    """The headers of the final response: the photo's wire id and one of ``accepted``, ``duplicate``, ``member``
    (``phone_words.UPLOAD_RESULTS``)."""

    image_id: str
    result: str

    def __post_init__(self) -> None:
        if self.result not in phone_words.UPLOAD_RESULTS:
            msg = f'{self.result!r} is not an answer of an upload'
            raise ValueError(msg)


class _OriginalGoneError(Exception):
    """The kept original is not in the store while its hash lock is held: an erasure forgot it."""


@dataclass(frozen=True)
class _Recorded:
    outcome: UploadOutcome
    queued: bool
    """A row is ``queued``: the drain must be started."""


async def _adopt(admitted: Admitted, path: str) -> AdoptAnswer:
    try:
        return await photo_path.get_photo_path_client().adopt_upload(
            admitted.project_key, path, admitted.facts.sha256
        )
    except PhotoPathRefusedError as exc:
        if exc.code == 'digest_mismatch':
            raise UploadRefusedError('digest_mismatch') from None
        # not_allowed, cross_device, not_found: the deployment, not the phone, is wrong
        logger.error('phone_upload_adopt_refused', code=exc.code)
        raise UploadRefusedError('storage_unavailable') from None
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        logger.warning('phone_upload_adopt_failed', error=type(exc).__name__)
        raise UploadRefusedError('storage_unavailable') from None


async def _precheck_quota(admitted: Admitted, size: int) -> None:
    """The owner's room, before the keep (the guarantee is the check of the photo's own commit)."""
    try:
        await quota.precheck_project(admitted.project_id, size)
    except AccountRefusalError:
        raise UploadRefusedError('quota_exceeded') from None


async def _keep(admitted: Admitted, adopted: AdoptAnswer) -> KeptFile:
    """Link the landed file into the store under its content key."""
    try:
        kept = (
            await photo_path.get_photo_path_client().keep(
                admitted.project_key, [adopted.landing_key]
            )
        )[0]
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        logger.warning('phone_upload_keep_failed', error=type(exc).__name__)
        raise UploadRefusedError('storage_unavailable') from None
    if isinstance(kept, PhotoPathError):
        logger.warning('phone_upload_keep_failed', kind=kept.kind)
        raise UploadRefusedError('storage_unavailable')
    return kept


async def _stored_in_the_store(admitted: Admitted, key: str) -> bool:
    """Whether the front finds the kept original; called under its hash lock, so an erasure that forgot it has
    committed and none can until this transaction ends."""
    try:
        answer = (
            await photo_path.get_photo_path_client().originals_present(admitted.project_key, [key])
        )[0]
    except (PhotoPathUnavailableError, PhotoPathCallError) as exc:
        logger.warning('phone_upload_lookup_failed', error=type(exc).__name__)
        raise UploadRefusedError('storage_unavailable') from None
    if isinstance(answer, PhotoPathError):
        logger.warning('phone_upload_lookup_failed', kind=answer.kind)
        raise UploadRefusedError('storage_unavailable')
    return answer


def _new_row(
    admitted: Admitted,
    adopted: AdoptAnswer,
    kept: KeptFile,
    *,
    image_id: uuid.UUID | None,
    state: str,
) -> uploads.NewUpload:
    facts = admitted.facts
    return uploads.NewUpload(
        device_key=admitted.device_key,
        role=facts.role,
        content_sha256=bytes.fromhex(adopted.sha256),
        imohash=adopted.imohash,
        size_bytes=adopted.size,
        kept_key=kept.key,
        extension=adopted.video_extension or '',
        image_id=image_id,
        of_image_id=None if facts.of is None else to_uuid(facts.of),
        local_ref=facts.local_ref,
        client_name=facts.name,
        state=state,
    )


async def _settle(
    session: AsyncSession,
    project: uuid.UUID,
    accepted: uploads.Accepted,
    *,
    again: str,
) -> uploads.UploadRow:
    """The row of a repeat. A live row is the work in flight and is left as it is. A failed row whose file is at
    fault is refused again with its stored sentence; any other failed row (the server could not finish it, the owner
    had no room) goes back to ``again`` and is tried a second time."""
    row = accepted.row
    if accepted.created or row.state != uploads.FAILED:
        return row
    if row.last_error_code in CONTENT_REFUSALS:
        raise UploadRefusedError(row.last_error_code, row.last_error_message)
    return await uploads.requeue_failed(session, project, row.upload_key, again)


async def _record_original(
    session: AsyncSession, admitted: Admitted, adopted: AdoptAnswer, kept: KeptFile, key: str
) -> _Recorded:
    """The row of an original, under the id its content gives (the imohash's, or the SHA-256's when a live original
    holds the imohash's id with other bytes)."""
    project = admitted.project_id
    for named in dict.fromkeys((key, adopted.sha256)):
        image_id = to_uuid(content_image_id(named))
        try:
            accepted = await uploads.accept(
                session,
                project,
                _new_row(admitted, adopted, kept, image_id=image_id, state=uploads.QUEUED),
            )
        except uploads.ImageIdTakenError:
            continue
        row = await _settle(session, project, accepted, again=uploads.QUEUED)
        return _Recorded(
            UploadOutcome(to_wire(row.image_id or image_id), 'accepted'),
            row.state == uploads.QUEUED,
        )
    raise UploadRefusedError('storage_unavailable')


async def _record_member(
    session: AsyncSession, admitted: Admitted, adopted: AdoptAnswer, kept: KeptFile
) -> _Recorded:
    """The row of a member. Taken under a share lock on its original's row, which that original's close takes for
    update, so a member is either released by that close or sees the original stored; none is stranded."""
    project = admitted.project_id
    facts = admitted.facts
    of = facts.of
    if of is None:
        raise UploadRefusedError('upload_original_unknown')
    photo_key = await member_original(session, project, of)
    sha = bytes.fromhex(adopted.sha256)
    if photo_key is not None:
        held = (await verify_rows(session, project, [to_uuid(of)])).get(to_uuid(of))
        if held is not None and backup.file_of(held, sha) is not None:
            return _Recorded(UploadOutcome(of, 'member'), queued=False)
    state = uploads.QUEUED if photo_key is not None else uploads.WAITING
    accepted = await uploads.accept(
        session, project, _new_row(admitted, adopted, kept, image_id=None, state=state)
    )
    row = await _settle(session, project, accepted, again=state)
    return _Recorded(UploadOutcome(of, 'member'), row.state == uploads.QUEUED)


async def _start_drain(session: AsyncSession, project: uuid.UUID, outbox: Outbox) -> None:
    """Queue the drain of the library's uploads. A drain that is live (409 ``job_busy``) already owns the row: it
    claims until none is due."""
    try:
        await start_job(session, DRAIN_KIND, project, outbox=outbox, requested_by=REQUESTER)
    except RequestRejectedError as exc:
        if not (isinstance(exc.detail, dict) and exc.detail.get('error') == 'job_busy'):
            raise


async def _record(
    admitted: Admitted, adopted: AdoptAnswer, kept: KeptFile, key: str
) -> UploadOutcome:
    """One transaction: the original's hash lock, the kept original is in the store, the row, the job. The drain's
    message is sent after the commit (a broker that refuses leaves the job ``queued`` for the reaper)."""
    project = admitted.project_id
    outbox = Outbox()
    try:
        async with async_session_factory()() as session:
            async with project_tx(session, project):
                await lock_original_hashes(session, admitted.project_key, [adopted.sha256])
                if not await _stored_in_the_store(admitted, kept.key):
                    raise _OriginalGoneError
                recorded = (
                    await _record_original(session, admitted, adopted, kept, key)
                    if admitted.facts.of is None
                    else await _record_member(session, admitted, adopted, kept)
                )
                if recorded.queued:
                    await _start_drain(session, project, outbox)
            await outbox.send(session, project)
    except _DB_BUSY as exc:
        logger.warning('phone_upload_record_busy', error=type(exc).__name__)
        raise UploadRefusedError('storage_unavailable') from None
    return recorded.outcome


async def accept_upload(admitted: Admitted, path: str) -> UploadOutcome:
    """Keep the finished file at ``path`` (tusd's own file) and record that it was accepted.

    Raises :class:`UploadRefusedError`: ``digest_mismatch``, ``quota_exceeded``, ``upload_original_unknown`` or
    ``upload_original_not_stored`` (a member whose original is gone or was refused), ``format_undetected`` or
    ``photo_too_large`` (the same bytes were refused before), or ``storage_unavailable`` (retry later).
    """
    facts = admitted.facts
    if facts.of is not None:
        await member_admission(admitted, facts.of)
    adopted = await _adopt(admitted, path)
    await _precheck_quota(admitted, adopted.size)
    kept = await _keep(admitted, adopted)
    key = adopted.imohash
    if facts.of is None:
        resolved = (
            await resolve_stored_contents(
                [ContentRef(adopted.size, adopted.imohash, adopted.sha256)]
            )
        )[0]
        if resolved.existing is not None:
            return UploadOutcome(resolved.existing['image_id'], 'duplicate')
        key = resolved.key
    try:
        return await _record(admitted, adopted, kept, key)
    except _OriginalGoneError:
        kept = await _keep(admitted, adopted)
    try:
        return await _record(admitted, adopted, kept, key)
    except _OriginalGoneError:
        logger.error('phone_upload_original_gone_twice')
        raise UploadRefusedError('storage_unavailable') from None
