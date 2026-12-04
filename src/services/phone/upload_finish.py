"""What happens to a finished upload (``pre-finish``, INTERFACE section 7 item 3).

The front's ``adopt_upload`` moves the file into the landing folder and reads it once for its SHA-256
and imohash, refusing it (and removing it) when the SHA-256 is not the one the phone declared. Then:

* an ``original`` is ingested through ``ingest_uploaded`` as one photo with ``source = 'phone'``, the
  phone's local reference hash as its identifier: a new photo is ``ingested``, one the library already
  holds is a ``duplicate``;
* a member (an edited render, its recipe, a Live clip) is kept in the store and recorded on the photo of
  ``OP-Of`` through ``record_photo_files`` (which takes the original's lock, so an erasure cannot run
  between the two). The original must already be in the library: a member of a photo the server does
  not hold is refused at creation and again here.

The front and the engine are called with no database session open.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final

from src.clients import photo_path
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.library_files import NewPhotoFile
from src.db.session import async_session_factory, project_tx
from src.domain.gps_track import TRACKS_READER_VERSION
from src.domain.video_codec import facts_of_streams
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.services.classes.registry import get_class_registry
from src.services.curation.uploaded_ingest import ERROR_KIND_KEEP_FAILED, ingest_uploaded
from src.services.library.metadata.bundles import (
    MotionMember,
    record_motion_members,
    record_photo_files,
)
from src.services.phone.upload_admission import Admitted, original_key
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from src.schemas.curation.phone import AdoptAnswer

logger = get_logger(__name__)

SOURCE: Final = 'phone'
"""``photos.source`` of a photo a phone uploaded (``IMPORT_SOURCE_KINDS``)."""


@dataclass(frozen=True)
class UploadOutcome:
    """The headers of the final response: the photo's wire id and one of ``ingested``, ``duplicate``,
    ``member``."""

    image_id: str
    result: str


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


async def _ingest_original(admitted: Admitted, adopted: AdoptAnswer) -> UploadOutcome:
    request = UploadedRequest(
        project_key=admitted.project_key,
        source=SOURCE,
        photos=[
            UploadedPhoto(
                index=0,
                key=adopted.landing_key,
                identifier=admitted.facts.local_ref,
                extension=PurePosixPath(adopted.landing_key).suffix.lower(),
                size=adopted.size,
                imohash=adopted.imohash,
                sha256=adopted.sha256,
            )
        ],
    )
    try:
        batch = await ingest_uploaded(request, registry=get_class_registry())
    except EngineUnavailableError:
        raise UploadRefusedError('storage_unavailable') from None
    result = batch.results[0]
    if result.status == 'failed':
        busy = result.error_kind == ERROR_KIND_KEEP_FAILED
        raise UploadRefusedError('storage_unavailable' if busy else 'format_undetected')
    return UploadOutcome(
        result.image_id, 'duplicate' if result.status == 'duplicate' else 'ingested'
    )


async def _record_clip(admitted: Admitted, adopted: AdoptAnswer, photo_key: int, key: str) -> None:
    """A Live clip is kept with its stream facts, read here outside any transaction: a clip whose facts do
    not read is refused (the phone sends it again), never kept without them."""
    try:
        read = await photo_path.get_photo_path_client().tracks(key, adopted.size)
    except PhotoPathUnavailableError:
        raise UploadRefusedError('storage_unavailable') from None
    if isinstance(read, PhotoPathError):
        logger.warning('phone_upload_tracks_failed', kind=read.kind)
        raise UploadRefusedError('storage_unavailable')
    member = MotionMember(
        photo_key,
        key,
        adopted.size,
        facts_of_streams(read.streams, adopted.size),
        TRACKS_READER_VERSION,
    )
    async with async_session_factory()() as session, project_tx(session, admitted.project_id):
        await record_motion_members(session, admitted.project_id, admitted.project_key, [member])


async def _keep_member(
    admitted: Admitted, adopted: AdoptAnswer, photo_key: int, of: str
) -> UploadOutcome:
    try:
        kept = (
            await photo_path.get_photo_path_client().keep(
                admitted.project_key, [adopted.landing_key]
            )
        )[0]
    except PhotoPathUnavailableError:
        raise UploadRefusedError('storage_unavailable') from None
    if isinstance(kept, PhotoPathError):
        logger.warning('phone_upload_keep_failed', kind=kept.kind)
        raise UploadRefusedError('storage_unavailable')
    if admitted.facts.role == 'motion':
        await _record_clip(admitted, adopted, photo_key, kept.key)
        return UploadOutcome(of, 'member')
    row = NewPhotoFile(photo_key, admitted.facts.role, kept.key, adopted.size)
    async with async_session_factory()() as session, project_tx(session, admitted.project_id):
        await record_photo_files(session, admitted.project_id, admitted.project_key, [row])
    return UploadOutcome(of, 'member')


async def finish_upload(admitted: Admitted, path: str) -> UploadOutcome:
    """Take the finished file at ``path`` (tusd's own file) into the library.

    Raises :class:`UploadRefusedError`: ``digest_mismatch``, ``upload_original_unknown`` (a member whose
    original is gone), ``format_undetected`` (not a photo) or ``storage_unavailable`` (retry later).
    """
    of = admitted.facts.of
    photo_key = None if of is None else await original_key(admitted)
    if of is not None and photo_key is None:
        raise UploadRefusedError('upload_original_unknown')
    adopted = await _adopt(admitted, path)
    if of is None or photo_key is None:
        return await _ingest_original(admitted, adopted)
    return await _keep_member(admitted, adopted, photo_key, of)
