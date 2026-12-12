"""What happens to a finished upload (``pre-finish``, INTERFACE section 7 item 3).

The front's ``adopt_upload`` moves the file into the landing folder and reads it once for its SHA-256
and imohash, refusing it (and removing it) when the SHA-256 is not the one the phone declared. Then:

* an ``original`` is ingested through ``ingest_uploaded`` as one photo with ``source = 'phone'``, the
  phone's local reference hash as its identifier: a new photo is ``ingested``, one the library already
  holds is a ``duplicate``. A file the front found to open as a video (``video_extension``: the landing
  name has no extension and the phone sends no file name) takes the same call, which registers it as a
  library item through the one video registration the folder scan uses; the answer headers are the same
  (``OP-Image-Id`` is the video's image id) and its analysis is queued, never run here;
* a member (an edited render, its recipe, a Live clip) is kept in the store and recorded on the photo of
  ``OP-Of`` through ``record_photo_files`` (which takes the original's lock, so an erasure cannot run
  between the two). The original must already be in the library: a member of a photo the server does
  not hold is refused at creation and again here.

The front and the engine are called with no database session open.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from tenacity import AsyncRetrying, retry_if_result, stop_after_delay, wait_exponential_jitter

from src.clients import photo_path
from src.clients.photo_path_errors import (
    PhotoPathCallError,
    PhotoPathError,
    PhotoPathRefusedError,
    PhotoPathUnavailableError,
)
from src.config import frame_engine
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.repos.library_files import NewPhotoFile
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.domain.client_names import CLIENT_NAME_KEY
from src.domain.gps_track import TRACKS_READER_VERSION
from src.domain.video_codec import facts_of_streams
from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
from src.services.classes.registry import get_class_registry
from src.services.curation.ingest_models import ERROR_KIND_TOO_LARGE
from src.services.curation.uploaded_ingest import ERROR_KIND_KEEP_FAILED, ingest_uploaded
from src.services.library.metadata.bundles import (
    MotionMember,
    record_motion_members,
    record_photo_files,
)
from src.services.phone.upload_admission import Admitted, original_key
from src.services.phone.upload_refusal import UploadRefusedError


if TYPE_CHECKING:
    from src.domain.gps_track import FileTracks
    from src.schemas.curation.phone import AdoptAnswer

logger = get_logger(__name__)

SOURCE: Final = 'phone'
"""``photos.source`` of a photo a phone uploaded (``IMPORT_SOURCE_KINDS``)."""

TRACKS_WAIT_S: Final = 20.0
"""How long a Live clip waits for a free slot of the front's ``tracks`` pool before the phone is told to retry:
inside ``FINISH_BUDGET_S`` and the hook timeout of the upload service."""
TRACKS_RETRY_BASE_S: Final = 0.1
TRACKS_RETRY_MAX_S: Final = 2.0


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


def _refusal_of_failed(error_kind: str | None, *, is_video: bool) -> UploadRefusedError:
    """What a file the ingest could not take is told to the phone: a busy store is a retry later, a photo
    above the engine's size limits has its own code and the limit in its words, and anything else is a file
    that does not read as what it is (a photo or a video) and will not read on another try."""
    if error_kind == ERROR_KIND_KEEP_FAILED:
        return UploadRefusedError('storage_unavailable')
    if error_kind == ERROR_KIND_TOO_LARGE:
        return UploadRefusedError(
            'photo_too_large', phone_words.photo_too_large_words(frame_engine.max_message_mib())
        )
    words = phone_words.UPLOAD_UNREADABLE_VIDEO_WORDS if is_video else None
    return UploadRefusedError('format_undetected', words)


async def _ingest_original(admitted: Admitted, adopted: AdoptAnswer) -> UploadOutcome:
    name = admitted.facts.name
    request = UploadedRequest(
        project_key=admitted.project_key,
        source=SOURCE,
        photos=[
            UploadedPhoto(
                index=0,
                key=adopted.landing_key,
                identifier=admitted.facts.local_ref,
                extension=adopted.video_extension or '',
                size=adopted.size,
                imohash=adopted.imohash,
                sha256=adopted.sha256,
            )
        ],
    )
    try:
        batch = await ingest_uploaded(
            request,
            registry=get_class_registry(),
            client_metadata_of=[None if name is None else {CLIENT_NAME_KEY: name}],
        )
    except EngineUnavailableError:
        raise UploadRefusedError('storage_unavailable') from None
    result = batch.results[0]
    if result.status == 'failed':
        raise _refusal_of_failed(result.error_kind, is_video=adopted.video_extension is not None)
    return UploadOutcome(
        result.image_id, 'duplicate' if result.status == 'duplicate' else 'ingested'
    )


async def _tracks_when_a_slot_is_free(key: str, size: int) -> FileTracks | PhotoPathError:
    """The front's ``tracks`` read, asked again with a jittered backoff while its ExifTool pool has no free
    slot, up to :data:`TRACKS_WAIT_S`. The front admits only a few calls at once and answers the rest ``busy``
    at once, so a burst of clips would otherwise be refused after their whole transfer. Past the bound the last
    ``busy`` answer is returned and the phone is told to retry (tenacity ``stop_after_delay``,
    ``wait_exponential_jitter``: https://tenacity.readthedocs.io/en/stable/)."""
    retrying = AsyncRetrying(
        retry=retry_if_result(lambda read: isinstance(read, PhotoPathError) and read.busy),
        stop=stop_after_delay(TRACKS_WAIT_S),
        wait=wait_exponential_jitter(multiplier=TRACKS_RETRY_BASE_S, max=TRACKS_RETRY_MAX_S),
        retry_error_callback=lambda state: state.outcome.result() if state.outcome else None,
    )

    async def read() -> FileTracks | PhotoPathError:
        return await photo_path.get_photo_path_client().tracks(key, size)

    return await retrying(read)


async def _record_clip(admitted: Admitted, adopted: AdoptAnswer, photo_key: int, key: str) -> None:
    """A Live clip is kept with its stream facts, read here outside any transaction: a clip whose facts do
    not read is refused (the phone sends it again), never kept without them."""
    try:
        read = await _tracks_when_a_slot_is_free(key, adopted.size)
    except PhotoPathUnavailableError:
        raise UploadRefusedError('storage_unavailable') from None
    if isinstance(read, PhotoPathError):
        logger.warning('phone_upload_tracks_failed', kind=read.kind, detail=read.detail)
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
    original is gone), ``format_undetected`` (not a photo or a video that reads), ``photo_too_large`` (a
    photo above the engine's limits) or ``storage_unavailable`` (retry later).
    """
    of = admitted.facts.of
    photo_key = None if of is None else await original_key(admitted)
    if of is not None and photo_key is None:
        raise UploadRefusedError('upload_original_unknown')
    adopted = await _adopt(admitted, path)
    if of is None or photo_key is None:
        return await _ingest_original(admitted, adopted)
    return await _keep_member(admitted, adopted, photo_key, of)
