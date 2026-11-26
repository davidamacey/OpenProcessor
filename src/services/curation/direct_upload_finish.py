"""Finish a direct upload: check what the browser or the tool sent, ingest it, clear ``incoming/``.

Nothing is kept between sign and finish; every check reads the store. Per file, in order: a
multipart file is checked against the store's own part list and completed; ``head_object`` gives
the size and type, which are checked against the limits; the files that pass go to
:func:`~src.services.curation.object_ingest.ingest_objects` in one call (the front's ``land``
fetches them from the store's own bucket, hashes them and checks their size again); then every
incoming object of the upload is deleted. A rejected object is deleted as soon as it is judged.

The key of a file is computed here (``incoming/<bound slug>/<upload id>/<index><ext>``), never
taken from the request. No URL, key or ``ETag`` reaches a log line or an error text: a store
failure is logged by its type only.

boto3 documentation used: ``list_parts`` (paginator), ``complete_multipart_upload``,
``abort_multipart_upload``, ``head_object``, ``delete_objects``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from itertools import batched
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import ObjectGoneError, classify_client_error
from src.clients.storage.s3 import DELETE_BATCH, s3_client_for
from src.config import get_curation_config
from src.config.direct_upload import PART_BYTES, direct_upload_enabled, max_object_bytes
from src.config.project_context import current_project
from src.config.storage import store_s3_settings
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.domain.storage_keys import INCOMING_ROOT
from src.schemas.curation.config_common import error_body
from src.schemas.curation.direct_upload_finish import (
    MAX_PARTS_PER_FILE,
    DirectUploadFinishFile,
    DirectUploadRejected,
    RejectedError,
)
from src.services.curation.bulk_ingest.object_store import ObjectRef
from src.services.curation.object_ingest import ObjectIngestOutcome, ingest_objects


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config.storage import S3StoreSettings
    from src.services.curation.ingest import CurationIngestService

# The ingest source tag of a photo that came through a direct upload (the upload route's default).
SOURCE = 'upload'
# A rejection that leaves an object in the bucket to delete now (the others left none, or the
# store could not be asked: the hourly sweep clears those).
_OBJECT_REJECTIONS = frozenset({'too_large', 'bad_type'})

logger = get_logger(__name__)


@dataclass
class FinishOutcome:
    """The ingest's own outcome (empty when nothing passed) and the files that never reached it."""

    ingest: ObjectIngestOutcome
    rejected: list[DirectUploadRejected]


class _RejectError(Exception):
    """A file is rejected: carries the wire error. Control flow inside this module only."""

    def __init__(self, error: RejectedError) -> None:
        super().__init__(error)
        self.error = error


@dataclass
class _Checked:
    landed: list[ObjectRef] = field(default_factory=list)
    landed_keys: list[str] = field(default_factory=list)
    rejected: list[DirectUploadRejected] = field(default_factory=list)
    rejected_keys: list[str] = field(default_factory=list)


async def finish_direct_upload(
    upload_id: str, files: Sequence[DirectUploadFinishFile], service: CurationIngestService
) -> FinishOutcome:
    """Check, complete and ingest the files of ``upload_id`` for the bound project.

    Raises :class:`RequestRejectedError` (409 ``direct_upload_off`` while direct upload is off or
    the store is not a bucket; 422 for more files than ``upload_max_images_per_request``) and
    :class:`~src.core.exceptions.EngineUnavailableError` when the front cannot answer (the
    accepted objects then stay in ``incoming/`` for the hourly sweep).
    """
    if not direct_upload_enabled():
        raise RequestRejectedError(
            409,
            error_body(
                'direct_upload_off',
                'direct upload is off: it needs OP_UPLOAD_DIRECT=true and a bucket store',
            ),
        )
    cfg = get_curation_config()
    if len(files) > cfg.upload_max_images_per_request:
        raise RequestRejectedError(
            422,
            error_body(
                'upload_too_large',
                f'{len(files)} files exceeds the per-request limit of '
                f'{cfg.upload_max_images_per_request}',
            ),
        )
    settings = store_s3_settings()
    slug = current_project().record.slug
    checked = await asyncio.to_thread(
        _check_files,
        settings,
        slug,
        upload_id,
        files,
        cfg.upload_accepted_extensions,
        cfg.upload_max_bytes_per_request,
    )
    ingest = ObjectIngestOutcome()
    if checked.landed:
        ingest = await ingest_objects(
            service,
            checked.landed,
            accepted_extensions=cfg.upload_accepted_extensions,
            source=SOURCE,
            run_id=None,
        )
    await asyncio.to_thread(_delete_objects, settings, checked.landed_keys)
    logger.info(
        'direct_upload_finished',
        files=len(files),
        ingested=len(checked.landed),
        rejected=len(checked.rejected),
    )
    return FinishOutcome(ingest, checked.rejected)


def _check_files(
    settings: S3StoreSettings,
    slug: str,
    upload_id: str,
    files: Sequence[DirectUploadFinishFile],
    accepted_extensions: Sequence[str],
    request_cap: int,
) -> _Checked:
    client = s3_client_for(settings)
    max_bytes = max_object_bytes()
    checked = _Checked()
    total = 0
    for file in files:
        ext = PurePosixPath(file.name).suffix.lower()
        if ext not in accepted_extensions:
            # Such a key was never signed, so there is no object to remove.
            checked.rejected.append(
                DirectUploadRejected(index=file.index, name=file.name, error='bad_type')
            )
            continue
        key = f'{INCOMING_ROOT}/{slug}/{upload_id}/{file.index}{ext}'
        try:
            if file.multipart_id is not None:
                _complete_multipart(client, settings.bucket, key, file, max_bytes)
            head = _head(client, settings.bucket, key)
            total += _checked_size(head, max_bytes, request_cap - total)
            _check_type(head)
        except _RejectError as reject:
            checked.rejected.append(
                DirectUploadRejected(index=file.index, name=file.name, error=reject.error)
            )
            if reject.error in _OBJECT_REJECTIONS:
                checked.rejected_keys.append(key)
            continue
        checked.landed.append(
            ObjectRef(
                settings.bucket,
                key,
                str(head.get('ETag', '')).strip('"'),
                None,
                int(head['ContentLength']),
            )
        )
        checked.landed_keys.append(key)
    _delete_objects(settings, checked.rejected_keys)
    return checked


def _complete_multipart(
    client: Any, bucket: str, key: str, file: DirectUploadFinishFile, max_bytes: int
) -> None:
    """Check the store's own part list against the request, then complete the upload. A rejection
    that leaves the upload open aborts it (an open upload keeps its parts, and is billed)."""
    upload = {'Bucket': bucket, 'Key': key, 'UploadId': file.multipart_id}
    listed = _list_parts(client, upload)
    try:
        _check_parts(listed, file, max_bytes)
    except _RejectError:
        _abort(client, upload)
        raise
    parts = sorted(file.parts or [], key=lambda p: p.number)
    try:
        client.complete_multipart_upload(
            **upload,
            MultipartUpload={'Parts': [{'PartNumber': p.number, 'ETag': p.etag} for p in parts]},
        )
    except ClientError as exc:
        code = _code(exc)
        if code == 'NoSuchUpload':
            raise _RejectError('not_found') from None
        if code in {'InvalidPart', 'InvalidPartOrder', 'EntityTooSmall'}:
            _abort(client, upload)
            raise _RejectError('bad_parts') from None
        _fail(exc)
    except BotoCoreError as exc:
        _fail(exc)


def _list_parts(client: Any, upload: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """The store's parts of this multipart upload by number (at most one more than a file may
    have, so a runaway list is cut short)."""
    listed: dict[int, dict[str, Any]] = {}
    pages = client.get_paginator('list_parts').paginate(
        **upload, PaginationConfig={'MaxItems': MAX_PARTS_PER_FILE + 1}
    )
    try:
        for page in pages:
            for part in page.get('Parts', []):
                listed[int(part['PartNumber'])] = part
    except ClientError as exc:
        if _code(exc) == 'NoSuchUpload' or isinstance(classify_client_error(exc), ObjectGoneError):
            raise _RejectError('not_found') from None
        _fail(exc)
    except BotoCoreError as exc:
        _fail(exc)
    return listed


def _check_parts(
    listed: dict[int, dict[str, Any]], file: DirectUploadFinishFile, max_bytes: int
) -> None:
    sizes = [int(p['Size']) for p in listed.values()]
    if len(listed) > MAX_PARTS_PER_FILE or any(size > PART_BYTES for size in sizes):
        raise _RejectError('bad_parts')
    if sum(sizes) > max_bytes:
        raise _RejectError('too_large')
    numbers = sorted(p.number for p in file.parts or [])
    if numbers != list(range(1, len(numbers) + 1)):
        raise _RejectError('bad_parts')
    for part in file.parts or []:
        stored = listed.get(part.number)
        if stored is None or str(stored.get('ETag', '')).strip('"') != part.etag.strip('"'):
            raise _RejectError('bad_parts')


def _abort(client: Any, upload: dict[str, Any]) -> None:
    try:
        client.abort_multipart_upload(**upload)
    except (ClientError, BotoCoreError) as exc:
        # The rejection stands; the hourly sweep aborts what is left.
        logger.warning('direct_upload_abort_failed', error=type(exc).__name__)


def _head(client: Any, bucket: str, key: str) -> dict[str, Any]:
    try:
        head: dict[str, Any] = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if isinstance(classify_client_error(exc), ObjectGoneError):
            raise _RejectError('not_found') from None
        _fail(exc)
    except BotoCoreError as exc:
        _fail(exc)
    return head


def _checked_size(head: dict[str, Any], max_bytes: int, request_left: int) -> int:
    """The object's size, or a ``too_large`` rejection: empty, above the object limit, or past
    what is left of the request's byte limit."""
    size = int(head['ContentLength'])
    if size == 0 or size > max_bytes or size > request_left:
        raise _RejectError('too_large')
    return size


def _check_type(head: dict[str, Any]) -> None:
    media_type = str(head.get('ContentType', '')).split(';', 1)[0].strip().lower()
    if not media_type.startswith('image/'):
        raise _RejectError('bad_type')


def _delete_objects(settings: S3StoreSettings, keys: Sequence[str]) -> None:
    """Delete ``keys`` (a key that is gone is not an error: the call is repeatable)."""
    client = s3_client_for(settings)
    for batch in batched(keys, DELETE_BATCH):
        try:
            result = client.delete_objects(
                Bucket=settings.bucket,
                Delete={'Objects': [{'Key': key} for key in batch], 'Quiet': True},
            )
        except (ClientError, BotoCoreError) as exc:
            logger.warning('direct_upload_delete_failed', error=type(exc).__name__)
            continue
        if result.get('Errors'):
            logger.warning('direct_upload_delete_failed', error='per-key', n=len(result['Errors']))


def _code(exc: ClientError) -> str:
    return str(exc.response.get('Error', {}).get('Code', ''))


def _fail(exc: Exception) -> NoReturn:
    # The type only: a botocore message may carry the URL or the key.
    logger.warning('direct_upload_store_error', error=type(exc).__name__)
    raise _RejectError('failed') from None
