"""Sign a direct upload: the browser sends each file straight to the store's bucket.

A file lands under ``incoming/<slug>/<upload id>/<index><ext>``, never its final key. Up to
``POST_MAX_BYTES`` it is one presigned POST whose policy pins the bucket, the exact key, the exact
``Content-Type`` and ``content-length-range`` 1 to the declared size; above, a multipart upload
with one presigned ``UploadPart`` URL per ``PART_BYTES`` part, each with its ``Content-Length``
signed. Everything expires after ``EXPIRES_S``. Nothing is kept between sign and finish: the answer
holds what the finish request sends back, and the finish reads size and type from the store.

The URLs and form fields are bearer credentials: no log line, error text or exception message
holds one, nor a key.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import os
import secrets
from datetime import UTC, datetime, timedelta
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, NoReturn

from botocore.exceptions import BotoCoreError, ClientError

from src.clients.s3_client import make_s3_client
from src.clients.storage.s3 import s3_client_for
from src.config import get_curation_config
from src.config.direct_upload import (
    PART_BYTES,
    POST_MAX_BYTES,
    direct_upload_enabled,
    max_object_bytes,
    public_endpoint,
)
from src.config.project_context import current_project
from src.config.storage import S3StoreSettings, store_s3_settings
from src.core.exceptions import RequestRejectedError
from src.core.logging import get_logger
from src.domain.storage_keys import INCOMING_ROOT
from src.schemas.curation.config_common import error_body
from src.schemas.curation.direct_upload import (
    DirectUploadMultipartFile,
    DirectUploadPart,
    DirectUploadPost,
    DirectUploadPostFile,
    DirectUploadSignResponse,
)


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.schemas.curation.config_common import ErrorCode
    from src.schemas.curation.direct_upload import DirectUploadFileRequest

EXPIRES_S = 900
# The signing client only computes signatures; it never opens a connection.
_SIGNING_POOL = 1

logger = get_logger(__name__)
# At DEBUG botocore logs each canonical request and its signature, which together are the
# presigned URL: its loggers never go below INFO in a process that signs uploads.
logging.getLogger('botocore').setLevel(logging.INFO)


class DirectUploadStoreError(RuntimeError):
    """The bucket could not start a multipart upload, or a request could not be signed."""


async def sign_direct_upload(files: Sequence[DirectUploadFileRequest]) -> DirectUploadSignResponse:
    """Sign one direct upload of ``files`` into the bound project's ``incoming/`` space.

    Raises :class:`RequestRejectedError` (409 ``direct_upload_off`` while direct upload is off or
    the store is not a bucket; 422 for too many files, a refused extension, a file over
    ``OP_S3_MAX_OBJECT_MB`` or a total over the request limit) and
    :class:`DirectUploadStoreError` when the bucket fails.
    """
    if not direct_upload_enabled():
        raise RequestRejectedError(
            409,
            error_body(
                'direct_upload_off',
                'direct upload is off: it needs OP_UPLOAD_DIRECT=true and a bucket store',
            ),
        )
    extensions = _checked_extensions(files)
    slug = current_project().record.slug
    return await asyncio.to_thread(_sign, files, extensions, slug)


def _checked_extensions(files: Sequence[DirectUploadFileRequest]) -> list[str]:
    """Each file's lowercase extension, after the limits the upload route applies."""
    cfg = get_curation_config()
    if len(files) > cfg.upload_max_images_per_request:
        _refuse(
            'upload_too_large',
            f'{len(files)} files exceeds the per-request limit of '
            f'{cfg.upload_max_images_per_request}',
        )
    cap = max_object_bytes()
    extensions = [PurePosixPath(f.name).suffix.lower() for f in files]
    for index, (file, ext) in enumerate(zip(files, extensions, strict=True)):
        if ext not in cfg.upload_accepted_extensions:
            accepted = ', '.join(cfg.upload_accepted_extensions)
            _refuse('invalid_request', f'file {index}: {ext!r} is not accepted ({accepted})')
        if file.size > cap:
            _refuse('upload_too_large', f'file {index}: {file.size} bytes exceeds {cap} bytes')
    total = sum(f.size for f in files)
    if total > cfg.upload_max_bytes_per_request:
        _refuse(
            'upload_too_large',
            f'{total} bytes exceeds the per-request limit of {cfg.upload_max_bytes_per_request}',
        )
    return extensions


def _refuse(code: ErrorCode, message: str) -> NoReturn:
    raise RequestRejectedError(422, error_body(code, message))


def _sign(
    files: Sequence[DirectUploadFileRequest], extensions: list[str], slug: str
) -> DirectUploadSignResponse:
    settings = store_s3_settings()
    signer = _signing_client(settings, public_endpoint(settings.endpoint_url))
    upload_id = secrets.token_hex(16)
    # Taken before any signature and in whole seconds as a signature's date is, so each one
    # expires no earlier than this.
    expires_at = datetime.now(UTC).replace(microsecond=0) + timedelta(seconds=EXPIRES_S)
    answers: list[DirectUploadPostFile | DirectUploadMultipartFile] = []
    for index, (file, ext) in enumerate(zip(files, extensions, strict=True)):
        key = f'{INCOMING_ROOT}/{slug}/{upload_id}/{index}{ext}'
        try:
            if file.size <= POST_MAX_BYTES:
                answers.append(_post(signer, settings.bucket, key, index, file))
            else:
                answers.append(_multipart(settings, signer, key, index, file))
        except (BotoCoreError, ClientError) as exc:
            # The type only: a botocore message may carry the URL or the key.
            msg = f'file {index} could not be signed ({type(exc).__name__})'
            raise DirectUploadStoreError(msg) from None
    multipart = sum(isinstance(a, DirectUploadMultipartFile) for a in answers)
    logger.info('direct_upload_signed', files=len(answers), multipart=multipart)
    return DirectUploadSignResponse(upload_id=upload_id, expires_at=expires_at, files=answers)


def _post(
    signer: Any, bucket: str, key: str, index: int, file: DirectUploadFileRequest
) -> DirectUploadPostFile:
    # botocore adds the bucket and the exact key to the policy itself.
    post = signer.generate_presigned_post(
        Bucket=bucket,
        Key=key,
        Fields={'Content-Type': file.content_type},
        Conditions=[
            ['content-length-range', 1, file.size],
            {'Content-Type': file.content_type},
        ],
        ExpiresIn=EXPIRES_S,
    )
    return DirectUploadPostFile(
        index=index, key=key, post=DirectUploadPost(url=post['url'], fields=post['fields'])
    )


def _multipart(
    settings: S3StoreSettings, signer: Any, key: str, index: int, file: DirectUploadFileRequest
) -> DirectUploadMultipartFile:
    created = s3_client_for(settings).create_multipart_upload(
        Bucket=settings.bucket, Key=key, ContentType=file.content_type
    )
    multipart_id = str(created['UploadId'])
    parts = [
        DirectUploadPart(
            number=number,
            url=signer.generate_presigned_url(
                'upload_part',
                Params={
                    'Bucket': settings.bucket,
                    'Key': key,
                    'UploadId': multipart_id,
                    'PartNumber': number,
                    # A signed header: the part's body must be exactly this long.
                    'ContentLength': min(PART_BYTES, file.size - start),
                },
                ExpiresIn=EXPIRES_S,
            ),
        )
        for number, start in enumerate(range(0, file.size, PART_BYTES), start=1)
    ]
    return DirectUploadMultipartFile(
        index=index, key=key, multipart_id=multipart_id, part_size=PART_BYTES, parts=parts
    )


def _signing_client(settings: S3StoreSettings, endpoint: str | None) -> Any:
    """The store's own client when the browser reaches the same address, else one client per
    process for the public address (same credentials and region: a signature names its host)."""
    if endpoint == settings.endpoint_url:
        return s3_client_for(settings)
    return _public_client(os.getpid(), settings, endpoint)


@functools.lru_cache(maxsize=4)
def _public_client(_pid: int, settings: S3StoreSettings, endpoint: str | None) -> Any:
    # ``_pid`` keys the cache: a forked child builds its own client.
    return make_s3_client(
        endpoint_url=endpoint,
        region=settings.region,
        path_style=endpoint is not None,
        pool=_SIGNING_POOL,
        access_key_id=settings.access_key_id,
        secret_access_key=settings.secret_access_key,
    )
