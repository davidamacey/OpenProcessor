"""``POST /ingest/objects``: ingest images held in an S3-compatible object store.

The request carries references; the Rust front fetches each object into the landing folder
(``PhotoPathClient.land``: bounded in-flight bytes, classified per-object failures), keeps it
in the project's store and the one ingest flow reads it by key (the flow is
:mod:`src.services.curation.object_ingest`; this module validates and serialises). An object
whose exact reference is already stored is answered ``duplicate`` without a download.
``/ingest/objects/presign`` turns a stored reference into a time-limited download URL of the
original.

Which buckets and prefixes may be read is deployment configuration (``OP_S3_ALLOWED``;
empty means off); credentials never travel in a request.
"""

from __future__ import annotations

import asyncio

from fastapi import HTTPException

from src.config import get_curation_config
from src.core.disk_space import DISK_GUARD
from src.routers._errors import server_error
from src.routers.curation._api_error import api_error
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._common_models import (
    CurationBatchIngestResponse as _BatchIngestResponse,
    batch_response,
    image_response,
)
from src.routers.curation._ingest_objects_models import (
    IngestObjectsRequest,
    ObjectPresignRequest,
    ObjectPresignResponse,
)
from src.services.curation.bulk_ingest.object_store import (
    ObjectRef,
    ObjectStoreError,
    S3Config,
    S3NotAllowedError,
    S3NotConfiguredError,
    get_object_store,
)
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.curation.object_ingest import (
    StoreIncomingRefusedError,
    ingest_objects,
    refuse_store_incoming,
)


def _s3_config() -> S3Config:
    config = S3Config.from_env()
    if not config.configured:
        raise api_error(
            503,
            's3_not_configured',
            'S3 ingest is off: set OP_S3_ALLOWED to the bucket[/prefix] entries it may read',
        )
    return config


def _check_allowed(config: S3Config, bucket: str, key: str) -> None:
    try:
        config.check(bucket, key)
    except S3NotAllowedError as exc:
        raise api_error(422, 's3_not_allowed', str(exc)) from None
    except S3NotConfiguredError as exc:
        raise api_error(503, 's3_not_configured', str(exc)) from None


@router.post('/ingest/objects', dependencies=[DISK_GUARD], response_model=_BatchIngestResponse)
async def curation_ingest_objects(
    body: IngestObjectsRequest,
    registry: RegistryDep,
) -> _BatchIngestResponse:
    """Fetch and ingest a batch of objects. A per-object failure (gone, forbidden,
    too large, unreachable, not an image) is reported as a ``failed`` result with its
    ``error_kind``; it never fails the batch."""
    cfg = get_curation_config()
    s3 = _s3_config()
    if len(body.items) > cfg.upload_max_images_per_request:
        raise HTTPException(
            status_code=413,
            detail=(
                f'{len(body.items)} objects exceeds the per-request limit of '
                f'{cfg.upload_max_images_per_request}'
            ),
        )
    refs = [ObjectRef(i.bucket, i.key, i.etag.strip('"'), i.version_id, i.size) for i in body.items]
    try:
        # A thread: the store's settings read its credential files.
        await asyncio.to_thread(refuse_store_incoming, refs)
    except StoreIncomingRefusedError as exc:
        raise api_error(422, 'store_incoming_refused', str(exc)) from None
    for ref in refs:
        _check_allowed(s3, ref.bucket, ref.key)
    service = await get_ingest_service(registry)
    outcome = await ingest_objects(
        service,
        refs,
        accepted_extensions=cfg.upload_accepted_extensions,
        source=body.source,
        run_id=body.ingest_run_id,
    )
    response = batch_response(outcome.batch, [image_response(r) for r in outcome.failed])
    response.results = [*(image_response(r) for r in outcome.duplicates), *response.results]
    response.summary.duplicates += len(outcome.duplicates)
    return response


@router.post('/ingest/objects/presign', response_model=ObjectPresignResponse)
async def curation_presign_object(body: ObjectPresignRequest) -> ObjectPresignResponse:
    """A time-limited URL of the original behind a stored object reference. The
    reference must lie inside ``OP_S3_ALLOWED``; the API never proxies the bytes."""
    s3 = _s3_config()
    try:
        ref = ObjectRef.parse(body.source_identifier)
    except ValueError as exc:
        raise api_error(422, 's3_not_allowed', str(exc)) from None
    _check_allowed(s3, ref.bucket, ref.key)
    try:
        url = await asyncio.to_thread(get_object_store().presign, ref, body.expires_in)
    except ObjectStoreError as exc:
        raise server_error(502, 'object store request failed', exc) from None
    return ObjectPresignResponse(url=url, expires_in=body.expires_in)
