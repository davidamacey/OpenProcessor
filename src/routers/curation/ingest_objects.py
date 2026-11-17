"""``POST /ingest/objects``: ingest images held in an S3-compatible object store.

The request carries references; the Rust front fetches each object into the landing folder
(``PhotoPathClient.land``: bounded in-flight bytes, classified per-object failures), keeps it
in the project's store and the one ingest flow (``ingest_landed``) reads it by key. The stored
reference of the original is ``source_identifier`` (``s3://bucket/key#etag=...``); an object
whose exact reference is already stored is answered ``duplicate`` without a download. ``/ingest/objects/presign`` turns a stored
reference into a time-limited download URL of the original.

Which buckets and prefixes may be read is deployment configuration (``OP_S3_ALLOWED``;
empty means off); credentials never travel in a request.
"""

from __future__ import annotations

import asyncio
from pathlib import PurePosixPath

from fastapi import HTTPException

from src.clients import photo_path
from src.config import get_curation_config
from src.config.curation_accessors import images_index
from src.config.project_context import current_project_key
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import PhotoFile
from src.routers._errors import server_error
from src.routers.curation._api_error import api_error
from src.routers.curation._common import OpenSearchDep, RegistryDep, router
from src.routers.curation._common_models import (
    CurationBatchIngestResponse as _BatchIngestResponse,
    IngestImageResponse,
)
from src.routers.curation._ingest_objects_models import (
    IngestObjectsRequest,
    ObjectPresignRequest,
    ObjectPresignResponse,
)
from src.routers.curation.ingest import _batch_response
from src.services.curation.bulk_ingest.object_store import (
    ObjectRef,
    ObjectStoreError,
    S3Config,
    S3NotAllowedError,
    S3NotConfiguredError,
    get_object_store,
)
from src.services.curation.ingest_models import (
    ERROR_KIND_EMPTY,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNSUPPORTED_TYPE,
)
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.curation.upload_ingest import ingest_landed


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


def _extension(key: str) -> str:
    return PurePosixPath(key).suffix.lower()


#: The error kind a failed ``land`` item reports (``INTERFACE.md`` 3.1: the front's kinds).
_KIND_OF_LAND_ERROR = {
    'not_found': 'gone',
    'not_allowed': 'forbidden',
    'too_large': ERROR_KIND_TOO_LARGE,
    'failed': 'fetch_error',
}


def _failure(ref: ObjectRef, error_kind: str, error: str) -> IngestImageResponse:
    uri = ref.to_uri()
    return IngestImageResponse(
        status='failed', image_path=uri, error=error, error_kind=error_kind, source_identifier=uri
    )


async def _already_stored(opensearch: OpenSearchDep, uris: list[str]) -> dict[str, str]:
    """``{source_identifier: image_id}`` for the exact references already stored."""
    if not uris:
        return {}
    resp = await opensearch.search(
        index=images_index(),
        body={
            'size': len(uris),
            '_source': ['image_id', 'source_identifier'],
            'query': {'terms': {'source_identifier': uris}},
        },
    )
    found: dict[str, str] = {}
    for hit in resp.get('hits', {}).get('hits', []):
        src = hit.get('_source') or {}
        if src.get('source_identifier') and src.get('image_id'):
            found[src['source_identifier']] = src['image_id']
    return found


def _refuse_unsupported(
    refs: list[ObjectRef], accepted: tuple[str, ...]
) -> tuple[list[IngestImageResponse], list[ObjectRef]]:
    """The objects whose extension is not accepted as failed results (never fetched), and the rest."""
    failed: list[IngestImageResponse] = []
    fetchable: list[ObjectRef] = []
    for ref in refs:
        if _extension(ref.key) in accepted:
            fetchable.append(ref)
        else:
            detail = f'{_extension(ref.key)!r} is not an accepted extension ({", ".join(accepted)})'
            failed.append(_failure(ref, ERROR_KIND_UNSUPPORTED_TYPE, detail))
    return failed, fetchable


def _split_landed(
    refs: list[ObjectRef], landed: list[photo_path.LandedObject | photo_path.PhotoPathError]
) -> tuple[list[tuple[ObjectRef, photo_path.LandedObject]], list[IngestImageResponse]]:
    """The fetched objects, and a failed result for each that the front could not fetch or that is empty."""
    fetched: list[tuple[ObjectRef, photo_path.LandedObject]] = []
    failed: list[IngestImageResponse] = []
    for ref, outcome in zip(refs, landed, strict=True):
        if isinstance(outcome, photo_path.PhotoPathError):
            kind = _KIND_OF_LAND_ERROR.get(outcome.kind, 'fetch_error')
            failed.append(_failure(ref, kind, outcome.detail))
        elif outcome.content.size == 0:
            failed.append(_failure(ref, ERROR_KIND_EMPTY, 'empty upload'))
        else:
            fetched.append((ref, outcome))
    return fetched, failed


def _kept_photos(
    fetched: list[tuple[ObjectRef, photo_path.LandedObject]],
    kept: list[photo_path.KeptFile | photo_path.PhotoPathError],
) -> tuple[list[PhotoFile], list[str], list[str | None], list[IngestImageResponse]]:
    """The files to ingest with their stored paths and object addresses, and a failed result for
    each object the front could not keep."""
    files: list[PhotoFile] = []
    paths: list[str] = []
    identifiers: list[str | None] = []
    failed: list[IngestImageResponse] = []
    for (ref, landed), answer in zip(fetched, kept, strict=True):
        if isinstance(answer, photo_path.PhotoPathError):
            failed.append(_failure(ref, 'fetch_error', answer.detail))
            continue
        files.append(PhotoFile(answer.key, landed.content))
        paths.append(str(photo_path.key_path(answer.key)))
        actual = ObjectRef(
            landed.bucket, landed.key, landed.etag, landed.version_id, landed.content.size
        )
        identifiers.append(actual.to_uri())
    return files, paths, identifiers, failed


@router.post('/ingest/objects', dependencies=[DISK_GUARD], response_model=_BatchIngestResponse)
async def curation_ingest_objects(
    body: IngestObjectsRequest,
    opensearch: OpenSearchDep,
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
    for item in body.items:
        _check_allowed(s3, item.bucket, item.key)
    service = await get_ingest_service(opensearch, registry)

    refs = [ObjectRef(i.bucket, i.key, i.etag.strip('"'), i.version_id, i.size) for i in body.items]
    stored = await _already_stored(opensearch, [r.to_uri() for r in refs if r.etag])
    results: list[IngestImageResponse] = [
        IngestImageResponse(
            status='duplicate',
            image_id=stored[r.to_uri()],
            image_path=r.to_uri(),
            source_identifier=r.to_uri(),
        )
        for r in refs
        if r.etag and r.to_uri() in stored
    ]
    todo = [r for r in refs if not (r.etag and r.to_uri() in stored)]

    batch_result = None
    failed, fetchable = _refuse_unsupported(todo, cfg.upload_accepted_extensions)
    if fetchable:
        project_key = current_project_key()
        client = photo_path.get_photo_path_client()
        try:
            landed = await client.land(project_key, fetchable)
            fetched, lost = _split_landed(fetchable, landed)
            failed += lost
            kept = (
                await client.keep(project_key, [o.landing_key for _, o in fetched])
                if fetched
                else []
            )
        except photo_path.PhotoPathUnavailableError as exc:
            raise EngineUnavailableError(str(exc)) from exc
        files, paths, identifiers, lost = _kept_photos(fetched, kept)
        failed += lost
        if files:
            batch_result = await ingest_landed(
                service,
                files,
                image_paths=paths,
                source=body.source,
                identifiers=identifiers,
                run_id=body.ingest_run_id,
            )
    response = _batch_response(batch_result, failed)
    response.results = [*results, *response.results]
    response.summary.duplicates += len(results)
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
