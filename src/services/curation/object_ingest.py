"""The flow of ``POST /ingest/objects``: objects of an S3-compatible store become library photos.

The Rust front fetches each object into the landing folder (:meth:`PhotoPathClient.land`: bounded
in-flight bytes, classified per-object failures) and keeps it in the project's store
(:meth:`PhotoPathClient.keep`); the one ingest flow (:func:`ingest_landed`) then reads it by key.
The stored reference of the original is ``source_identifier`` (``s3://bucket/key#etag=...``); an
object whose exact reference is already stored is answered ``duplicate`` without a download.

A per-object failure is a value (a ``failed`` :class:`IngestResult` with its ``error_kind``), never
an exception; only a front that cannot answer at all raises
:class:`~src.core.exceptions.EngineUnavailableError` (503).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from src.clients import photo_path
from src.config.curation_accessors import images_index
from src.config.project_context import current_project_key
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import PhotoFile
from src.services.curation.bulk_ingest.object_store import ObjectRef
from src.services.curation.ingest_models import (
    ERROR_KIND_EMPTY,
    ERROR_KIND_TOO_LARGE,
    ERROR_KIND_UNSUPPORTED_TYPE,
    BatchIngestResult,
    IngestResult,
)
from src.services.curation.upload_ingest import ingest_landed


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.ingest import CurationIngestService

#: The error kind a failed ``land`` item reports (``INTERFACE.md`` 3.1: the front's kinds).
_KIND_OF_LAND_ERROR = {
    'not_found': 'gone',
    'not_allowed': 'forbidden',
    'too_large': ERROR_KIND_TOO_LARGE,
    'failed': 'fetch_error',
}


@dataclass
class ObjectIngestOutcome:
    """What one ``/ingest/objects`` call did, in the order the answer lists it: the objects already
    stored (``duplicate``), the objects that never reached the ingest flow (``failed``) and the
    ingest flow's own batch."""

    duplicates: list[IngestResult] = field(default_factory=list)
    failed: list[IngestResult] = field(default_factory=list)
    batch: BatchIngestResult | None = None


def _extension(key: str) -> str:
    return PurePosixPath(key).suffix.lower()


def _failure(ref: ObjectRef, error_kind: str, error: str) -> IngestResult:
    uri = ref.to_uri()
    return IngestResult(
        status='failed', image_path=uri, error=error, error_kind=error_kind, source_identifier=uri
    )


async def _already_stored(opensearch: Any, uris: list[str]) -> dict[str, str]:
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
    refs: list[ObjectRef], accepted: Sequence[str]
) -> tuple[list[IngestResult], list[ObjectRef]]:
    """The objects whose extension is not accepted as failed results (never fetched), and the rest."""
    failed: list[IngestResult] = []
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
) -> tuple[list[tuple[ObjectRef, photo_path.LandedObject]], list[IngestResult]]:
    """The fetched objects, and a failed result for each that the front could not fetch or that is empty."""
    fetched: list[tuple[ObjectRef, photo_path.LandedObject]] = []
    failed: list[IngestResult] = []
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
) -> tuple[list[PhotoFile], list[str], list[str | None], list[IngestResult]]:
    """The files to ingest with their stored paths and object addresses, and a failed result for
    each object the front could not keep."""
    files: list[PhotoFile] = []
    paths: list[str] = []
    identifiers: list[str | None] = []
    failed: list[IngestResult] = []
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


async def _land_and_keep(
    refs: list[ObjectRef],
) -> tuple[list[tuple[ObjectRef, photo_path.LandedObject]], list[IngestResult], list[Any]]:
    project_key = current_project_key()
    client = photo_path.get_photo_path_client()
    try:
        landed = await client.land(project_key, refs)
        fetched, lost = _split_landed(refs, landed)
        kept = (
            await client.keep(project_key, [o.landing_key for _, o in fetched]) if fetched else []
        )
    except photo_path.PhotoPathUnavailableError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    return fetched, lost, list(kept)


async def ingest_objects(
    service: CurationIngestService,
    opensearch: Any,
    refs: list[ObjectRef],
    *,
    accepted_extensions: Sequence[str],
    source: str,
    run_id: str | None,
) -> ObjectIngestOutcome:
    """Land, keep and ingest ``refs`` (already checked against the allowed buckets).

    Raises :class:`~src.core.exceptions.EngineUnavailableError` when the front cannot answer.
    """
    stored = await _already_stored(opensearch, [r.to_uri() for r in refs if r.etag])
    outcome = ObjectIngestOutcome(
        duplicates=[
            IngestResult(
                status='duplicate',
                image_id=stored[r.to_uri()],
                image_path=r.to_uri(),
                source_identifier=r.to_uri(),
            )
            for r in refs
            if r.etag and r.to_uri() in stored
        ]
    )
    todo = [r for r in refs if not (r.etag and r.to_uri() in stored)]
    outcome.failed, fetchable = _refuse_unsupported(todo, accepted_extensions)
    if not fetchable:
        return outcome
    fetched, lost, kept = await _land_and_keep(fetchable)
    outcome.failed += lost
    files, paths, identifiers, lost = _kept_photos(fetched, kept)
    outcome.failed += lost
    if files:
        outcome.batch = await ingest_landed(
            service, files, image_paths=paths, source=source, identifiers=identifiers, run_id=run_id
        )
    return outcome
