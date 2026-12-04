"""Wire models for the image ingest routes, shared by ingest, ingest_objects and the internal
upload route. The other route groups keep theirs in sibling _*_models modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal

from fastapi import Query
from pydantic import BaseModel, ConfigDict, Field

from src.services.curation.ingest_models import DetectorError


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.ingest_models import BatchIngestResult, IngestResult
    from src.services.curation.object_ingest import ObjectIngestOutcome


# The ``c`` query parameter of every picture route: the photo's content cache key
# (``cache_key`` in ``src/domain/derived_keys.py``). Served picture urls carry ``c=<key>``, so a
# browser or phone holding the old picture of an edited photo fetches the new one. The server
# ignores the value: the bytes are named by the photo, never by the key.
CacheKeyQ = Annotated[
    str | None,
    Query(
        max_length=64,
        description='The photo content cache key the served url carries: a cache key only, the server ignores it.',
    ),
]


class IngestImageRequest(BaseModel):
    # extra='forbid' so a wrong-key body (e.g. {'paths': [...]} instead
    # of the real field) 422s instead of silently validating to defaults and
    # ingesting nothing. Subclasses (IngestBatchItem) inherit this.
    model_config = ConfigDict(extra='forbid')

    path: str = Field(..., description='Absolute path to a JPEG on a mounted volume')
    source: str = Field(default='unknown', description='Source tag (e.g. hdd01, dataset_a)')


class IngestImageResponse(BaseModel):
    status: Literal['success', 'duplicate', 'failed']
    image_id: str = ''
    image_path: str
    imohash: str = ''
    n_crops: int = 0
    n_regions: int = 0
    # Of n_crops: items stored with / without a vector. n_not_embedded mixes policy
    # skips with encoder failures; n_embed_failed (embedding_state 'failed') counts
    # only the failures, which are a warning, not a success.
    n_embedded: int = 0
    n_not_embedded: int = 0
    n_embed_failed: int = 0
    # Detections the project's detect filter dropped (never stored; not in n_crops).
    n_filtered: int = 0
    error: str | None = None
    # A stable machine code alongside the message, e.g.
    # 'unservable_path', 'unsupported_type', 'decode_failed', 'too_large',
    # 'detector_infer', 'bulk_index' -- always present when status=='failed',
    # null otherwise. Lets a client group/label failures without parsing
    # `error`'s prose.
    error_kind: str | None = None
    # The client-supplied identifier for a byte-upload ingest. Null for a server-path
    # ingest (image_path already IS the client-meaningful identifier). image_path names only
    # what the request named; the wire serves no stored key.
    source_identifier: str | None = None
    # The later detectors that failed for this image: the image still ingests with the boxes of
    # the other detectors, but a caller that asked for a detector needs to know it never ran.
    detector_errors: list[DetectorError] = Field(default_factory=list)
    refreshed: bool = Field(
        default=False,
        description='True when the file at this path was edited in place: the photo kept its id and '
        'its user state and was read again from the new bytes.',
    )
    human_geometry_kept: int = Field(
        default=0,
        description='On a refresh whose geometry changed (a crop or a rotation): how many human '
        'boxes and faces were kept where they were, not moved or deleted.',
    )


class BatchIngestSummaryResponse(BaseModel):
    successful: int = 0
    duplicates: int = 0
    failed: int = 0
    crops_indexed: int = 0
    # Count of images (among 'successful') where a later detector failed.
    detector_failures: int = 0
    n_embedded: int = 0
    n_not_embedded: int = 0
    n_embed_failed: int = 0
    n_filtered: int = 0
    # Core library only (zero elsewhere): see IngestSummary.
    indexed_global: int = 0
    indexed_vehicles: int = 0
    indexed_people: int = 0
    indexed_faces: int = 0
    indexed_ocr: int = 0
    near_duplicates: int = 0


class CurationBatchIngestResponse(BaseModel):
    status: Literal['success', 'partial', 'error']
    summary: BatchIngestSummaryResponse
    results: list[IngestImageResponse] = Field(default_factory=list)


def image_response(result: IngestResult) -> IngestImageResponse:
    """One service result as its wire entry."""
    return IngestImageResponse(
        status=result.status,
        image_id=result.image_id,
        image_path=result.image_path,
        imohash=result.imohash,
        n_crops=result.n_crops,
        n_regions=result.n_region_queued,
        n_embedded=result.n_embedded,
        n_not_embedded=result.n_not_embedded,
        n_embed_failed=result.n_embed_failed,
        n_filtered=result.n_filtered,
        error=result.error,
        error_kind=result.error_kind,
        source_identifier=result.source_identifier,
        detector_errors=result.detector_errors,
        refreshed=result.refreshed,
        human_geometry_kept=result.human_geometry_kept,
    )


def batch_response(
    batch_result: BatchIngestResult | None,
    failed_early: Sequence[IngestImageResponse],
    already_erased: Sequence[IngestImageResponse] = (),
) -> CurationBatchIngestResponse:
    """Merge per-item pre-flight failures, and the files whose content was erased earlier (answered
    ``duplicate`` with no ``image_id``), with a service ``BatchIngestResult``."""
    results = [*failed_early, *already_erased]
    summary = BatchIngestSummaryResponse(failed=len(failed_early), duplicates=len(already_erased))
    if batch_result is not None:
        results.extend(image_response(r) for r in batch_result.results)
        summary.successful += batch_result.summary.successful
        summary.duplicates += batch_result.summary.duplicates
        summary.failed += batch_result.summary.failed
        summary.crops_indexed += batch_result.summary.crops_indexed
        summary.detector_failures += batch_result.summary.detector_failures
        summary.n_embedded += batch_result.summary.n_embedded
        summary.n_not_embedded += batch_result.summary.n_not_embedded
        summary.n_embed_failed += batch_result.summary.n_embed_failed
        summary.n_filtered += batch_result.summary.n_filtered
        summary.indexed_global += batch_result.summary.indexed_global
        summary.indexed_vehicles += batch_result.summary.indexed_vehicles
        summary.indexed_people += batch_result.summary.indexed_people
        summary.indexed_faces += batch_result.summary.indexed_faces
        summary.indexed_ocr += batch_result.summary.indexed_ocr
        summary.near_duplicates += batch_result.summary.near_duplicates

    status: Literal['success', 'partial', 'error']
    if summary.failed == 0:
        status = 'success'
    elif summary.successful == 0:
        status = 'error'
    else:
        status = 'partial'
    return CurationBatchIngestResponse(status=status, summary=summary, results=results)


def object_outcome_response(outcome: ObjectIngestOutcome) -> CurationBatchIngestResponse:
    """The answer of an ingest by object key: the objects already stored (``duplicate``) first,
    then the objects that never reached the ingest flow and the flow's own results."""
    response = batch_response(outcome.batch, [image_response(r) for r in outcome.failed])
    response.results = [*(image_response(r) for r in outcome.duplicates), *response.results]
    response.summary.duplicates += len(outcome.duplicates)
    return response
