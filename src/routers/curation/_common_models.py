"""Wire models for the image ingest routes, shared by ingest, ingest_objects and the internal
upload route. The other route groups keep theirs in sibling _*_models modules."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.ingest_models import BatchIngestResult, IngestResult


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
    # The client-supplied identifier for a byte-upload ingest, where
    # image_path is now the server-persisted path. Null for a server-path
    # ingest (image_path already IS the client-meaningful identifier).
    source_identifier: str | None = None
    # set when a configured secondary detector call failed for this
    # image (e.g. a Triton DEADLINE_EXCEEDED) -- the image still ingests
    # successfully on the primary detector's output alone, but a caller
    # asking for a secondary classifier needs to know it never ran.
    secondary_detector_error: str | None = None


class BatchIngestSummaryResponse(BaseModel):
    successful: int = 0
    duplicates: int = 0
    failed: int = 0
    crops_indexed: int = 0
    # count of images (among 'successful') where the configured
    # secondary detector call failed and was silently skipped before this
    # fix. Previously only a per-image 'warning' log line, invisible here.
    secondary_detector_failures: int = 0
    n_embedded: int = 0
    n_not_embedded: int = 0
    n_embed_failed: int = 0
    n_filtered: int = 0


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
        secondary_detector_error=result.secondary_detector_error,
    )


def batch_response(
    batch_result: BatchIngestResult | None, failed_early: Sequence[IngestImageResponse]
) -> CurationBatchIngestResponse:
    """Merge per-item pre-flight failures with a service ``BatchIngestResult``."""
    results = list(failed_early)
    summary = BatchIngestSummaryResponse(failed=len(failed_early))
    if batch_result is not None:
        results.extend(image_response(r) for r in batch_result.results)
        summary.successful += batch_result.summary.successful
        summary.duplicates += batch_result.summary.duplicates
        summary.failed += batch_result.summary.failed
        summary.crops_indexed += batch_result.summary.crops_indexed
        summary.secondary_detector_failures += batch_result.summary.secondary_detector_failures
        summary.n_embedded += batch_result.summary.n_embedded
        summary.n_not_embedded += batch_result.summary.n_not_embedded
        summary.n_embed_failed += batch_result.summary.n_embed_failed
        summary.n_filtered += batch_result.summary.n_filtered

    status: Literal['success', 'partial', 'error']
    if summary.failed == 0:
        status = 'success'
    elif summary.successful == 0:
        status = 'error'
    else:
        status = 'partial'
    return CurationBatchIngestResponse(status=status, summary=summary, results=results)
