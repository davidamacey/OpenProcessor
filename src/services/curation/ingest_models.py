"""Wire models for the curation ingest pipeline.

Kept in their own module so :mod:`src.services.curation.ingest` and
:mod:`src.services.curation.ingest_batch` can both depend on them
without importing each other at module scope.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.domain.photo_refresh import PATH_HELD_TWICE, TOUCHED_REFUSAL


# Stable machine error codes, served alongside the free-text
# ``error`` message on a failed ingest item. Not an exhaustive enum on
# the wire model (a future failure mode should still surface a message
# even if this list hasn't been extended for it) but every current
# writer uses one of these.
ERROR_KIND_EMPTY = 'empty'
ERROR_KIND_UNSERVABLE_PATH = 'unservable_path'
ERROR_KIND_UNSUPPORTED_TYPE = 'unsupported_type'
ERROR_KIND_TOO_LARGE = 'too_large'
ERROR_KIND_DECODE_FAILED = 'decode_failed'
ERROR_KIND_DETECTOR_INFER = 'detector_infer'
# A file with a camera RAW's name that ExifTool reads as no RAW. (A RAW with no usable JPEG inside is no failure: the
# engine decodes the RAW itself.)
ERROR_KIND_NOT_A_RAW = 'not_a_raw'
# A camera RAW (or a TIFF with a RAW's name) the engine read as damaged: neither the JPEG inside the RAW nor the RAW
# itself, or the TIFF, opens in any decoder. The file stays as it is; nothing is guessed.
ERROR_KIND_UNDECODABLE_PICTURE = 'undecodable_picture'
ERROR_KIND_BULK_INDEX = 'bulk_index'
# The owner's quota has no room for the stored original; the batch before it was within the quota.
ERROR_KIND_QUOTA_EXCEEDED = 'quota_exceeded'
ERROR_KIND_BLUR = 'blur_failed'
# The engine or the database could not take the photo now; nothing is wrong with the file.
ERROR_KIND_ENGINE_UNAVAILABLE = 'engine_unavailable'
ERROR_KIND_DATABASE_BUSY = 'database_busy'
# A folder file's bytes changed with no sign of an edit (same version, or an older mtime than the photo's
# first ingest: bit rot), or the file is a video: the photo is kept as it is and the health job keeps the finding.
ERROR_KIND_CONTENT_CHANGED_IN_PLACE = TOUCHED_REFUSAL
# Two present photos hold the file's key and neither holds its bytes: a repair decides, a retry cannot.
ERROR_KIND_PATH_HELD_TWICE = PATH_HELD_TWICE
# Another run stored or refreshed the same file between this run's read and its write; the retry reads it again.
ERROR_KIND_CHANGED_MEANWHILE = 'changed_meanwhile'
# A bulk run's batch whose 503 or connection retries ran out (set by the run, not by the route).
ERROR_KIND_BUSY = 'busy'
# Failures that say nothing about the file: a retry later can succeed, so a bulk run never counts
# one as an attempt (``bulk_ingest/source_queue.py`` turns each into a ``retry_at`` pause).
TRANSIENT_ERROR_KINDS = frozenset(
    {
        ERROR_KIND_ENGINE_UNAVAILABLE,
        ERROR_KIND_DATABASE_BUSY,
        ERROR_KIND_BUSY,
        ERROR_KIND_CHANGED_MEANWHILE,
    }
)


class DetectorError(BaseModel):
    """A later detector the engine reported as failed for one photo; the other detectors' boxes
    stand. ``detector`` is the detector's index in the plan (0 is the main one)."""

    detector: int
    model: str
    error: str


class IngestSummary(BaseModel):
    successful: int = 0
    duplicates: int = 0
    failed: int = 0
    crops_indexed: int = 0
    # Count of images where a later detector failed (the image still ingests with the boxes of
    # the other detectors).
    detector_failures: int = 0
    # Stored items with / without a vector; of the latter, n_embed_failed are the
    # encoder failures (the rest were not embedded by policy: see embedding_state).
    n_embedded: int = 0
    n_not_embedded: int = 0
    n_embed_failed: int = 0
    # Detections the project's detect filter dropped (never stored).
    n_filtered: int = 0
    # Images per decode route (src/domain/decode_route.py); a duplicate or an image that failed
    # before decode has none, so the counts add up to the images this call decoded.
    decode_routes: dict[str, int] = Field(default_factory=dict)
    # What a core-library batch left indexed (zero for every other project): photos with a frame
    # vector, vehicles, people, faces, photos with text, and photos with near-duplicate candidates.
    indexed_global: int = 0
    indexed_vehicles: int = 0
    indexed_people: int = 0
    indexed_faces: int = 0
    indexed_ocr: int = 0
    near_duplicates: int = 0


class IngestResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: Literal['success', 'duplicate', 'failed'] = 'success'
    image_id: str = ''
    image_path: str = ''
    imohash: str = ''
    n_crops: int = 0
    crops_created: int = 0
    crops_updated: int = 0
    crops_preserved_human: int = 0
    crops_final_conflicts: int = 0
    # How many of ``n_crops`` got a vector / did not (``embedding_state`` on
    # the item says why).
    n_embedded: int = 0
    n_not_embedded: int = 0
    # Of n_not_embedded: the encoder raised (embedding_state 'failed'), as opposed
    # to an ingest policy skipping the item.
    n_embed_failed: int = 0
    # Detections the detect filter dropped before storing (not part of ``n_crops``).
    n_filtered: int = 0
    # Items this ingest seeded ``pending_detection`` for the region worker
    # (0 when no region profile is active).
    n_region_queued: int = 0
    error: str | None = None
    error_kind: str | None = None
    # ``stage=... cause=... attempts=N waited_s=...`` when the request's budget for a stage ended
    # the photo (not a wire field: the route answers 503 and names it in the detail).
    stage_timeout: str | None = None
    # The client-supplied identifier, for a byte-upload ingest
    # where image_path is now the server-persisted path.
    source_identifier: str | None = None
    # The later detectors that failed for this image (ingest still succeeds with the others' boxes).
    detector_errors: list[DetectorError] = Field(default_factory=list)
    # How this image's pixels were decoded (src/domain/decode_route.py); null for a duplicate or
    # an image that failed before decode.
    decode_route: str | None = None
    # An in-place edit of a folder file: the photo kept its id and user state and was read again.
    refreshed: bool = False
    # With a refresh whose geometry changed: the human boxes and faces kept where they were.
    human_geometry_kept: int = 0


class BatchIngestResult(BaseModel):
    status: Literal['success', 'partial', 'error'] = 'success'
    summary: IngestSummary = Field(default_factory=IngestSummary)
    results: list[IngestResult] = Field(default_factory=list)


__all__ = [
    'ERROR_KIND_BUSY',
    'ERROR_KIND_CHANGED_MEANWHILE',
    'ERROR_KIND_CONTENT_CHANGED_IN_PLACE',
    'ERROR_KIND_DATABASE_BUSY',
    'ERROR_KIND_ENGINE_UNAVAILABLE',
    'ERROR_KIND_PATH_HELD_TWICE',
    'TRANSIENT_ERROR_KINDS',
    'BatchIngestResult',
    'DetectorError',
    'IngestResult',
    'IngestSummary',
]
