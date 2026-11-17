"""The flow of ``POST /internal/ingest/v1/uploaded``: the photos the Rust front landed for one upload.

The front has already read, hashed and size-checked every photo; this flow keeps them in the
durable store (one ``keep`` call, the front names each file by its content), runs the ingest flow
on the kept files (:func:`~src.services.curation.upload_ingest.ingest_landed`) and answers one result
per photo in the order they were sent. A photo the front could not keep fails alone; a front that
cannot answer, an engine that is not ready or a busy database make the whole request retryable
(503 with ``Retry-After``, nothing of it stored in the library).

No database session is open while the front or the engine is called: the project lookup
(:func:`slug_for_key`) opens a short session of its own and closes it before it returns.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.clients import photo_path
from src.clients.photo_path import MAX_ITEMS, PhotoPathError, PhotoPathUnavailableError
from src.core.exceptions import EngineUnavailableError
from src.db.repos import projects as projects_repo
from src.db.session import async_session_factory
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.curation.upload_ingest import ingest_landed


if TYPE_CHECKING:
    from src.clients.photo_path import KeptFile

#: The photo was not kept in the durable store; ``error`` carries the front's reason.
ERROR_KIND_KEEP_FAILED = 'keep_failed'

_IMOHASH = re.compile(r'[0-9a-f]{32}')
_SHA256 = re.compile(r'[0-9a-f]{64}')


class UploadedPhoto(BaseModel):
    """One photo the front landed: its landing key and what the front measured of it."""

    model_config = ConfigDict(extra='forbid')

    index: int = Field(ge=0)
    key: str = Field(min_length=1)
    identifier: str = Field(min_length=1)
    extension: str
    size: int = Field(ge=0)
    imohash: str = Field(pattern=_IMOHASH.pattern)
    sha256: str = Field(pattern=_SHA256.pattern)


class UploadedRequest(BaseModel):
    """The body of ``POST /internal/ingest/v1/uploaded`` (interface section 4.2)."""

    model_config = ConfigDict(extra='forbid')

    project_key: int
    source: str = 'upload'
    run_id: str | None = None
    photos: list[UploadedPhoto] = Field(min_length=1, max_length=MAX_ITEMS)

    @model_validator(mode='after')
    def _photos_are_this_project_in_order(self) -> UploadedRequest:
        prefix = f'landing/{self.project_key}/'
        for position, photo in enumerate(self.photos):
            if photo.index != position:
                msg = (
                    f'photos[{position}] has index {photo.index}; photos come in index order from 0'
                )
                raise ValueError(msg)
            if not photo.key.startswith(prefix):
                msg = f'photos[{position}].key {photo.key!r} is not a landing key of project {self.project_key}'
                raise ValueError(msg)
        return self


async def slug_for_key(project_key: int) -> str | None:
    """The slug of the project the front names by its lock key; ``None`` when no project has it.

    Opens its own session and closes it before returning, so nothing is held across the calls that
    follow."""
    async with async_session_factory()() as session:
        row = await projects_repo.get_by_lock_key(session, project_key)
    return None if row is None else row.slug


async def _keep(request: UploadedRequest) -> list[KeptFile | PhotoPathError]:
    try:
        return await photo_path.get_photo_path_client().keep(
            request.project_key, [p.key for p in request.photos]
        )
    except PhotoPathUnavailableError as exc:
        msg = f'the photo store could not keep the uploaded photos now: {exc}'
        raise EngineUnavailableError(msg) from exc


def _keep_failure(photo: UploadedPhoto, error: PhotoPathError) -> IngestResult:
    return IngestResult(
        status='failed',
        image_path=photo.identifier,
        imohash=photo.imohash,
        error=f'could not keep the upload ({error.kind}): {error.detail}',
        error_kind=ERROR_KIND_KEEP_FAILED,
        source_identifier=photo.identifier,
    )


def _merge(
    request: UploadedRequest,
    kept_at: dict[int, int],
    kept_batch: BatchIngestResult | None,
    failures: dict[int, IngestResult],
) -> BatchIngestResult:
    """One result per photo in request order: the ingest results of the kept photos and the
    failures of the others; the totals are the ingest totals plus the photos that were not kept."""
    results: list[IngestResult] = []
    for position in range(len(request.photos)):
        if position in failures:
            results.append(failures[position])
        else:
            assert kept_batch is not None  # a photo that was kept has a batch
            results.append(kept_batch.results[kept_at[position]])
    summary = IngestSummary() if kept_batch is None else kept_batch.summary.model_copy()
    summary.failed += len(failures)
    status: Literal['success', 'partial', 'error']
    if summary.failed == 0:
        status = 'success'
    elif summary.successful == 0 and summary.duplicates == 0:
        status = 'error'
    else:
        status = 'partial'
    return BatchIngestResult(status=status, summary=summary, results=results)


async def ingest_uploaded(
    request: UploadedRequest, *, opensearch: Any, registry: Any
) -> BatchIngestResult:
    """Keep the request's landed photos, ingest the kept files and return one result per photo.

    Raises :class:`~src.core.exceptions.EngineUnavailableError` (503) when the front cannot keep
    the photos or every new photo met an engine that was not ready (the ingest flow raises it).
    """
    kept = await _keep(request)
    files: list[PhotoFile] = []
    paths: list[str] = []
    identifiers: list[str | None] = []
    kept_at: dict[int, int] = {}
    failures: dict[int, IngestResult] = {}
    for position, (photo, outcome) in enumerate(zip(request.photos, kept, strict=True)):
        if isinstance(outcome, PhotoPathError):
            failures[position] = _keep_failure(photo, outcome)
            continue
        kept_at[position] = len(files)
        files.append(
            PhotoFile(
                key=outcome.key,
                content=ContentRef(size=photo.size, imohash=photo.imohash, sha256=photo.sha256),
            )
        )
        paths.append(str(photo_path.key_path(outcome.key)))
        identifiers.append(photo.identifier)

    batch: BatchIngestResult | None = None
    if files:
        service = await get_ingest_service(opensearch, registry)
        batch = await ingest_landed(
            service,
            files,
            image_paths=paths,
            source=request.source,
            identifiers=identifiers,
            run_id=request.run_id,
        )
    return _merge(request, kept_at, batch, failures)
