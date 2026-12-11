"""The flow of ``POST /internal/ingest/v1/uploaded``: the photos the Rust front landed for one upload.

The front has already read, hashed and size-checked every photo; this flow keeps them in the
durable store (one ``keep`` call, the front names each file by its content), runs the ingest flow
on the kept files (:func:`~src.services.curation.upload_ingest.ingest_landed`) and answers one result
per photo in the order they were sent. A kept video (by its extension) is registered as a library item
instead (:func:`~src.services.library.video.uploads.register_landed_videos`): the photo engine never
sees it. A photo the front could not keep fails alone; a front that
cannot answer, an engine that is not ready or a busy database make the whole request retryable
(503 with ``Retry-After``, nothing of it stored in the library).

No database session is open while the front or the engine is called: the project lookup
(:func:`~src.services.projects.store.slug_for_key`) is a short deployment transaction of its own,
closed before it returns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from src.clients import photo_path, photo_path_keys
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.accounts import quota
from src.services.curation.ingest_library_settings import project_recipe
from src.services.curation.ingest_models import BatchIngestResult, IngestResult
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.curation.upload_ingest import ingest_landed
from src.services.library.video.uploads import (
    LandedVideo,
    is_video,
    register_landed_videos,
    with_results,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.clients.photo_path import KeptFile
    from src.schemas.curation.internal_ingest import UploadedPhoto, UploadedRequest
    from src.services.curation.ingest import CurationIngestService
    from src.services.curation.ingest_recipe import IngestRecipe

#: The photo was not kept in the durable store; ``error`` carries the front's reason.
ERROR_KIND_KEEP_FAILED = 'keep_failed'


async def _keep(
    request: UploadedRequest, photos: Sequence[UploadedPhoto]
) -> list[KeptFile | PhotoPathError]:
    try:
        return await photo_path.get_photo_path_client().keep(
            request.project_key, [p.key for p in photos]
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
    videos: dict[int, IngestResult],
) -> BatchIngestResult:
    """One result per photo in request order: the ingest results of the kept photos, the registration
    results of the kept videos and the failures of the others; the totals are the ingest totals plus
    the videos and the photos that were not kept."""
    results: list[IngestResult] = []
    for position in range(len(request.photos)):
        if position in failures:
            results.append(failures[position])
        elif position in videos:
            results.append(videos[position])
        else:
            assert kept_batch is not None  # a photo that was kept has a batch
            results.append(kept_batch.results[kept_at[position]])
    summary = with_results(kept_batch, list(videos.values())).summary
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
    request: UploadedRequest,
    *,
    registry: Any,
    recipe: IngestRecipe | None = None,
    identifiers_of: Sequence[str | None] | None = None,
    client_metadata_of: Sequence[dict[str, Any] | None] | None = None,
    refused: Mapping[int, IngestResult] | None = None,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None = None,
) -> BatchIngestResult:
    """Keep the request's landed photos, ingest the kept files and return one result per photo.

    ``recipe`` is the project's ingest recipe when it is not the workspace one (the core library); with none the project's
    own is used, narrowed by the request's ``stages`` (the stages this run skips; a ``stages`` that turns on what the
    choice has off is refused with 422 before any photo is kept);
    ``identifiers_of`` replaces the front's identifiers as each photo's recorded client id (``None``
    records none); ``client_metadata_of`` is each photo's client metadata, by position; ``refused`` holds the photos that fail before anything is kept, by position.
    ``service_factory`` builds the ingest service where the app's own is not there (a worker: the app's encoder
    is bound by the API's startup only); with none, the app's is used and ``recipe`` applies.

    The owner's quota is checked first: a batch that would pass it is refused whole (413 ``quota_exceeded``,
    :class:`~src.services.accounts.AccountRefusalError`) and nothing is kept. Every landed byte counts there, a
    repeat of a stored photo too: the check cannot know which are repeats. The guarantee is the check of each
    photo in the transaction that stores it (:func:`src.services.accounts.quota.admit`).

    Raises :class:`~src.core.exceptions.EngineUnavailableError` (503) when the front cannot keep
    the photos or every new photo met an engine that was not ready (the ingest flow raises it).
    """
    if recipe is None and service_factory is None and request.stages is not None:
        recipe = await project_recipe(request.stages)
    refused = refused or {}
    live = [p for position, p in enumerate(request.photos) if position not in refused]
    if live:
        await quota.precheck_project(current_project_id(), sum(p.size for p in live))
    kept = await _keep(request, live) if live else []
    files: list[PhotoFile] = []
    paths: list[str] = []
    identifiers: list[str | None] = []
    metadata: list[dict[str, Any] | None] = []
    kept_at: dict[int, int] = {}
    landed_videos: dict[int, LandedVideo] = {}
    failures: dict[int, IngestResult] = dict(refused)
    outcomes = iter(kept)
    for position, photo in enumerate(request.photos):
        if position in refused:
            continue
        outcome = next(outcomes)
        if isinstance(outcome, PhotoPathError):
            failures[position] = _keep_failure(photo, outcome)
            continue
        if is_video(photo.extension):
            landed_videos[position] = LandedVideo(
                outcome.key,
                photo.identifier if identifiers_of is None else identifiers_of[position],
                ContentRef(size=photo.size, imohash=photo.imohash, sha256=photo.sha256),
            )
            continue
        kept_at[position] = len(files)
        files.append(
            PhotoFile(
                key=outcome.key,
                content=ContentRef(size=photo.size, imohash=photo.imohash, sha256=photo.sha256),
            )
        )
        paths.append(photo_path_keys.kept_location(outcome.key))
        identifiers.append(photo.identifier if identifiers_of is None else identifiers_of[position])
        metadata.append(None if client_metadata_of is None else client_metadata_of[position])

    batch: BatchIngestResult | None = None
    if files:
        service = await (
            service_factory() if service_factory else get_ingest_service(registry, recipe)
        )
        batch = await ingest_landed(
            service,
            files,
            image_paths=paths,
            source=request.source,
            identifiers=identifiers,
            run_id=request.run_id,
            client_metadata=metadata if client_metadata_of is not None else None,
        )
    registered = (
        await register_landed_videos(list(landed_videos.values()), source=request.source)
        if landed_videos
        else []
    )
    return _merge(
        request, kept_at, batch, failures, dict(zip(landed_videos, registered, strict=True))
    )
