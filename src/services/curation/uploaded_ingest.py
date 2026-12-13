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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from src.clients import photo_path, photo_path_keys
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import ContentRef, PhotoFile
from src.services.accounts import quota
from src.services.curation.ingest_library_settings import project_recipe, project_recipes
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.curation.upload_ingest import ingest_landed
from src.services.library.video.upload_choice import requested_documents
from src.services.library.video.uploads import (
    LandedVideo,
    is_video,
    register_landed_videos,
    with_results,
)


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    from src.clients.photo_path import KeptFile
    from src.domain.processing_choice import ProcessingStage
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


def _sum_summaries(parts: Sequence[IngestSummary]) -> IngestSummary:
    """The summary of several ingest calls: every count added, the per-route decode counts added by route."""
    total = IngestSummary()
    for part in parts:
        for name in IngestSummary.model_fields:
            if name == 'decode_routes':
                for route, count in part.decode_routes.items():
                    total.decode_routes[route] = total.decode_routes.get(route, 0) + count
            else:
                setattr(total, name, getattr(total, name) + getattr(part, name))
    return total


def _join_batches(
    order: Sequence[Sequence[int]], batches: Sequence[BatchIngestResult]
) -> BatchIngestResult:
    """One batch from the batches of the stage-set groups: ``order[g]`` are the positions (among the
    kept photos) of group ``g``'s photos, in the group's order, so the results come back in the
    kept photos' order."""
    results: list[IngestResult | None] = [None] * sum(len(positions) for positions in order)
    for positions, batch in zip(order, batches, strict=True):
        for position, result in zip(positions, batch.results, strict=True):
            results[position] = result
    summary = _sum_summaries([b.summary for b in batches])
    status: Literal['success', 'partial', 'error']
    if summary.failed == 0:
        status = 'success'
    elif summary.successful == 0 and summary.duplicates == 0:
        status = 'error'
    else:
        status = 'partial'
    return BatchIngestResult(
        status=status, summary=summary, results=[r for r in results if r is not None]
    )


async def _recipes_for(
    request: UploadedRequest,
    recipe: IngestRecipe | None,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None,
) -> list[IngestRecipe] | None:
    """One recipe per request photo when any photo carries its own stage set, else ``None`` (the
    request's one recipe applies).

    Raises:
        ValueError: a photo has its own set and the caller fixed the recipe or the service.
    """
    if not any(photo.stages is not None for photo in request.photos):
        return None
    if recipe is not None or service_factory is not None:
        msg = "per-photo stage sets need the project's own recipe: the caller gave a recipe or a service"
        raise ValueError(msg)
    return await project_recipes(request.stages, [photo.stages for photo in request.photos])


async def _ingest_kept(
    files: Sequence[PhotoFile],
    *,
    paths: Sequence[str],
    identifiers: Sequence[str | None],
    client_metadata: list[dict[str, Any] | None] | None,
    request: UploadedRequest,
    registry: Any,
    recipe: IngestRecipe | None,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None,
    recipes: Sequence[IngestRecipe] | None,
) -> BatchIngestResult:
    """Ingest the kept photo files: one call for the request, or, with ``recipes`` (one per file), one
    call per distinct effective stage set, in the order the sets first appear, joined back into the
    files' order. The calls run one after another: a project's ingest is not fanned out in a request."""
    if recipes is None:
        service = await (
            service_factory() if service_factory else get_ingest_service(registry, recipe)
        )
        return await ingest_landed(
            service,
            files,
            image_paths=paths,
            source=request.source,
            identifiers=identifiers,
            run_id=request.run_id,
            client_metadata=client_metadata,
        )
    groups: dict[frozenset[ProcessingStage], list[int]] = {}
    for at, group_recipe in enumerate(recipes):
        groups.setdefault(group_recipe.choice.stages, []).append(at)
    batches: list[BatchIngestResult] = []
    for members in groups.values():
        service = await get_ingest_service(registry, recipes[members[0]])
        batches.append(
            await ingest_landed(
                service,
                [files[at] for at in members],
                image_paths=[paths[at] for at in members],
                source=request.source,
                identifiers=[identifiers[at] for at in members],
                run_id=request.run_id,
                client_metadata=(
                    None if client_metadata is None else [client_metadata[at] for at in members]
                ),
            )
        )
    return _join_batches(list(groups.values()), batches)


async def _video_choices(
    request: UploadedRequest, refused: Mapping[int, IngestResult]
) -> dict[int, dict[str, Any]]:
    """The own choice of each video that asked for one, by position, resolved against the library's before any photo
    is kept (422 ``processing_invalid`` for a choice that breaks the rules or widens the library's)."""
    asking = {
        position: photo.video
        for position, photo in enumerate(request.photos)
        if photo.video is not None and position not in refused
    }
    if not asking:
        return {}
    documents = await requested_documents(current_project_id(), list(asking.values()))
    return {
        position: document
        for position, document in zip(asking, documents, strict=True)
        if document is not None
    }


@dataclass(frozen=True)
class _Plan:
    """What the request fixes before any photo is kept or ingested: the project's recipe, one recipe per photo when
    any photo carries its own stage set, and the own choice of each video that asked for one."""

    recipe: IngestRecipe | None
    recipes: list[IngestRecipe] | None
    choices: dict[int, dict[str, Any]]


async def _prepare(
    request: UploadedRequest,
    recipe: IngestRecipe | None,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None,
    refused: Mapping[int, IngestResult],
) -> _Plan:
    """Resolve the request's stage sets and video choices: a set or choice that breaks the rules is refused here
    (422), so :func:`ingest_uploaded` runs it before any photo is kept."""
    recipes = await _recipes_for(request, recipe, service_factory)
    if (
        recipes is None
        and recipe is None
        and service_factory is None
        and request.stages is not None
    ):
        recipe = await project_recipe(request.stages)
    return _Plan(recipe, recipes, await _video_choices(request, refused))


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
    choice has off is refused with 422 before any photo is kept) and then by each photo's own ``stages``: the photos
    are grouped by their effective stage set and each group is one ingest call with its own recipe (a photo's set can
    only narrow the request's; more than ``MAX_STAGE_SETS_PER_REQUEST`` different sets is 422 ``too_many_stage_sets``,
    :func:`~src.services.curation.ingest_library_settings.project_recipes`). A ``recipe`` or ``service_factory`` given
    by the caller fixes the stage set, so it cannot be combined with a photo's own (``ValueError``);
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
    refused = refused or {}
    plan = await _prepare(request, recipe, service_factory, refused)
    live = [p for position, p in enumerate(request.photos) if position not in refused]
    if live:
        await quota.precheck_project(current_project_id(), sum(p.size for p in live))
    kept = await _keep(request, live) if live else []
    return await _ingest_kept_files(
        request,
        kept,
        plan,
        registry=registry,
        identifiers_of=identifiers_of,
        client_metadata_of=client_metadata_of,
        refused=refused,
        service_factory=service_factory,
    )


async def ingest_kept_files(
    request: UploadedRequest,
    kept: Sequence[KeptFile | PhotoPathError],
    *,
    registry: Any,
    recipe: IngestRecipe | None = None,
    identifiers_of: Sequence[str | None] | None = None,
    client_metadata_of: Sequence[dict[str, Any] | None] | None = None,
    refused: Mapping[int, IngestResult] | None = None,
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None = None,
) -> BatchIngestResult:
    """Ingest photos that are kept already and return one result per request photo, in order.

    ``kept`` holds one outcome of the front's ``keep`` per request photo that is not in ``refused``, in request order
    (a :class:`~src.clients.photo_path_errors.PhotoPathError` fails that photo alone). The arguments are those of
    :func:`ingest_uploaded`, which is the quota check and the keep and then this. Nothing here checks the quota or
    keeps a file: a caller that kept the bytes when they arrived (the phone's upload job) has done both.

    Raises :class:`~src.core.exceptions.EngineUnavailableError` when every new photo met an engine that was not ready.
    """
    refused = refused or {}
    plan = await _prepare(request, recipe, service_factory, refused)
    return await _ingest_kept_files(
        request,
        kept,
        plan,
        registry=registry,
        identifiers_of=identifiers_of,
        client_metadata_of=client_metadata_of,
        refused=refused,
        service_factory=service_factory,
    )


async def _ingest_kept_files(
    request: UploadedRequest,
    kept: Sequence[KeptFile | PhotoPathError],
    plan: _Plan,
    *,
    registry: Any,
    identifiers_of: Sequence[str | None] | None,
    client_metadata_of: Sequence[dict[str, Any] | None] | None,
    refused: Mapping[int, IngestResult],
    service_factory: Callable[[], Awaitable[CurationIngestService]] | None,
) -> BatchIngestResult:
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
                plan.choices.get(position),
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
        batch = await _ingest_kept(
            files,
            paths=paths,
            identifiers=identifiers,
            client_metadata=metadata if client_metadata_of is not None else None,
            request=request,
            registry=registry,
            recipe=plan.recipe,
            service_factory=service_factory,
            recipes=None if plan.recipes is None else [plan.recipes[p] for p in kept_at],
        )
    registered = (
        await register_landed_videos(list(landed_videos.values()), source=request.source)
        if landed_videos
        else []
    )
    return _merge(
        request, kept_at, batch, failures, dict(zip(landed_videos, registered, strict=True))
    )
