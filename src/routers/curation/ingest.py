"""Curation router sub-module — ingest and status/lookup helpers.

``POST /ingest/image``, ``POST /ingest/batch`` and ``POST /ingest/upload``
are the generic curation ingest front door: they create ``images`` +
``items`` documents, backed by
:class:`~src.services.curation.ingest.CurationIngestService`. Importing
an already-labeled dataset is ``POST /datasets/imports`` (see
``datasets.py``) — the per-image
``/import_labels*`` routes this module used to carry are deleted
outright (no 410). Everything else in this
module (status/backlog introspection, the path-existence lookup) is
read queries over the record.

The ingest endpoints require a detector to be configured — a
``DetectionProfile`` naming a Triton model that already serves item
proposals for this deployment. Bring your own trained detector; this
module ships no domain-specific class taxonomy or detector weights.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated

from fastapi import HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from src.clients import photo_path, photo_path_errors, photo_path_keys
from src.config.direct_upload import direct_upload_enabled
from src.config.project_context import current_project, current_project_id
from src.config.projects import CORE_SLUG
from src.config.storage import allowed_source_roots
from src.core.db_session import DbSessionDep
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import EngineUnavailableError
from src.domain.content_ref import PhotoFile
from src.domain.display_names import model_display_name
from src.domain.ingest_words import status_note
from src.routers._errors import server_error
from src.routers.curation._common import RegistryDep, router
from src.routers.curation._common_models import (
    CurationBatchIngestResponse as _BatchIngestResponse,
    IngestImageRequest,
    IngestImageResponse,
    batch_response,
    image_response,
)
from src.routers.curation._ingest_config_models import (
    IngestBatchConfig,
    IngestConfigResponse,
    IngestDetectorInfo,
    IngestDetectorLabel,
    IngestRegionDrainConfig,
    IngestRegionDrainResponse,
    IngestStatusResponse,
    IngestUploadConfig,
    RegionDependencyStatusResponse,
    _PathLookupRequest,
    _PathLookupResponse,
)
from src.schemas.curation.processing import StageOverride
from src.services.core_ingest_adapter import core_totals
from src.services.curation.detector_vocabulary import detector_labels
from src.services.curation.image_serving import UNSERVABLE_PATH_ERROR, is_servable_image_path
from src.services.curation.ingest_detector import (
    IngestProfileUnresolvedError,
    refreshed_ingest_profiles,
)
from src.services.curation.ingest_models import ERROR_KIND_DECODE_FAILED, ERROR_KIND_UNSERVABLE_PATH
from src.services.curation.ingest_policy_store import get_ingest_policy
from src.services.curation.ingest_reads import ingest_summary, known_image_paths
from src.services.curation.ingest_service_factory import get_ingest_service
from src.services.library.erased_originals import erased_positions


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.config import DetectionProfile


async def _fingerprints(paths: Sequence[str]) -> list[PhotoFile | photo_path_errors.PhotoPathError]:
    """The file of each servable path, described by the front (one ``fingerprint`` call); an item
    the front cannot read is its :class:`~src.clients.photo_path_errors.PhotoPathError`."""
    keys = await asyncio.to_thread(lambda: [photo_path_keys.file_key(p) for p in paths])
    try:
        answers = await photo_path.get_photo_path_client().fingerprint(keys)
    except photo_path_errors.PhotoPathUnavailableError as exc:
        raise EngineUnavailableError(str(exc)) from exc
    return [
        a if isinstance(a, photo_path_errors.PhotoPathError) else PhotoFile(k, a)
        for a, k in zip(answers, keys, strict=True)
    ]


class IngestBatchItem(IngestImageRequest):
    """One batch entry: an image to ingest."""


class IngestBatchRequest(BaseModel):
    # extra='forbid' + a required, non-empty items list. Previously a
    # body with a wrong key (e.g. {'paths': [...]}) validated fine with
    # items defaulting to [] and the endpoint returned 200 status=success
    # with all-zero counts -- a silent no-op indistinguishable from "ingested
    # an empty batch on purpose". Both a stale key and a missing/empty
    # items list now 422 instead.
    model_config = ConfigDict(extra='forbid')

    items: list[IngestBatchItem] = Field(..., min_length=1)
    # Tag stamped on every images doc of this call (bulk ingest sets its run id).
    ingest_run_id: str | None = Field(default=None, min_length=1, max_length=64)
    stages: StageOverride | None = Field(
        default=None,
        description='The stages this batch skips; see `stages` of `POST .../ingest/bulk`.',
    )


@router.post('/ingest/image', dependencies=[DISK_GUARD], response_model=IngestImageResponse)
async def curation_ingest_image(
    body: IngestImageRequest,
    registry: RegistryDep,
) -> IngestImageResponse:
    """Ingest a single image from a path already reachable inside the container."""
    if not is_servable_image_path(body.path):
        raise HTTPException(status_code=422, detail=f'{body.path}: {UNSERVABLE_PATH_ERROR}')
    [file] = await _fingerprints([body.path])
    if isinstance(file, photo_path_errors.PhotoPathError):
        raise HTTPException(status_code=404, detail=f'cannot read {body.path}: {file.detail}')

    service = await get_ingest_service(registry)
    result = await service.ingest_one(file, body.path, source=body.source)
    return image_response(result)


@router.post('/ingest/batch', dependencies=[DISK_GUARD], response_model=_BatchIngestResponse)
async def curation_ingest_batch(
    body: IngestBatchRequest,
    registry: RegistryDep,
) -> _BatchIngestResponse:
    """Ingest a batch of images from paths already reachable inside the container.

    Every item shares its ``source`` tag independently; a per-item read
    failure is reported as a ``failed`` result rather than aborting the
    whole batch. To ingest an already-labeled dataset, use
    ``POST /datasets/imports``.

    The whole-image detector inference is issued in batched Triton calls
    (one per ``DetectionProfile.batch_limit`` chunk), so a larger batch
    is materially faster than the same images posted one at a time.
    """
    from src.config import get_curation_config

    max_items = get_curation_config().batch_max_items_per_request
    if len(body.items) > max_items:
        raise HTTPException(
            status_code=413,
            detail=f'{len(body.items)} items exceeds the per-request limit of {max_items}',
        )
    service = await get_ingest_service(registry, stages=body.stages)

    files: list[PhotoFile] = []
    paths: list[str] = []
    failed_early: list[IngestImageResponse] = []
    servable = []
    for item in body.items:
        if is_servable_image_path(item.path):
            servable.append(item)
        else:
            failed_early.append(
                IngestImageResponse(
                    status='failed',
                    image_path=item.path,
                    error=UNSERVABLE_PATH_ERROR,
                    error_kind=ERROR_KIND_UNSERVABLE_PATH,
                )
            )
    answers = await _fingerprints([i.path for i in servable]) if servable else []
    erased_early: list[IngestImageResponse] = []
    for item, file in zip(servable, answers, strict=True):
        if isinstance(file, photo_path_errors.PhotoPathError):
            failed_early.append(
                IngestImageResponse(
                    status='failed',
                    image_path=item.path,
                    error=f'cannot read {item.path}: {file.detail}',
                    error_kind=ERROR_KIND_DECODE_FAILED,
                )
            )
        else:
            files.append(file)
            paths.append(item.path)

    # A file whose content was erased from its source folder stays erased (owner ruling M13).
    erased = await erased_positions(current_project_id(), files)
    if erased:
        erased_early = [
            IngestImageResponse(
                status='duplicate',
                image_path=paths[i],
                error='the content was erased from this library; add it again by upload',
            )
            for i in sorted(erased)
        ]
        files = [f for i, f in enumerate(files) if i not in erased]
        paths = [p for i, p in enumerate(paths) if i not in erased]

    # The service stamps one source per call; honour the per-item tag when
    # the batch agrees on one (the common case — a driver tags a whole run).
    sources = {item.source for item in body.items}
    batch_result = (
        await service.ingest_batch(
            files,
            paths,
            source=sources.pop() if len(sources) == 1 else 'batch',
            ingest_run_id=body.ingest_run_id,
        )
        if files
        else None
    )
    if batch_result is not None and current_project().record.slug == CORE_SLUG:
        # a run of the core library: the counts a directory ingest reports
        batch_result.summary = await core_totals(batch_result)
    return batch_response(batch_result, failed_early, erased_early)


@router.get('/ingest/status', response_model=IngestStatusResponse)
async def ingest_status(
    session: DbSessionDep,
    run_id: Annotated[
        str | None,
        Query(description='Scope counts to one POST /ingest/upload run_id.'),
    ] = None,
) -> IngestStatusResponse:
    """Recent ingest summary — counts grouped by source.

    ``run_id`` scopes ``total``/``by_source``/``by_day`` to images carrying
    that ``ingest_run_id`` -- an upload run's own images doc field,
    set by ``POST /ingest/upload``'s optional ``run_id`` form field.
    """
    try:
        summary = await ingest_summary(session, run_id)
    except Exception as exc:
        raise server_error(503, 'database unavailable', exc) from exc
    return IngestStatusResponse(**summary, note=status_note(summary['total']))


def _detector_info(profile: DetectionProfile) -> IngestDetectorInfo | None:
    """Read-only description of the ingest detector; ``None`` when unconfigured."""
    if not profile.detector_model:
        return None
    labels = detector_labels(profile)
    return IngestDetectorInfo(
        model=profile.detector_model,
        display_name=model_display_name(profile.detector_model),
        version=profile.detector_version,
        input_size=profile.input_size,
        assigns_class=profile.assigns_class,
        confidence_floor_applies=profile.assigns_class,
        n_labels=len(labels),
        labels=[IngestDetectorLabel(class_id=x.class_id, name=x.name, slug=x.slug) for x in labels],
    )


@router.get('/ingest/config', response_model=IngestConfigResponse)
async def ingest_config() -> IngestConfigResponse:
    """Typed ingest capability + limits.

    ``upload``/``batch``/``region_drain`` are all real config, not
    hardcoded client-side constants: ``upload.max_images_per_request`` /
    ``max_bytes_per_request`` / ``accepted_extensions`` are enforced (413 /
    per-item ``unsupported_type``) by ``POST /ingest/upload``;
    ``batch.max_items`` is enforced by ``POST /ingest/batch``;
    ``region_drain.*`` are the parameters ``GET /ingest/region_drain``'s
    stability verdict uses.
    """
    from src.config import get_curation_config
    from src.services.curation.region_drain import (
        region_drain_poll_interval_s,
        region_drain_stable_polls,
    )

    cfg = get_curation_config()
    policy = await get_ingest_policy()
    try:
        detector = _detector_info((await refreshed_ingest_profiles()).detectors[0])
    except (ValueError, IngestProfileUnresolvedError) as exc:
        raise server_error(503, 'ingest misconfigured', exc) from exc
    return IngestConfigResponse(
        upload=IngestUploadConfig(
            max_images_per_request=cfg.upload_max_images_per_request,
            max_bytes_per_request=cfg.upload_max_bytes_per_request,
            accepted_extensions=list(cfg.upload_accepted_extensions),
            persists_bytes=True,
            direct=direct_upload_enabled(),
        ),
        batch=IngestBatchConfig(
            max_items=cfg.batch_max_items_per_request,
            source_roots=[str(r) for r in allowed_source_roots(cfg)],
        ),
        region_drain=IngestRegionDrainConfig(
            poll_interval_s=region_drain_poll_interval_s(),
            stable_polls=region_drain_stable_polls(),
        ),
        detector=detector,
        policy=policy,
    )


@router.get('/ingest/region_drain', response_model=IngestRegionDrainResponse)
async def ingest_region_drain(
    session: DbSessionDep,
) -> IngestRegionDrainResponse:
    """Region-detection worklog: how many items are still waiting for the
    detection worker.

    Used by an ingest walker to decide when the asynchronous
    detect-then-verify chain has caught up after a folder finishes, before
    triggering ``/curation/pipeline/auto_label``. The walker polls this
    endpoint every ``region_drain.poll_interval_s`` (``GET /ingest/config``)
    and proceeds once ``drained`` is true -- computed server-side
    now, not invented client-side from ``total_unfinished == 0``.

    Returns:
    * ``pending_detection``    — items the detection worker hasn't reached
                                  yet (region status == 'pending_detection').
    * ``pending_verification`` — items where the detector found a
                                  candidate and the verify step is queued.
    * ``total_unfinished``     — sum of the two; what a legacy walker polled.
    * ``drained``              — true once ``total_unfinished`` has read 0
                                  for ``region_drain.stable_polls`` consecutive
                                  polls of this endpoint.
    * ``stable_for_s``         — seconds since the last non-zero reading.
    * ``observed_at``          — this poll's timestamp.
    * ``region_dependencies``  — (V-1) the active region profile's Triton
                                  model(s) (detector/segmenter) and
                                  whether each is READY right now; empty
                                  when no region profile is configured.
    * ``stall_reason``         — a human-readable line when items are
                                  pending AND a dependency is down; null
                                  otherwise (nothing pending, or the
                                  worker just hasn't caught up yet).

    Re-ingested data can never carry the retired ``'pending'`` /
    ``'pending_verify'`` short names, so there is no legacy rollup.
    """
    from src.services.curation.region_dependency_health import (
        check_region_dependencies,
        stall_reason as _stall_reason,
    )
    from src.services.curation.region_drain import observe_drain, pending_region_counts
    from src.services.detection.profile_registry import region_profile_or_neutral
    from src.services.models.model_control import ModelControlService

    try:
        pending_detection, pending_verification = await pending_region_counts(session)
    except Exception as exc:
        # Never answer zeros on an outage: total_unfinished == 0 is the
        # "worker caught up" signal a walker proceeds on.
        raise server_error(503, 'database unavailable', exc) from exc
    total_unfinished = pending_detection + pending_verification
    verdict = await observe_drain(session, total_unfinished)

    control = ModelControlService()
    dependencies = await check_region_dependencies(
        session, control.get_repository_index, region_profile_or_neutral()
    )
    dependency_responses = [
        RegionDependencyStatusResponse(
            role=d.role,
            model=d.model,
            ready=d.ready,
            unavailable_since=d.unavailable_since,
            detail=d.detail,
        )
        for d in dependencies
    ]

    return IngestRegionDrainResponse(
        pending_detection=pending_detection,
        pending_verification=pending_verification,
        total_unfinished=total_unfinished,
        drained=verdict.drained,
        stable_for_s=verdict.stable_for_s,
        observed_at=verdict.observed_at,
        region_dependencies=dependency_responses,
        stall_reason=_stall_reason(dependencies, pending_detection=pending_detection),
    )


@router.post(
    '/ingest/path_lookup',
    response_model=_PathLookupResponse,
    summary='Bulk-check which image paths are already indexed.',
)
async def curation_ingest_path_lookup(
    body: _PathLookupRequest,
    session: DbSessionDep,
) -> _PathLookupResponse:
    """Filter a list of paths down to those already ingested.

    Used by an ingest walker to short-circuit the read+hash work for
    re-scans of immutable archive media. A path matches the photo read in
    place from that source-folder file (the photo's ``storage_key``) or the
    ``source_identifier`` of an upload or object ingest, so a re-scan driver
    that only knows its own identifiers still gets a hit.
    """
    if not body.image_paths:
        return _PathLookupResponse(known_paths={})

    return _PathLookupResponse(known_paths=await known_image_paths(session, body.image_paths))
