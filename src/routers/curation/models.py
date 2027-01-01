"""Curation /models/status + /models/{name} (unload) endpoints (``/health`` lives in ``health.py``).

Drives the pipeline-model roster off generic config rather than any
hardcoded, domain-specific model list:
:class:`~src.config.detection_profile.DetectionProfile` (the configured
region detector + OCR det/rec models) and
:class:`~src.config.settings.ServedModels` (CLIP/face-recognition
models), plus the PE-Core image encoder. A deployment with a different
``DetectionProfile`` gets its own roster and its own "never unload this"
guard for free.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import HTTPException, Query
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from src.config import get_curation_config
from src.config.project_context import current_project_id
from src.routers.curation._api_error import api_error
from src.routers.curation._common import logger, router
from src.routers.curation._models_class_mapping import (
    bound_registry,
    dedupe_served_rows,
    discover_foreign_shared_models,
    listing_fields,
)
from src.routers.curation._models_vlm import vlm_status_rows
from src.schemas.curation.models_status import ModelsStatusResponse
from src.services.curation.ingest_detector import refreshed_ingest_profiles
from src.services.curation.model_status_words import attach_status_words
from src.services.detection.profile_registry import get_active_region_profile
from src.services.detection.segmenter_health import (
    build_segmenter_entry,
    build_standalone_segmenter_entry,
)
from src.services.jobs.stop import stop_active_job
from src.services.models.model_unload_guard import (
    UnloadRefusedError,
    check_unload,
    core_pipeline_models,
    is_region_protected_model,
    models_run_by_other_projects,
)
from src.services.models.server_status import probe_engine
from src.services.training.model_load import release_withdrawn_model
from src.services.training.model_promote import UnloadResult, unload_promoted_model
from src.services.training.promote_errors import ModelNotPromotedError, PromoteError
from src.services.training.promote_job import KIND as PROMOTE_KIND
from src.services.training.promoted_models import (
    _core_models,
    discover_promoted_models,
    project_owns_model,
)


async def _models_other_projects_run() -> frozenset[str]:
    """The models other projects' active ingest profiles run (the listing's
    ``is_region_protected`` flag); 503 when a project cannot be read, since the
    flag would otherwise under-report."""
    try:
        return await models_run_by_other_projects(get_curation_config().project_slug)
    except (SQLAlchemyError, OSError, RuntimeError) as exc:
        raise api_error(
            503,
            'config_store_unavailable',
            'could not read every project to see which models are in use; retry',
        ) from exc


async def _attach_listing_fields(models: list[dict[str, Any]]) -> None:
    """Add the project / sharing / class-mapping fields to every row, in place."""
    # External services (segmenter, VLM) belong to no project and have no
    # class list of their own.
    registry = await bound_registry()
    for entry in models:
        if entry['kind'] == 'frame_engine':
            entry.update(await listing_fields(entry['name'], registry))
        else:
            entry.update(
                {
                    'project': None,
                    'shared': False,
                    'class_mapping': None,
                    'owned': False,
                    'sharing_revision': None,
                }
            )


@router.get(
    '/models/status', response_model=ModelsStatusResponse, response_model_exclude_unset=True
)
async def models_status(
    include_other_projects: Annotated[
        bool,
        Query(description="Also list other projects' promoted models their owners shared"),
    ] = False,
) -> dict[str, Any]:
    """Status + usage stats for the models that drive the curation labeling pipeline.

    Returns a single ``{"models": [...]}`` object describing each served model
    the labeler depends on, plus the external VLM and segmenter services.
    Each entry carries enough metadata for the labeler ``/models`` page to
    render a self-explanatory card without requiring access to
    the frame engine/Prometheus directly. Every frame engine entry also carries
    ``project``, ``shared`` and ``class_mapping`` (§5.5: its classes
    matched by name onto this project's registry).
    """
    probe = await probe_engine()

    used_elsewhere = await _models_other_projects_run()

    def _build_served_entry(
        name: str,
        friendly: str,
        role: str,
        mtype: str,
        *,
        job_id: str | None = None,
        promoted_at: str | None = None,
        optional: bool = False,
    ) -> dict[str, Any]:
        in_index = name in probe.states
        state = probe.states.get(name, {})
        ready = state.get('state') == 'READY'
        m = probe.metrics.get(name, {})
        ic = int(m.get('inference_count', 0))
        compute_us = float(m.get('compute_infer_us', 0.0))
        avg_ms: float | None = (compute_us / ic / 1000.0) if ic > 0 else None
        if not probe.reachable:
            status = 'unavailable'
        elif ready:
            status = 'ready'
        elif optional and not in_index:
            # Only the profile's region detector is ever marked `optional`
            # (when a segmenter is configured as its fallback -- see the
            # `models_status` call site). A model that's simply absent from
            # the frame engine's repository index entirely (never shipped/installed),
            # as opposed to present-but-unloaded or present-but-failed
            # (which stay `not_ready`, unchanged), isn't a stall when the
            # cascade already falls back to a ready segmenter -- see
            # region_dependency_health.stall_reason for the matching logic.
            status = 'not_installed'
        else:
            status = 'not_ready'
        return {
            'name': name,
            'friendly_name': friendly,
            'role': role,
            'kind': 'frame_engine',
            'model_type': mtype,
            'status': status,
            'version': state.get('version'),
            'inference_count': ic,
            'exec_count': int(m.get('exec_count', 0)),
            'inference_failed': int(m.get('inference_failed', 0)),
            'avg_latency_ms': round(avg_ms, 2) if avg_ms is not None else None,
            'last_error': None,
            'endpoint': probe.endpoint,
            # Unload guard flags — same source of truth the
            # DELETE /models/{name} endpoint enforces (see
            # src/services/models/model_unload_guard.py).
            'is_region_protected': is_region_protected_model(name, used_elsewhere=used_elsewhere),
            'requires_force_to_unload': name in core_pipeline_models(),
            'job_id': job_id,
            'promoted_at': promoted_at,
            # True only for the active region profile's detector when a
            # segmenter is configured as its fallback (mirrors
            # region_dependency_health.stall_reason's "ready segmenter
            # means a down detector isn't a stall" semantics) -- the
            # frontend uses this to render "optional, not installed"
            # instead of a red NOT READY. False for every other entry.
            'optional': optional,
            # A real served model repository entry — DELETE /models/{name}
            # can act on it (subject to the guard flags above). Contrast
            # with external-service entries (segmenter, VLM), which have
            # no model repository entry at all.
            'unloadable': True,
            **({'accuracy': row} if (row := (probe.accuracy or {}).get(name)) else {}),
        }

    region = get_active_region_profile()
    segmenter_name = region.segmenter_name if region is not None else None

    models: list[dict[str, Any]] = []
    for name, friendly, role, mtype in _core_models():
        # The segmenter is its own HTTP service (OP_SEGMENTER_URL), never a
        # served model — probing it via the model repository index always
        # reported `not_ready` even while healthy. See build_segmenter_entry.
        if segmenter_name and name == segmenter_name:
            models.append(await build_segmenter_entry(name, friendly, role, mtype))
        elif (
            region is not None
            and region.detector_model
            and name == region.detector_model
            and segmenter_name
        ):
            # The cascade falls back to the segmenter when the region
            # detector is missing (see region_dependency_health's
            # stall_reason) -- so a detector that isn't installed in
            # the frame engine at all is not a red NOT READY here, it's optional.
            models.append(_build_served_entry(name, friendly, role, mtype, optional=True))
        else:
            models.append(_build_served_entry(name, friendly, role, mtype))
    if not segmenter_name:
        # No region profile names a segmenter, but open-vocabulary sets still
        # need one: always say whether it is configured and reachable.
        models.append(await build_standalone_segmenter_entry())

    # Surface any additional model promoted through this pipeline (has a
    # live promotion) that isn't one of the fixed core models above, so a
    # throwaway/experimental promote is visible (and unloadable) from
    # /models without a shell into the host.
    models.extend(
        _build_served_entry(
            promoted['name'],
            f'{promoted["name"]} (promoted)',
            'Promoted via /curation/train/promote'
            + (f' from job {promoted["job_id"]}' if promoted.get('job_id') else ''),
            'Promoted checkpoint',
            job_id=promoted.get('job_id'),
            promoted_at=promoted.get('promoted_at'),
        )
        for promoted in await discover_promoted_models()
    )
    if include_other_projects:
        models.extend(
            _build_served_entry(
                shared['name'],
                f'{shared["name"]} (shared by {shared["project"]})',
                f'Promoted in project {shared["project"]} and shared with other projects',
                'Promoted checkpoint',
                job_id=shared.get('job_id'),
                promoted_at=shared.get('promoted_at'),
            )
            for shared in await discover_foreign_shared_models()
        )

    models = dedupe_served_rows(models)
    models.extend(await vlm_status_rows())

    await _attach_listing_fields(models)
    attach_status_words(models)
    return {'models': models}


# =============================================================================
# Unload / remove a promoted model
# =============================================================================
#
# Mirrors src/services/training/model_promote.py's promote() path (same
# frame engine /v2/repository/models/<name>/{load,unload} control endpoint, same
# on-disk model repo) but in reverse, with guardrails a promote doesn't
# need: unloading the wrong model breaks live serving instantly, where a
# bad promote at worst fails to load. (The guard lives in
# src/services/models/model_unload_guard.py; `models_status` surfaces the same
# flags per-model so the UI doesn't have to re-derive them.)


# PUT /models/{model_name}/sharing lives in _models_sharing.py (kept
# under the 700-LOC ratchet); imported for its route-registration side
# effect.
from src.routers.curation import _models_sharing  # noqa: E402,F401  # bottom-of-module import breaks a circular import; imported for its side effect


#: How long a delete waits for the engine to let go of a model whose promote it stopped (the promote
#: already waited for a load in progress).
RELEASE_WAIT_S = 10.0
NOT_RELEASED = (
    '{name!r} was deleted, but the frame engine did not confirm that it was unloaded. It may hold GPU '
    'memory until the frame engine is restarted.'
)


class UnloadModelResponse(BaseModel):
    served_name: str
    frame_engine_unloaded: bool
    directory_removed: bool
    forced: bool
    warning: str | None = None


@router.delete('/models/{model_name}', response_model=UnloadModelResponse)
async def unload_model(
    model_name: str,
    force: Annotated[
        bool,
        Query(description='Bypass the region-detector / core-pipeline / ingest-detector guard'),
    ] = False,
) -> UnloadModelResponse:
    """Unload ``model_name`` from the frame engine and delete its model repo directory.

    Guardrails:
    - External-service entries (the segmenter, the VLM) are rejected
      unconditionally: there is no model repository entry to unload, and
      treating their name as one would just surface a confusing frame engine
      404.
    - Region-detector + OCR models (per the active ``DetectionProfile``)
      can **never** be unloaded here, even with ``force=true`` — 403
      unconditionally.
    - Other core pipeline models (CLIP image encoder, face
      detect/recognition) need ``force=true`` — without it, 409 with a
      loud explanation. Unloading any of them breaks live serving until
      something else is loaded.
    - The model this project's own ingest policy runs as its detector is a
      409 ``detector_in_use`` without ``force=true``: deleting it makes every
      later ingest fail until another detector is set.
    - A model the engine loads at start (``OP_MODEL_PRELOAD``) is a 409
      ``model_in_start_list``, also with ``force=true``: the engine would not
      start again without its files.

    A promote of the model that is queued or running is canceled first, and nothing is deleted
    until it has ended (409 ``job_busy`` when it is still stopping after a minute).
    """
    if not await project_owns_model(model_name):
        raise HTTPException(
            status_code=404,
            detail=f'{model_name!r} is not a model owned by this project',
        )

    try:
        is_core = await check_unload(
            model_name,
            force=force,
            own_project=get_curation_config().project_slug,
            deleting=True,
        )
    except UnloadRefusedError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.body) from exc

    if not force:
        try:
            ingest = await refreshed_ingest_profiles()
        except Exception as exc:
            raise api_error(
                503,
                'config_store_unavailable',
                'could not read the active ingest profile to see whether this is the ingest '
                'detector; retry, or pass force',
            ) from exc
        own = ingest.detectors if ingest.source == 'stored' else ()
        if any(p.detector_model == model_name for p in own):
            raise api_error(
                409,
                'detector_in_use',
                f"{model_name!r} is this project's ingest detector; deleting it makes "
                'ingest fail until another ingest profile is active. Change the active '
                'ingest profile first, or pass force=true.',
            )

    promote_stopped = await stop_active_job(
        PROMOTE_KIND, model_name, current_project_id(), requested_by='model_delete'
    )
    try:
        result: UnloadResult = await unload_promoted_model(model_name)
    except ModelNotPromotedError as exc:
        if promote_stopped:  # its first version: the stopped promote took it back out itself
            released = await release_withdrawn_model(model_name, wait_s=RELEASE_WAIT_S)
            return UnloadModelResponse(
                served_name=model_name,
                frame_engine_unloaded=released,
                directory_removed=True,
                forced=force,
                warning=None if released else NOT_RELEASED.format(name=model_name),
            )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PromoteError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    logger.warning(
        'model_unloaded',
        served_name=model_name,
        forced=force,
        was_core=is_core,
    )
    warning: str | None = None
    if is_core:
        warning = (
            f'{model_name!r} was forcibly unloaded while it was a core pipeline '
            'model — live inference for this model is down until another model '
            'is loaded/promoted.'
        )
    return UnloadModelResponse(
        served_name=result.served_name,
        frame_engine_unloaded=result.frame_engine_unloaded,
        directory_removed=result.directory_removed,
        forced=force,
        warning=warning,
    )
