"""The ingest service bound to the running app's encoder and model pool."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.core.exceptions import RequestRejectedError
from src.services.curation.detector_class_map import ensure_detector_classes
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_detector import (
    IngestProfileUnresolvedError,
    refreshed_ingest_profiles,
)
from src.services.curation.ingest_library_settings import project_recipe
from src.services.curation.ingest_policy_store import get_ingest_policy
from src.services.curation.location_policy_store import get_location_policy
from src.services.curation.stage_model import require_stage_model
from src.services.models import suppression as model_suppression


if TYPE_CHECKING:
    from src.schemas.curation.processing import StageOverride
    from src.services.curation.ingest_recipe import IngestRecipe


async def get_ingest_service(
    registry: Any,
    recipe: IngestRecipe | None = None,
    *,
    stages: StageOverride | None = None,
    stage_models_required: bool = True,
) -> CurationIngestService:
    """The ingest service for ``recipe``; with none, the bound project's own (its stored processing
    choice narrowed by ``stages``, the stages one run skips,
    :func:`~src.services.curation.ingest_library_settings.project_recipe`). Refuses with 422
    ``processing_invalid`` for a ``stages`` that turns on what the choice has off, and with 503
    until the app has started, and with 503 when a detector is needed (the choice runs ``detect``) and
    none is configured, and with 409 ``processing_invalid`` (``model_missing``) when the recipe runs ``pose``,
    ``obb`` or ``classify`` while its model is not installed. A caller that runs neither (a re-run of one other stage)
    passes ``stage_models_required=False``."""
    from src.app.resources import get_async_model_pool, get_frame_engine_pool
    from src.main import app

    pe_encoder = getattr(app.state, 'pe_encoder', None)
    if pe_encoder is None:
        raise RequestRejectedError(
            status_code=503,
            detail='PE encoder not initialized; ingest is unavailable until app startup completes',
        )
    try:
        profiles = await refreshed_ingest_profiles()
    except (ValueError, IngestProfileUnresolvedError) as exc:
        raise RequestRejectedError(status_code=503, detail=f'ingest misconfigured: {exc}') from exc
    profile = profiles.detectors[0]
    policy = await get_ingest_policy()
    if recipe is None:
        recipe = await project_recipe(stages)
    if stage_models_required:
        if recipe.runs('pose'):
            await require_stage_model('pose')
        if recipe.runs('obb'):
            await require_stage_model('obb')
        if recipe.runs('classify_crops'):
            await require_stage_model('classify')
    if recipe.runs('detect') and not profile.detector_model:
        raise RequestRejectedError(
            status_code=503,
            detail=(
                'No detector configured for ingest — activate an ingest profile for this project '
                '(POST /curation/projects/{project}/ingest_profiles/{name}/activate) or set '
                'OP_INGEST_PRIMARY_DETECTOR_MODEL to a served model name that serves item '
                'proposals for this deployment'
            ),
        )
    return CurationIngestService(
        model_pool=get_async_model_pool(),
        registry=await registry.snapshot(),
        profile=profile,
        later_profiles=profiles.detectors[1:],
        pe_encoder=pe_encoder,
        policy=policy,
        location_policy=get_location_policy,
        class_ensurer=ensure_detector_classes,
        frame_engine=get_frame_engine_pool(),
        recipe=recipe,
        suppression=await model_suppression.for_plan(
            [p.detector_model for p in profiles.detectors]
        ),
    )
