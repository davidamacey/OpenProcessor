"""The ingest service bound to the running app's encoder and Triton pool."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from src.config.project_context import current_project, current_project_id
from src.config.projects import CORE_SLUG
from src.core.exceptions import RequestRejectedError
from src.services.curation.detector_class_map import ensure_detector_classes
from src.services.curation.ingest import CurationIngestService
from src.services.curation.ingest_detector import (
    IngestProfileUnresolvedError,
    refreshed_ingest_profiles,
)
from src.services.curation.ingest_library import is_library
from src.services.curation.ingest_policy_store import get_ingest_policy
from src.services.curation.ingest_recipe import CoreFlags, core_recipe, curation_recipe
from src.services.curation.location_policy_store import get_location_policy
from src.services.library.people.face_switch import library_values


if TYPE_CHECKING:
    from src.services.curation.ingest_recipe import IngestRecipe


async def with_library_settings(recipe: IngestRecipe | None) -> IngestRecipe | None:
    """``recipe`` carrying the settings of the bound library (its face switch), read once in a short
    transaction of their own; a workspace's recipe, which has no library settings, is returned as it is.

    Every path that builds a :class:`CurationIngestService` for a project (the request, the ingest worker,
    the dataset import) passes its recipe through here, so a library never ingests on the defaults."""
    if not is_library():
        return recipe
    return dataclasses.replace(
        recipe or curation_recipe(), library_values=await library_values(current_project_id())
    )


async def get_ingest_service(
    registry: Any, recipe: IngestRecipe | None = None
) -> CurationIngestService:
    """The ingest service for ``recipe``; with none, the bound project's own: the core library's
    default (every analysis on, the deployment's encoder), else the workspace recipe. Refuses with 503
    until the app has started and a detector is configured."""
    from src.app.resources import get_async_triton_pool, get_frame_engine_pool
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
    if not profile.detector_model:
        raise RequestRejectedError(
            status_code=503,
            detail=(
                'No detector configured for ingest — activate an ingest profile for this project '
                '(POST /curation/projects/{project}/ingest_profiles/{name}/activate) or set '
                'OP_INGEST_PRIMARY_DETECTOR_MODEL to a Triton model name that serves item '
                'proposals for this deployment'
            ),
        )
    if recipe is None and current_project().record.slug == CORE_SLUG:
        recipe = core_recipe(CoreFlags())
    recipe = await with_library_settings(recipe)
    return CurationIngestService(
        triton_pool=get_async_triton_pool(),
        registry=await registry.snapshot(),
        profile=profile,
        later_profiles=profiles.detectors[1:],
        pe_encoder=pe_encoder,
        policy=policy,
        location_policy=get_location_policy,
        class_ensurer=ensure_detector_classes,
        frame_engine=get_frame_engine_pool(),
        recipe=recipe,
    )
