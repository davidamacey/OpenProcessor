"""``PUT /models/{model_name}/sharing`` -- opt-in cross-project model
sharing (projects_plan.md §5.5, owner D1).

Split out of ``models.py`` to stay under the repo's 700-LOC pre-commit
ratchet.
"""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import Query
from pydantic import BaseModel

from src.config.curation_accessors import get_curation_config
from src.config.project_context import current_project_id
from src.domain.account_words import ACCOUNT_REFUSALS
from src.routers.curation._api_error import api_error
from src.routers.curation._common import logger, router
from src.schemas.curation.config_common import ModelSharingUser
from src.services.config_store.project_usage import active_detector_users
from src.services.projects import membership
from src.services.projects.registry import get_project_registry
from src.services.training import model_registry


class ModelSharingRequest(BaseModel):
    shared: bool
    expected_revision: int


class ModelInUseDetail(BaseModel):
    error: Literal['in_use']
    message: str
    projects: list[str]
    used_by: list[ModelSharingUser]


class ModelRevisionConflictDetail(BaseModel):
    error: Literal['revision_conflict']
    message: str
    current_revision: int


class ModelSharingConflictResponse(BaseModel):
    """409: another project still uses the model, or a stale ``expected_revision``."""

    detail: ModelInUseDetail | ModelRevisionConflictDetail


class ModelSharingUnavailableDetail(BaseModel):
    error: Literal['config_store_unavailable']
    message: str


class ModelSharingUnavailableResponse(BaseModel):
    """503: another project's config could not be read; retry or pass ``force``."""

    detail: ModelSharingUnavailableDetail


class ModelSharingResponse(BaseModel):
    name: str
    project: str
    shared: bool
    revision: int
    used_by: list[ModelSharingUser] = []


@router.put(
    '/models/{model_name}/sharing',
    response_model=ModelSharingResponse,
    responses={
        409: {'model': ModelSharingConflictResponse},
        503: {'model': ModelSharingUnavailableResponse},
    },
)
async def set_model_sharing(
    model_name: str,
    payload: ModelSharingRequest,
    force: Annotated[
        bool,
        Query(description='Bypass the in-use refusal when unsharing (logged)'),
    ] = False,
) -> ModelSharingResponse:
    """Opt a promoted model into (or out of) cross-project sharing. Only
    the owning project may call this -- 404 for anyone else, matching
    every other ownership check in this router. ``used_by`` lists the other
    projects whose active detection profile uses the model; unsharing while
    there are any is 409 ``in_use`` unless ``force``."""
    from src.services.training.promoted_models import project_owns_model

    project = get_curation_config().project_slug
    if not await project_owns_model(model_name):
        raise api_error(
            404,
            'model_not_found',
            f'{model_name!r} is not a model owned by this project',
            project=project,
        )

    # Unsharing while another project's active detector profile still
    # names this model would silently break that project's pipeline.
    try:
        users = await active_detector_users(model_name)
    except Exception as exc:
        if not payload.shared and not force:
            raise api_error(
                503,
                'config_store_unavailable',
                'could not read every project to see who uses this model; retry, or pass force',
            ) from exc
        logger.warning('model_users_unreadable', model_name=model_name, error=str(exc))
        users = []
    # Only the acting person's own projects: another person's project that names a model of the same
    # name is not theirs to be told about.
    registry = get_project_registry()
    await registry.ensure_fresh()
    owned = await membership.owned_by_actor()
    own_slugs = (
        None
        if owned is None
        else {r.slug for r in registry.snapshot().values() if r.id is not None and r.id in owned}
    )
    used_by = [
        ModelSharingUser(project=slug, profile=profile)
        for slug, profile in users
        if slug != project and (own_slugs is None or slug in own_slugs)
    ]
    if not payload.shared and used_by and not force:
        raise api_error(
            409,
            'in_use',
            f'{model_name!r} is still used by {len(used_by)} other project(s)',
            projects=[u.project for u in used_by],
            used_by=used_by,
        )
    if not payload.shared and used_by and force:
        logger.warning(
            'model_unshared_in_use',
            model_name=model_name,
            projects=[u.project for u in used_by],
        )

    consumers = [
        record.id
        for record in registry.active_projects()
        if record.id is not None
        and record.slug != project
        and (owned is None or record.id in owned)
    ]
    try:
        revision = await model_registry.set_sharing(
            current_project_id(),
            model_name,
            shared=payload.shared,
            expected_revision=payload.expected_revision,
            consumers=consumers,
            requested_by=project,
        )
    except model_registry.SharingRevisionConflictError as exc:
        raise api_error(
            409,
            'revision_conflict',
            f'{model_name!r} sharing revision is {exc.current_revision}, '
            f'not {payload.expected_revision}',
            current_revision=exc.current_revision,
        ) from exc
    except model_registry.ModelShareOtherOwnerError as exc:
        raise api_error(
            409,
            'model_share_other_owner',
            ACCOUNT_REFUSALS['model_share_other_owner'],
            project=project,
        ) from exc
    except model_registry.ModelNotOwnedError as exc:
        raise api_error(
            404,
            'model_not_found',
            f'{model_name!r} has no live promotion to share (not promoted through this pipeline)',
            project=project,
        ) from exc

    return ModelSharingResponse(
        name=model_name,
        project=project,
        shared=payload.shared,
        revision=revision,
        used_by=used_by,
    )


__all__ = [
    'ModelSharingConflictResponse',
    'ModelSharingRequest',
    'ModelSharingResponse',
    'ModelSharingUnavailableResponse',
    'ModelSharingUser',
    'set_model_sharing',
]
