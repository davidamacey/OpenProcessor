"""Model list fields for cross-project sharing, and
``GET /models/{model_name}/class_mapping`` (projects_plan.md §5.5 #3/#4,
Cropwright delta 8).

A model's classes reach another project by NAME only:
:func:`~src.services.training.model_classes.model_class_mapping` matches
them onto the *bound* (consuming) project's registry. It runs for every
listed model, own-project included, so a class renamed since training
shows up as unmapped in its own project too.

Split out of ``models.py`` to stay under the repo's 700-LOC ratchet.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from src.config.curation_accessors import get_curation_config
from src.routers.curation._api_error import api_error
from src.routers.curation._common import get_class_registry, router
from src.services.training import model_registry
from src.services.training.model_classes import (
    is_model_shared,
    model_class_mapping,
    model_classes,
    model_owner_project,
    model_sharing_revision,
)
from src.services.training.triton_repo import resolve_triton_models_dir


if TYPE_CHECKING:
    from src.domain.class_registry import ClassRegistryFile


MatchKind = Literal['exact', 'case_insensitive', 'none']

MATCH_LABELS: dict[str, str] = {
    'exact': 'Same name',
    'case_insensitive': 'Same name, different case',
    'none': 'No match',
}


class ModelClassMappingSummary(BaseModel):
    """``class_mapping`` on a model list entry: how many of the model's
    classes map onto the bound project's registry, and which do not."""

    mapped_count: int
    unmapped: list[str]


class ModelClassMappingEntry(BaseModel):
    model_id: int
    model_name: str
    class_id: int | None
    class_name: str | None
    match: MatchKind


class ModelClassMappingLabels(BaseModel):
    match: dict[str, str] = Field(default_factory=lambda: dict(MATCH_LABELS))


class ModelClassMappingResponse(BaseModel):
    """The full name mapping of one model onto the bound project."""

    model: str
    model_project: str | None
    project: str
    entries: list[ModelClassMappingEntry]
    unmapped: list[str]
    not_covered: list[str]
    labels: ModelClassMappingLabels = Field(default_factory=ModelClassMappingLabels)


async def bound_registry() -> ClassRegistryFile:
    return await get_class_registry().snapshot()


async def listing_fields(model_name: str, registry: ClassRegistryFile) -> dict[str, Any]:
    """``project``, ``shared``, ``class_mapping``, ``owned`` and
    ``sharing_revision`` for one Triton model list entry. ``class_mapping``
    is null for a model with no class list (an encoder, an OCR model).

    Cropwright BA-P2-1/BA-P2-2/BA-P2-7: ``owned`` is this route's own
    ownership check (never inferred client-side from ``project``);
    ``sharing_revision`` is served only for an owned model (the ``PUT
    .../sharing`` route needs it as ``expected_revision``, and it isn't
    meaningful for a model this project doesn't own); a foreign entry is
    never unloadable through this project's ``DELETE /models/{name}``."""
    from src.services.training.promoted_models import project_owns_model

    owned = await project_owns_model(model_name)
    summary: dict[str, Any] | None = None
    if await model_classes(model_name):
        mapping = await model_class_mapping(
            model_name, registry.classes, project=get_curation_config().project_slug
        )
        summary = ModelClassMappingSummary(
            mapped_count=sum(1 for e in mapping.entries if e.match != 'none'),
            unmapped=list(mapping.unmapped),
        ).model_dump()
    return {
        'project': await model_owner_project(model_name),
        'shared': await is_model_shared(model_name),
        'class_mapping': summary,
        'owned': owned,
        'sharing_revision': await model_sharing_revision(model_name) if owned else None,
        **({} if owned else {'unloadable': False}),
    }


async def _is_foreign_shared(model_name: str) -> bool:
    owner = await model_owner_project(model_name)
    return (
        owner is not None
        and owner != get_curation_config().project_slug
        and await is_model_shared(model_name, get_curation_config().project_slug)
    )


async def discover_foreign_shared_models() -> list[dict[str, Any]]:
    """Other projects' promoted models whose owner shared them with this project
    (a ``model_shares`` row), for ``?include_other_projects=true``."""
    return [
        {
            'name': live.promotion.triton_model_name,
            'job_id': live.run_job_id,
            'promoted_at': live.promotion.promoted_at.isoformat(),
            'project': live.owner_slug,
        }
        for live in await model_registry.shared_with(get_curation_config().project_slug)
    ]


def dedupe_triton_rows(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One row per Triton model name, first wins (own and core rows are listed
    before other projects' shared ones, so a shared copy never shadows them)."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for row in models:
        if row.get('kind') == 'triton':
            if row['name'] in seen:
                continue
            seen.add(row['name'])
        out.append(row)
    return out


@router.get('/models/{model_name}/class_mapping', response_model=ModelClassMappingResponse)
async def get_model_class_mapping(model_name: str) -> ModelClassMappingResponse:
    """How ``model_name``'s classes map by name onto this project's
    registry. Visible for this project's own models and base models, and
    for another project's model only once its owner shares it -- 404
    ``model_not_found`` otherwise, so an unshared model's existence and
    classes never reach another project."""
    from src.services.training.promoted_models import is_core_model, project_owns_model

    exists = (resolve_triton_models_dir() / model_name).is_dir()
    if not exists or not (
        is_core_model(model_name)
        or await project_owns_model(model_name)
        or await _is_foreign_shared(model_name)
    ):
        raise api_error(
            404,
            'model_not_found',
            f'{model_name!r} is not a model this project can use',
            project=get_curation_config().project_slug,
        )
    mapping = await model_class_mapping(
        model_name, (await bound_registry()).classes, project=get_curation_config().project_slug
    )
    return ModelClassMappingResponse(
        model=mapping.model,
        model_project=mapping.model_project,
        project=mapping.project,
        entries=[
            ModelClassMappingEntry(
                model_id=e.model_id,
                model_name=e.model_name,
                class_id=e.class_id,
                class_name=e.class_name,
                match=e.match,
            )
            for e in mapping.entries
        ],
        unmapped=list(mapping.unmapped),
        not_covered=list(mapping.not_covered),
    )


__all__ = [
    'MATCH_LABELS',
    'ModelClassMappingEntry',
    'ModelClassMappingResponse',
    'ModelClassMappingSummary',
    'bound_registry',
    'discover_foreign_shared_models',
    'get_model_class_mapping',
    'listing_fields',
]
