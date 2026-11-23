"""``/internal/ingest/v1``: the two calls the Rust front makes to ``api-py`` for an upload.

``api-py`` is not published and the front never forwards a public path that starts with
``/internal/``, so these routes carry no authentication of their own (the API has none). They are
left out of the OpenAPI contract (``include_in_schema=False``): the interface file of chapter 1
(section 4) is their contract.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src.config.project_context import current_project, current_project_key
from src.config.projects import CORE_SLUG
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import RequestRejectedError
from src.routers.curation._api_error import api_error
from src.routers.curation._common import RegistryDep
from src.routers.curation._common_models import CurationBatchIngestResponse, batch_response
from src.routers.curation._project_deps import bind_path_project
from src.schemas.curation.internal_ingest import CoreBatch, ProjectKeyAnswer, UploadedRequest
from src.services import core_ingest_adapter as core
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.services.projects.store import slug_for_key


router = APIRouter(prefix='/internal/ingest/v1', include_in_schema=False)


@router.get(
    '/projects/{project}',
    dependencies=[Depends(bind_path_project)],
    response_model=ProjectKeyAnswer,
)
async def project_key_of() -> ProjectKeyAnswer:
    """The project key of a slug (404 ``project_not_found`` and the 409 bodies come from the
    binding, as for every project route)."""
    return ProjectKeyAnswer(project_key=current_project_key())


async def bind_uploaded_project(request: Request, body: UploadedRequest) -> None:
    """Bind the project the request names by key, with the checks of every project write: 404 for
    an unknown project, 409 for a deleting, failed or archived one."""
    slug = await slug_for_key(body.project_key)
    if slug is None:
        raise api_error(
            404,
            'project_not_found',
            f'no project has key {body.project_key}',
        )
    await bind_path_project(request, slug)


class UploadedAnswer(CurationBatchIngestResponse):
    """The curation answer, plus the core part when the call carried ``options`` (core upload)."""

    core: CoreBatch | None = None


@router.post(
    '/uploaded',
    dependencies=[DISK_GUARD, Depends(bind_uploaded_project)],
    response_model=UploadedAnswer,
)
async def uploaded(body: UploadedRequest, registry: RegistryDep) -> UploadedAnswer:
    """Keep the photos the front landed for one upload, ingest them and answer one result per
    photo in index order. 503 with ``Retry-After`` when the engine or the database cannot take it.

    A call with ``options`` is a core upload (the front's ``/ingest`` routes): the project must be
    ``core``; the recipe follows the options and the answer also carries what the core wire needs."""
    if body.options is None:
        result = await ingest_uploaded(body, registry=registry)
        return UploadedAnswer(**batch_response(result, []).model_dump())
    if current_project().record.slug != CORE_SLUG:
        raise RequestRejectedError(
            status_code=422, detail='options belong to the core library; this project is not it'
        )
    recipe = core.recipe_of(body.options)
    result = await ingest_uploaded(
        body,
        registry=registry,
        recipe=recipe,
        identifiers_of=core.client_ids(body),
        client_metadata_of=core.client_metadata_of(body),
        refused=await core.refuse_taken_ids(body),
    )
    return UploadedAnswer(
        **batch_response(result, []).model_dump(), core=await core.core_batch(body, result, recipe)
    )
