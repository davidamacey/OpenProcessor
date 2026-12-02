"""``/internal/ingest/v1``: the two calls the Rust front makes to ``api-py`` for an upload.

``api-py`` is reachable from every container of the compose network, so these routes are
authenticated like any other: the front forwards the person's ``Cookie``, ``Authorization``,
``Origin`` and ``Sec-Fetch-Site`` and ``authenticate`` reads them as the request's own (route class
``internal``, scope ``upload``, the cross-site rule included), and ``bind_path_project`` checks
membership. The front never forwards a public path that starts with ``/internal/``. They are left out
of the OpenAPI contract (``include_in_schema=False``): the interface file of chapter 1 (section 4)
and chapter 13's section 8 are their contract.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from src.config.project_context import current_project, current_project_id, current_project_key
from src.config.projects import CORE_SLUG
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import RequestRejectedError
from src.routers.curation._api_error import api_error
from src.routers.curation._common import RegistryDep
from src.routers.curation._common_models import CurationBatchIngestResponse, batch_response
from src.routers.curation._project_deps import bind_path_project
from src.schemas.curation.internal_ingest import CoreBatch, ProjectKeyAnswer, UploadedRequest
from src.services import core_ingest_adapter as core
from src.services.accounts import quota
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.services.projects.store import slug_for_key


router = APIRouter(prefix='/internal/ingest/v1', include_in_schema=False)


@router.post(
    '/projects/{project}/upload_check',
    dependencies=[Depends(bind_path_project)],
    response_model=ProjectKeyAnswer,
)
async def upload_check() -> ProjectKeyAnswer:
    """The front's call before it reads an upload's body: the project key of a slug, for a person
    who may upload to it. 401, 403 and 404 ``project_not_found`` come from ``authenticate`` and the
    binding, as for every project route, and the front relays them before a byte is stored.
    ``bytes_left`` is what the project's owner may still upload (``None``: no limit); the front stops a
    body at it and the keep of ``uploaded`` is the authority."""
    return ProjectKeyAnswer(
        project_key=current_project_key(),
        bytes_left=await quota.project_bytes_left(current_project_id()),
    )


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
