"""``/internal/ingest/v1``: the two calls the Rust front makes to ``api-py`` for an upload.

``api-py`` is not published and the front never forwards a public path that starts with
``/internal/``, so these routes carry no authentication of their own (the API has none). They are
left out of the OpenAPI contract (``include_in_schema=False``): the interface file of chapter 1
(section 4) is their contract.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from src.config.project_context import current_project_key
from src.core.disk_space import DISK_GUARD
from src.routers.curation._api_error import api_error
from src.routers.curation._common import OpenSearchDep, RegistryDep
from src.routers.curation._common_models import CurationBatchIngestResponse
from src.routers.curation._project_deps import bind_path_project
from src.routers.curation.ingest import _batch_response
from src.services.curation.uploaded_ingest import UploadedRequest, ingest_uploaded, slug_for_key


router = APIRouter(prefix='/internal/ingest/v1', include_in_schema=False)


class ProjectKeyAnswer(BaseModel):
    """What the front needs to name a project: its integer key."""

    project_key: int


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


@router.post(
    '/uploaded',
    dependencies=[DISK_GUARD, Depends(bind_uploaded_project)],
    response_model=CurationBatchIngestResponse,
)
async def uploaded(
    body: UploadedRequest, opensearch: OpenSearchDep, registry: RegistryDep
) -> CurationBatchIngestResponse:
    """Keep the photos the front landed for one upload, ingest them and answer one result per
    photo in index order. 503 with ``Retry-After`` when the engine or the database cannot take it."""
    result = await ingest_uploaded(body, opensearch=opensearch, registry=registry)
    return _batch_response(result, [])
