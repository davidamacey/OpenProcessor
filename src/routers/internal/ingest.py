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

from typing import Literal

from fastapi import APIRouter, Depends, Request

from src.config.project_context import current_project, current_project_id, current_project_key
from src.config.projects import CORE_SLUG
from src.core.auth import current_principal
from src.core.disk_space import DISK_GUARD
from src.core.exceptions import RequestRejectedError
from src.domain.share_words import SHARE_UPLOAD_REFUSED_WORDS
from src.routers.curation._api_error import api_error
from src.routers.curation._common import RegistryDep
from src.routers.curation._common_models import (
    BatchIngestSummaryResponse,
    CurationBatchIngestResponse,
    IngestImageResponse,
    batch_response,
)
from src.routers.curation._project_deps import bind_path_project
from src.routers.curation.sharing.scopes import AlbumScopeDep, LinkScopeDep
from src.schemas.curation.internal_ingest import (
    CoreBatch,
    ProjectKeyAnswer,
    ShareTargetAnswer,
    ShareTargetRequest,
    UploadedRequest,
)
from src.services import core_ingest_adapter as core
from src.services.accounts import quota
from src.services.curation.uploaded_ingest import ingest_uploaded
from src.services.projects.store import slug_for_key
from src.services.sharing import uploads as share_uploads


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
    ``core``; the recipe follows the call's ``stages`` and the answer also carries what the core wire needs."""
    if body.options is None:
        result = await ingest_uploaded(body, registry=registry)
        return UploadedAnswer(**batch_response(result, []).model_dump())
    if current_project().record.slug != CORE_SLUG:
        raise RequestRejectedError(
            status_code=422, detail='options belong to the core library; this project is not it'
        )
    recipe = await core.recipe_of(body.options, body.stages)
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


# --- uploads into a shared album (chapter 15, lane L-GU) ---------------------------------------------------
# Two pairs of calls, one pair for a link's guests (the visitor's cookie of the path's link) and one for an
# album's contributors (a person's session): the same two calls as above, with the share guard in front of each
# instead of the project binding. The guard answers one 404 for every share that is not live (INTERFACE section 5).


REFUSED_KIND = 'refused'


def share_upload_answer(body: UploadedRequest, accepted: list[bool]) -> CurationBatchIngestResponse:
    """What a share's sender is told: each photo accepted or refused and nothing else (no stored path, id or
    hash, and no word that tells a duplicate of the library's photo from a new one)."""
    results = [
        IngestImageResponse(
            status='success',
            image_path=photo.identifier,
            source_identifier=photo.identifier,
        )
        if ok
        else IngestImageResponse(
            status='failed',
            image_path=photo.identifier,
            source_identifier=photo.identifier,
            error=SHARE_UPLOAD_REFUSED_WORDS,
            error_kind=REFUSED_KIND,
        )
        for photo, ok in zip(body.photos, accepted, strict=True)
    ]
    failed = accepted.count(False)
    status: Literal['success', 'partial', 'error'] = (
        'success' if failed == 0 else 'error' if failed == len(results) else 'partial'
    )
    return CurationBatchIngestResponse(
        status=status,
        summary=BatchIngestSummaryResponse(successful=len(results) - failed, failed=failed),
        results=results,
    )


@router.post('/links/{link_id}/share_target', response_model=ShareTargetAnswer)
async def link_share_target(scope: LinkScopeDep, body: ShareTargetRequest) -> ShareTargetAnswer:
    """The front's call before it reads a guest's body: the library's key and the files and bytes the link may
    still take, or the refusal."""
    return await share_uploads.target(scope, declared_bytes=body.declared_bytes)


@router.post('/albums/{share_id}/share_target', response_model=ShareTargetAnswer)
async def album_share_target(scope: AlbumScopeDep, body: ShareTargetRequest) -> ShareTargetAnswer:
    """The same call for a person with a contributor or editor grant on the album."""
    return await share_uploads.target(scope, declared_bytes=body.declared_bytes)


@router.post(
    '/links/{link_id}/uploaded',
    response_model=CurationBatchIngestResponse,
    dependencies=[DISK_GUARD],
)
async def link_uploaded(
    scope: LinkScopeDep,
    request: Request,
    body: UploadedRequest,
    registry: RegistryDep,
) -> CurationBatchIngestResponse:
    """Keep the photos a guest sent through a link and add them to the album, with the name the guest typed."""
    who = await share_uploads.uploader(
        scope, share_id=None, contributor=None, guest_name=current_principal(request).guest_name
    )
    return share_upload_answer(
        body, await share_uploads.commit(scope, who, body, registry=registry)
    )


@router.post(
    '/albums/{share_id}/uploaded',
    response_model=CurationBatchIngestResponse,
    dependencies=[DISK_GUARD],
)
async def album_uploaded(
    share_id: str,
    scope: AlbumScopeDep,
    request: Request,
    body: UploadedRequest,
    registry: RegistryDep,
) -> CurationBatchIngestResponse:
    """Keep the photos a contributor sent to a shared album and add them to it, with their name."""
    who = await share_uploads.uploader(
        scope, share_id=share_id, contributor=current_principal(request).user_key, guest_name=None
    )
    return share_upload_answer(
        body, await share_uploads.commit(scope, who, body, registry=registry)
    )
