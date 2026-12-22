"""The FastAPI path dependency that binds a project for the rest of a
request (§3.2). It **must** be ``async def`` -- a sync dependency runs
in a threadpool, and a ``ContextVar`` set there never reaches the
endpoint (see ``src.config.project_context``'s module docstring).
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, cast

from fastapi import HTTPException, Path, Request
from fastapi.responses import JSONResponse
from pydantic import TypeAdapter, ValidationError

from src.config.project_context import set_bound_project, try_current_project
from src.config.projects import ProjectRecord
from src.core.logging import get_logger
from src.core.request_path import matched_template
from src.domain.embedding_spaces import EmbeddingSpaceError
from src.routers.curation._api_error import api_error
from src.schemas.curation.config_common import ConfigErrorDetail
from src.services.accounts import source_roots
from src.services.projects import membership
from src.services.projects.registry import get_project_registry


if TYPE_CHECKING:
    from fastapi import FastAPI


logger = get_logger(__name__)

# M2: a read-only bind (archived, or a stale registry) refuses every
# non-safe method BEFORE the handler runs.
_SAFE_METHODS = frozenset({'GET', 'HEAD', 'OPTIONS'})
_PHONE_ROW = '/projects/{project}/library/phone/devices/{device_id}'
_BOOL = TypeAdapter(bool)


def _phone_leaving(request: Request) -> bool:
    """The one write a read-only library takes: a phone deleting its own row there and keeping its key
    (change library). Refused, the row would stay behind, and a later "Forget" of it would end the key the
    phone uses for its other libraries. The route itself refuses everyone but that phone."""
    if request.method != 'DELETE' or not (matched_template(request) or '').endswith(_PHONE_ROW):
        return False
    try:
        return _BOOL.validate_python(request.query_params.get('keep_key', False))
    except ValidationError:
        return False


def _not_found(slug: str) -> HTTPException:
    """The one answer for a project that does not exist and for one the person may not reach: nothing
    tells them apart, so a refusal never says a project exists."""
    return api_error(404, 'project_not_found', f"no project named '{slug}'", project=slug)


def _key_project(request: Request) -> uuid.UUID | None:
    """The one library the request's key is limited to (``Principal.project_id``), else ``None``."""
    principal = getattr(getattr(request, 'state', None), 'principal', None)
    return None if principal is None else principal.project_id


async def _resolve_and_bind(slug: str, *, key_project: uuid.UUID | None = None) -> ProjectRecord:
    registry = get_project_registry()
    record = await registry.lookup(slug)
    # Membership comes before the status: a project being built or deleted answers 409 to its owner
    # only, and 404 to everyone else.
    if record is None or not await membership.may_reach(record, key_project=key_project):
        raise _not_found(slug)
    if record.status == 'building':
        raise api_error(
            409, 'project_building', f"project '{slug}' is still being created", project=slug
        )
    if record.status == 'deleting':
        raise api_error(409, 'project_deleting', f"project '{slug}' is being deleted", project=slug)
    if record.status == 'failed':
        # Its index set may be half-created: never bind it, not even to read.
        raise api_error(
            409, 'project_failed', f"project '{slug}' failed to build; delete it", project=slug
        )
    # P1R minor 10: if the last ensure_fresh() failed, this snapshot's
    # `status` may be stale (e.g. another instance flipped this project
    # active -> deleting after our last successful read) -- bind
    # read-only rather than trust a possibly-stale `active`.
    read_only = record.status == 'archived' or registry.stale
    set_bound_project(record, read_only=read_only)
    return record


async def bind_path_project(request: Request, project: Annotated[str, Path()]) -> ProjectRecord:
    """A malformed slug names no project: 404 ``project_not_found`` like
    any unknown slug, never a bare 422.

    M2: a read-only bind refuses every non-safe method here, before the
    route handler runs, except a phone leaving (:func:`_phone_leaving`)."""
    record = await _resolve_and_bind(project, key_project=_key_project(request))
    principal = getattr(getattr(request, 'state', None), 'principal', None)
    if principal is not None:
        await source_roots.limit_for(principal.user_key, admin=principal.role == 'admin')
    if request.method not in _SAFE_METHODS and not _phone_leaving(request):
        bound = try_current_project()
        if bound is not None and bound.read_only:
            raise api_error(
                409,
                'project_archived' if record.status == 'archived' else 'project_read_only',
                f"project '{project}' is bound read-only; refusing a {request.method}",
                project=project,
            )
    # Every project route reads the active profiles, packs and VLM from this API worker's
    # snapshot: an activation made through another worker must reach this one within a second,
    # not only when a config route happens to land here.
    from src.services.config_store import get_config_store

    await get_config_store().ensure_fresh()
    return record


async def _reachable(request: Request, slug: str, *, owner_only: bool) -> ProjectRecord:
    record = await get_project_registry().lookup(slug)
    check = membership.owns if owner_only else membership.may_reach
    if record is None or not await check(record, key_project=_key_project(request)):
        raise _not_found(slug)
    return record


async def require_project_member(
    request: Request, project: Annotated[str, Path()]
) -> ProjectRecord:
    """For a global route that reads one project (``GET /projects/{project}``) without binding it: 404
    ``project_not_found`` unless the acting person is a member."""
    return await _reachable(request, project, owner_only=False)


async def require_project_owner(request: Request, project: Annotated[str, Path()]) -> ProjectRecord:
    """For a global route that changes or deletes a project: 404 ``project_not_found`` unless the acting
    person owns it."""
    return await _reachable(request, project, owner_only=True)


async def require_owned_slug(request: Request, slug: str) -> ProjectRecord:
    """A project a route names in its body (a settings source to clone): the same ownership rule, the
    same 404, so a person never reads another person's project through a cross-project act."""
    return await _reachable(request, slug, owner_only=True)


def install_project_exception_handlers(app: FastAPI) -> None:
    """Map the isolation exceptions to structured responses (§2.4): a
    an unbound project-scoped read is a server
    bug -> 500 ``internal_isolation_error`` (never partial data); an ingest profile the
    config store cannot confirm -> 503 ``config_store_unavailable``; a service's refusal
    (:class:`RequestRejectedError`) -> the status and body it carries."""
    from src.config.project_context import ProjectNotBoundError
    from src.core.error_handlers import request_rejected_response
    from src.core.exceptions import RequestRejectedError
    from src.services.curation.ingest_detector import IngestProfileUnresolvedError

    async def _isolation_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.error('internal_isolation_error', error_type=type(exc).__name__, error=str(exc))
        detail = ConfigErrorDetail(
            error='internal_isolation_error',
            message='The request was refused to keep projects isolated.',
        )
        return JSONResponse(status_code=500, content={'detail': detail.model_dump()})

    async def _ingest_profile_unresolved(_request: Request, exc: Exception) -> JSONResponse:
        detail = ConfigErrorDetail(error='config_store_unavailable', message=str(exc))
        return JSONResponse(status_code=503, content={'detail': detail.model_dump()})

    async def _embedding_space_refusal(_request: Request, exc: Exception) -> JSONResponse:
        # One rule for every route: a refused space or vector write answers its own status and
        # stable code (the encoder guard's 409 ``embedding_model_unavailable`` included).
        refusal = cast('EmbeddingSpaceError', exc)
        logger.info(
            'embedding_space_refused', code=refusal.code, status=refusal.status, error=str(exc)
        )
        body = {'error': refusal.code, 'message': refusal.detail}
        headers = None if refusal.retry_after is None else {'Retry-After': str(refusal.retry_after)}
        return JSONResponse(status_code=refusal.status, content={'detail': body}, headers=headers)

    app.add_exception_handler(EmbeddingSpaceError, _embedding_space_refusal)
    app.add_exception_handler(IngestProfileUnresolvedError, _ingest_profile_unresolved)
    app.add_exception_handler(ProjectNotBoundError, _isolation_error)
    app.exception_handler(RequestRejectedError)(request_rejected_response)
