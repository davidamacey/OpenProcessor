"""The full §4 project lifecycle API: ``GET/POST /projects``,
``GET/PATCH {prefix}``, archive/unarchive/clone_settings, guarded delete
(dry-run + real, background-completing per delta 10), and the scoped
``/stats`` route. Everything except ``/stats`` is mounted on
``global_router`` (never scoped) -- lifecycle operations act *on* a
project, not *within* one, and (owner decision, 2026-09-26: no
backwards compatibility) there is no unscoped alias anywhere in this
module.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, Depends, Header, Query, Request, Response

from src.config.projects import DEFAULT_SLUG
from src.core.db_session import DbSessionDep
from src.core.exceptions import RequestRejectedError
from src.routers.curation._api_error import api_error
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._project_deps import (
    bind_path_project,
    require_owned_slug,
    require_project_member,
    require_project_owner,
)
from src.routers.curation._project_views import encoder_mismatch, resources_wire, summarize
from src.schemas.curation.config_common import ApiErrorResponse
from src.schemas.curation.projects import (
    ArchiveRequest,
    CloneSettingsRequest,
    CreateProjectRequest,
    DeleteDryRunResponse,
    PatchProjectRequest,
    ProjectLabels,
    ProjectLifecycleResponse,
    ProjectLimits,
    ProjectRecordResponse,
    ProjectsResponse,
    ProjectStatsResponse,
)
from src.schemas.jobs import JobView
from src.services.curation.list_cursor import CursorError
from src.services.projects import (
    clone as clone_mod,
    delete as delete_mod,
    lifecycle,
    listing as projects_listing,
)
from src.services.projects.membership import acting_person
from src.services.projects.records import record_from_row
from src.services.projects.registry import get_project_registry
from src.services.projects.stats import project_counts, project_stats


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

# Every error here is api_error()'s typed body. A path slug is matched as
# a plain string: a malformed slug names no project, so it is a 404
# project_not_found like any unknown slug, never a 422.
global_router = APIRouter(
    tags=['Projects'],
    responses={
        404: {'model': ApiErrorResponse, 'description': 'project_not_found'},
        409: {'model': ApiErrorResponse, 'description': 'Refused (see detail.error)'},
    },
)


async def _publish_lifecycle_event(event_type: str, record: Any, **extra: Any) -> None:
    """M5 step 9: every project.* lifecycle event on the global stream
    (never scoped -- these routes act *on* a project, not *within* one),
    so any open Cropwright tab (not just the one that made the request)
    learns about create/patch/archive/unarchive/delete."""
    from src.services.events.publish import apublish_global_event

    await apublish_global_event(
        event_type,
        target=record.slug,
        status=record.status,
        revision=record.revision,
        **extra,
    )


async def require_clone_source(request: Request, body: CloneSettingsRequest) -> None:
    """The settings a clone copies belong to a project the person owns: another person's project answers
    404 ``project_not_found``, as one that does not exist."""
    await require_owned_slug(request, body.from_)


async def require_create_clone_source(request: Request, body: CreateProjectRequest) -> None:
    """The same rule for ``clone_settings_from`` of a create."""
    if body.clone_settings_from:
        await require_owned_slug(request, body.clone_settings_from)


IdempotencyKey = Annotated[
    str | None,
    Header(
        alias='Idempotency-Key', description='8-200 characters; a repeat answers the first job.'
    ),
]


@global_router.get('/projects', response_model=ProjectsResponse)
async def list_projects(
    session: DbSessionDep,
    include_archived: Annotated[bool, Query()] = False,
    q: Annotated[
        str | None,
        Query(description='Case-insensitive substring of the slug or display name.'),
    ] = None,
    selectable: Annotated[
        bool,
        Query(
            description='Only projects that can be opened (the picker); `total` counts the same set.'
        ),
    ] = False,
    limit: Annotated[
        int | None,
        Query(
            ge=1,
            le=projects_listing.MAX_LIMIT,
            description='At most this many projects per page (default and maximum are served).',
        ),
    ] = None,
    status: Annotated[
        list[str] | None,
        Query(
            description='Only projects in one of these statuses (repeatable); `archived` lists archived ones. '
            'An unknown value is `422 invalid_status`.'
        ),
    ] = None,
    sort: Annotated[
        str, Query(description='One of the served `sort_options` ids.')
    ] = projects_listing.DEFAULT_SORT,
    cursor: CursorQ = None,
) -> ProjectsResponse:
    registry = get_project_registry()
    await registry.ensure_fresh()
    try:
        statuses = projects_listing.listed_statuses(
            include_archived=include_archived, selectable=selectable, status=status
        )
    except projects_listing.UnknownStatusError as exc:
        raise api_error(422, 'invalid_status', str(exc)) from exc
    try:
        order = projects_listing.sort_by_id(sort)
        records, next_cursor, total = await projects_listing.fetch_page(
            session,
            statuses=statuses,
            q=q,
            sort=order,
            cursor=cursor,
            limit=limit,
            member_of=acting_person(),
        )
    except CursorError as exc:
        raise cursor_refused(exc) from exc

    counts = await project_counts(session, records)
    if order.id == projects_listing.ITEMS_SORT:
        records = projects_listing.rank_by_items(records, counts, limit)
    summaries = [summarize(r, counts[r.slug], await encoder_mismatch(r.slug)) for r in records]

    retired = sorted(registry.retired_slugs())
    return ProjectsResponse(
        default_slug=DEFAULT_SLUG,
        projects=summaries,
        limits=ProjectLimits(retired_slugs=retired),
        include_archived=include_archived,
        total=total,
        next_cursor=next_cursor,
        sort=order.id,
        sort_options=[{'id': o.id, 'label': o.label} for o in projects_listing.SORTS],
        default_limit=projects_listing.DEFAULT_LIMIT,
        max_limit=projects_listing.MAX_LIMIT,
        sort_cap=projects_listing.ITEMS_SORT_CAP
        if order.id == projects_listing.ITEMS_SORT
        else None,
        status_options=[
            {'id': st, 'label': ProjectLabels().status[st]}
            for st in projects_listing.FILTER_STATUSES
        ],
    )


@global_router.get(
    '/projects/{project}',
    response_model=ProjectRecordResponse,
    dependencies=[Depends(require_project_member)],
)
async def get_project(
    project: str,
    session: DbSessionDep,
) -> ProjectRecordResponse:
    record = await get_project_registry().lookup(project)
    if record is None:
        raise api_error(404, 'project_not_found', f"no project named '{project}'", project=project)

    counts = (await project_counts(session, [record]))[project]
    summary = summarize(record, counts, await encoder_mismatch(project))
    return ProjectRecordResponse(
        **summary.model_dump(),
        resources=resources_wire(record.resources),
        error=None,
    )


async def _summary_response(
    session: AsyncSession,
    record: Any,
    warnings: list[dict[str, Any]] | None = None,
    keymap_clone_conflicts: list[dict[str, Any]] | None = None,
) -> ProjectLifecycleResponse:
    counts = (await project_counts(session, [record]))[record.slug]
    return ProjectLifecycleResponse(
        project=summarize(record, counts, await encoder_mismatch(record.slug)),
        warnings=warnings or [],
        keymap_clone_conflicts=keymap_clone_conflicts or [],
    )


@global_router.post(
    '/projects',
    response_model=ProjectLifecycleResponse,
    status_code=202,
    dependencies=[Depends(require_create_clone_source)],
    responses={
        200: {'model': ProjectLifecycleResponse, 'description': 'Idempotent repeat of a create'},
        409: {'model': ApiErrorResponse, 'description': 'Refused (see detail.error)'},
    },
)
async def create_project(
    body: CreateProjectRequest,
    response: Response,
    session: DbSessionDep,
    idempotency_key: IdempotencyKey = None,
) -> ProjectLifecycleResponse:
    """Claim the slug and queue the create: **202** with the ``building`` record and the
    ``project_create`` job in ``job_id``. The directories, vector tables and clone run in the job; the
    project is ``active`` when it completes (``project.created`` on the global stream, or poll
    ``GET /projects/{project}``) and ``failed`` with the job's error when it does not. A bad slug,
    an unknown clone source and a taken slug are refused here, before any
    write. A repeat with the same ``Idempotency-Key`` answers 200 with the first job."""
    await lifecycle.validate_create(
        slug=body.slug,
        clone_settings_from=body.clone_settings_from,
        clone_axes=body.clone_axes,
        kind=body.kind,
    )
    started, row = await lifecycle.start_project_create(
        session,
        slug=body.slug,
        display_name=body.display_name,
        description=body.description,
        clone_settings_from=body.clone_settings_from,
        clone_axes=body.clone_axes,
        idempotency_key=idempotency_key,
        kind=body.kind,
    )
    response.status_code = 202 if started.created else 200
    record = record_from_row(row)
    return ProjectLifecycleResponse(
        project=summarize(
            record,
            (await project_counts(session, [record]))[record.slug],
            await encoder_mismatch(record.slug),
        ),
        job_id=str(started.job.id),
    )


@global_router.get('/jobs/{job_id}', response_model=JobView)
async def get_deployment_job(session: DbSessionDep, job_id: uuid.UUID) -> JobView:
    """One deployment-level job (``project_create``, ``project_delete``), with its parameters: the
    jobs that belong to no project, which the project-scoped ``/jobs/{job_id}`` cannot show.
    404 ``job_not_found`` for a project's job and for a job another person started."""
    from src.services.jobs.status import get_job

    return await get_job(session, job_id, project=None, requested_by=acting_person())


@global_router.patch(
    '/projects/{project}',
    response_model=ProjectLifecycleResponse,
    dependencies=[Depends(require_project_owner)],
)
async def patch_project(
    project: str,
    body: PatchProjectRequest,
    session: DbSessionDep,
) -> ProjectLifecycleResponse:
    record = await lifecycle.patch_project(
        slug=project,
        display_name=body.display_name,
        description=body.description,
        expected_revision=body.expected_revision,
    )
    await _publish_lifecycle_event('project.updated', record)
    return await _summary_response(session, record)


@global_router.post(
    '/projects/{project}/archive',
    response_model=ProjectLifecycleResponse,
    dependencies=[Depends(require_project_owner)],
)
async def archive_project(
    project: str,
    body: ArchiveRequest,
    session: DbSessionDep,
) -> ProjectLifecycleResponse:
    record = await lifecycle.archive_project(slug=project, expected_revision=body.expected_revision)
    await _publish_lifecycle_event('project.archived', record)
    return await _summary_response(session, record)


@global_router.post(
    '/projects/{project}/unarchive',
    response_model=ProjectLifecycleResponse,
    dependencies=[Depends(require_project_owner)],
)
async def unarchive_project(
    project: str,
    body: ArchiveRequest,
    session: DbSessionDep,
) -> ProjectLifecycleResponse:
    record = await lifecycle.unarchive_project(
        slug=project, expected_revision=body.expected_revision
    )
    await _publish_lifecycle_event('project.unarchived', record)
    return await _summary_response(session, record)


@global_router.post(
    '/projects/{project}/clone_settings',
    response_model=ProjectLifecycleResponse,
    dependencies=[Depends(require_project_owner), Depends(require_clone_source)],
)
async def clone_settings_route(
    project: str,
    body: CloneSettingsRequest,
    session: DbSessionDep,
) -> ProjectLifecycleResponse:
    record, keymap_clone_conflicts = await clone_mod.clone_settings_into(
        slug=project,
        from_slug=body.from_,
        axes=body.axes,
        expected_revision=body.expected_revision,
    )
    await _publish_lifecycle_event('project.updated', record)
    return await _summary_response(session, record, keymap_clone_conflicts=keymap_clone_conflicts)


@global_router.delete(
    '/projects/{project}',
    response_model=None,
    dependencies=[Depends(require_project_owner)],
    responses={
        200: {'model': DeleteDryRunResponse, 'description': 'Dry run (writes nothing)'},
        202: {'model': ProjectLifecycleResponse, 'description': 'Delete accepted; finishing'},
    },
)
async def delete_project(
    project: str,
    response: Response,
    session: DbSessionDep,
    dry_run: Annotated[bool, Query()] = False,
    confirm: Annotated[str | None, Query()] = None,
    force: Annotated[bool, Query()] = False,
) -> DeleteDryRunResponse | ProjectLifecycleResponse:
    """Dry run (200, writes nothing) or a guarded delete. A real delete
    answers **202** with the ``deleting`` record (delta 10): the drain
    wait, file/dir removal and tombstone run in the background so this
    always returns well under a proxy read timeout, regardless of how
    long the drain takes. ``job_id`` names the ``project_delete`` job; follow
    ``project.deleted`` on the global stream, or poll ``GET /projects/{project}``
    -> 404, to know when it finished."""
    if dry_run:
        report = await delete_mod.dry_run_delete(slug=project)
        return DeleteDryRunResponse(**report)
    record = await delete_mod.delete_project(slug=project, confirm=confirm, force=force)
    # Starting is idempotent on the project row: a re-DELETE of a `deleting` project (the retry
    # path) answers 202 and leaves the finish that is already queued or running to finish.
    try:
        started = await delete_mod.start_project_delete(session, project, force=force)
        job_id: str | None = str(started.job.id)
    except RequestRejectedError as exc:
        if exc.detail.get('error') != 'job_busy':
            raise
        job_id = exc.detail.get('active_job_id')
    response.status_code = 202
    summary = await _summary_response(session, record)
    summary.job_id = job_id
    return summary


@global_router.get('/projects/{project}/stats', response_model=ProjectStatsResponse)
async def get_project_stats(
    _project_record: Annotated[Any, Depends(bind_path_project)],
    session: DbSessionDep,
) -> ProjectStatsResponse:
    stats = await project_stats(session)
    return ProjectStatsResponse(**stats)
