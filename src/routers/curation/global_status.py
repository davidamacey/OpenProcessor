"""Global, project-less ``{api_prefix}/health``, ``{api_prefix}/system/status`` and
``{api_prefix}/events`` (review delta 1), for screens outside any project (the project list, the
create form, the combine wizard) and the System status page.

Registered on the projects ``global_router``: they answer with nothing
bound. The project's own ``/health`` and ``/events`` live under
``{api_prefix}/projects/{project}``. The global stream carries only
``project: null`` events (``project.*``, ``combine.*``, ``vlm.*``, and for an
administrator the events of the jobs of no project).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import Header, Query, Request
from fastapi.sse import EventSourceResponse
from pydantic import BaseModel

from src.config import get_settings
from src.core.auth import current_principal
from src.core.dependencies import AsyncFrameEngineDep
from src.routers.curation._event_streams import GlobalSubscriptionDep, StreamGuardDep, to_sse
from src.routers.curation.health import database_reachable, frame_engine_status, vlm_status
from src.routers.curation.projects import global_router
from src.routers.health import readiness_payload
from src.schemas.curation.system_status import SystemStatus
from src.services.events.sse import event_stream
from src.services.projects.membership import acting_person
from src.services.resource_links import service_url
from src.services.system_status import system_status


class GlobalHealthResponse(BaseModel):
    """Deployment facts only -- nothing here depends on a project. The
    scoped ``{prefix}/health`` serves the same facts plus the bound
    project's."""

    status: Literal['ok', 'degraded', 'down']
    frame_engine: dict[str, Any]
    vlm: dict[str, Any]
    mlflow_public_url: str | None = None
    version: str
    api_version: str


@global_router.get('/health', response_model=GlobalHealthResponse)
async def global_health(model_pool: AsyncFrameEngineDep) -> GlobalHealthResponse:
    """Deployment health: the frame engine, VLM, versions; ``down`` when the database does not answer."""
    frame_engine = await frame_engine_status(model_pool)
    database_up = await database_reachable()
    vlm = await vlm_status(scoped=False)

    overall: Literal['ok', 'degraded', 'down']
    if frame_engine['reachable'] and database_up:
        overall = 'ok' if vlm['reachable'] else 'degraded'
    elif database_up:
        overall = 'degraded'
    else:
        overall = 'down'

    return GlobalHealthResponse(
        status=overall,
        frame_engine=frame_engine,
        vlm=vlm,
        mlflow_public_url=service_url('mlflow'),
        version=get_settings().api_version,
        api_version='v1',
    )


@global_router.get('/system/status', response_model=SystemStatus)
async def global_system_status() -> SystemStatus:
    """The API, the services readiness judges (database, task queue, inference server, library
    store, models, faces and disk space) and the labeling model, one row each with one word for a
    healthy state and what each probe said. Always 200: a service that is down is a row with `ok`
    false (`GET /ready` answers 503 for the same state)."""
    _code, payload = await readiness_payload()
    return system_status(payload, await vlm_status(scoped=False))


@global_router.get('/events', response_class=EventSourceResponse)
async def global_events(
    request: Request,
    sub: GlobalSubscriptionDep,
    guard: StreamGuardDep,
    topic: str | None = Query(default=None, description='Optional topic filter.'),
    last_event_id: Annotated[
        str | None,
        Header(description='Resume point: the `id` of the last event the client received.'),
    ] = None,
) -> Any:
    """SSE stream of global events only (``project: null``): project
    lifecycle (``project.*``) and ``combine.*`` (``GLOBAL_EVENT_PREFIXES``), only those about
    the projects the signed-in person owns, the deployment-wide ``vlm.*``, and for an
    administrator the ``job.state`` and ``job.progress`` of the jobs that belong to no project
    (the ones ``GET /jobs`` lists). The stream ends when the person's session or key stops
    standing.
    A ``combine.*`` event names the project it builds in ``target``. No
    project's own events are ever delivered here; a project's config
    changes (``config.changed``) ride that project's own stream. Frames carry
    ``id`` and resume through ``Last-Event-ID`` like the project stream."""
    async for frame in event_stream(
        sub,
        last_event_id,
        topic=topic,
        person=acting_person(),
        admin=current_principal(request).is_admin,
        guard=guard,
    ):
        yield to_sse(frame)
