"""
Health and Monitoring Router

Provides liveness/readiness probes, service info, and connection pool
statistics.

- /live   — process responsive, no dependency probing (livenessProbe)
- /ready  — the database, the task queue, Triton, its required models
            and free disk space actively probed, one after another (readinessProbe / LB drain)
- /health — backward-compat alias for /ready
"""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import asdict
from typing import Any

import psutil
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy.exc import SQLAlchemyError

from src.app.startup_gate import startup_probes
from src.clients.model_client_manager import get_async_model_client, get_client_pool_stats
from src.config import get_settings
from src.config.faces import FRAME_ENGINE_FACE_DETECTOR, FRAME_ENGINE_FACE_RECOGNISER, faces_enabled
from src.config.frame_engine import frame_engine_url
from src.core import disk_space
from src.core.metrics import render_metrics
from src.db.schema_check import ProbeFailedError
from src.db.session import system_actor
from src.services import core_library
from src.services.core_encoder import install_encoder
from src.services.face_privacy import FaceDataCounts, stored_face_counts, stored_summary
from src.services.library.video import transcript_link
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import (
    crop_input_problem,
    encoder_input_problem,
    models_not_ready,
    ocr_input_problem,
    on_demand_model_names,
    required_model_names,
    unloaded_ok_model_names,
)
from src.tasks.runtime.gpu_app import visible_devices
from src.utils.maintenance_state import read_state
from src.utils.upstream_errors import UpstreamError


logger = logging.getLogger(__name__)

router = APIRouter(
    tags=['Health & Monitoring'],
)


# Readiness-probe timeout. Kept short so a degraded dep does not stall
# the probe past a typical k8s readiness-check window.
_READY_PROBE_TIMEOUT_S = 2.0
_FACES_OFF = 'disabled (OP_FACES_ENABLED=false)'
_FACE_STATE_ERRORS = (TimeoutError, OSError, RuntimeError, SQLAlchemyError)


async def _bounded_probe(name: str, check: Callable[[], Awaitable[str]]) -> tuple[bool, str]:
    """The one readiness boundary: run ``check`` and turn any failure into a not-ready entry.

    ``ProbeFailedError`` and a timeout carry their own detail. Any other exception means the probe
    could not run (an unreadable secret, bad settings, a client error): the dependency is down
    for readiness, so ``/ready`` answers 503 naming it, never 500. The body gets only the
    exception class (the message may hold a path); the log line gets the message.
    """
    try:
        return True, await check()
    except ProbeFailedError as exc:
        return False, str(exc)
    except TimeoutError:
        return False, f'timeout after {_READY_PROBE_TIMEOUT_S}s'
    except Exception as exc:  # readiness boundary: a probe that cannot run is a not-ready entry
        logger.warning('readiness probe %s could not run: %s', name, exc, exc_info=True)
        return False, type(exc).__name__


async def _probe_dependency(name: str) -> tuple[bool, str]:
    """Run the startup probe of ``name`` (database, queue) off the event loop, bounded.

    The same probes the startup wait uses, so readiness and start agree on what "up" means.
    """

    async def check() -> str:
        probe = startup_probes()[name]
        await asyncio.wait_for(asyncio.to_thread(probe), timeout=_READY_PROBE_TIMEOUT_S)
        return 'ok'

    return await _bounded_probe(name, check)


async def _probe_core_library() -> tuple[bool, str]:
    """The built-in ``core`` library exists and follows ``OP_CORE_ENCODER`` (read only: the
    ``db-migrate`` step makes it). Not ready names what is missing; ``/live`` is unaffected."""

    async def check() -> str:
        with system_actor('readiness probe'):  # /ready has no caller; the database refuses no actor
            problem = await asyncio.wait_for(
                core_library.core_library_problem(), timeout=_READY_PROBE_TIMEOUT_S
            )
        if problem is not None:
            raise ProbeFailedError(problem)
        return 'ok'

    return await _bounded_probe('core_library', check)


async def _probe_triton() -> tuple[bool, str]:
    """Probe Triton via a real ``is_server_live()`` gRPC round-trip.

    Inspecting ``get_client_pool_stats().active_connections`` is not a
    valid readiness signal: it stays 0 until the first real infer call
    lands on the pool. Combined with ``depends_on: service_healthy`` on
    dependent containers, that produces a startup deadlock — dependents
    wait for api to report healthy, but nothing is calling Triton
    through api to wake the pool, so the count never moves.

    ``is_server_live()`` actively probes Triton via the async client
    (created lazily on first call). The side effect is exactly what we
    want for a readiness check: it both tests reachability AND warms the
    connection so subsequent infer requests skip the
    connection-establishment cost. Bounded by ``_READY_PROBE_TIMEOUT_S``
    so a degraded Triton can't stall the probe past the k8s readiness
    window.
    """

    async def check() -> str:
        client = await asyncio.wait_for(
            get_async_model_client(frame_engine_url()),
            timeout=_READY_PROBE_TIMEOUT_S,
        )
        if not await asyncio.wait_for(client.is_server_live(), timeout=_READY_PROBE_TIMEOUT_S):
            raise ProbeFailedError('is_server_live returned False')
        return 'is_server_live OK'

    return await _bounded_probe('triton', check)


async def _probe_required_models() -> tuple[bool, str, list[dict[str, str]]]:
    """Check that every required model is READY in Triton's repository index.

    Triton runs with ``--exit-on-error=false``, so a model that failed to load
    leaves the server live; only the index shows it. An unreadable index counts
    as not ready (fail closed).
    """
    required = required_model_names()
    on_demand = on_demand_model_names(required)
    unloaded_ok = unloaded_ok_model_names(required)
    try:
        index = await asyncio.wait_for(
            ModelControlService().get_repository_index(),
            timeout=_READY_PROBE_TIMEOUT_S,
        )
    except TimeoutError:
        reason = f'repository index timeout after {_READY_PROBE_TIMEOUT_S}s'
        return False, reason, [{'name': n, 'state': 'UNKNOWN', 'reason': reason} for n in required]
    except UpstreamError as exc:
        reason = f'repository index unreachable: {exc.reason}'
        return False, reason, [{'name': n, 'state': 'UNKNOWN', 'reason': reason} for n in required]
    bad = models_not_ready(index, required, on_demand, unloaded_ok)
    if bad:
        names = ', '.join(f'{b["name"]} ({b["state"]})' for b in bad)
        return False, f'required models not READY: {names}', bad
    # An on-demand model may be unloaded, and an unloaded model has no configuration to read;
    # it is checked when it is loaded and used.
    ready = {str(e.get('name', '')) for e in index if e.get('state') == 'READY'}
    required = [n for n in required if n not in on_demand and (n not in unloaded_ok or n in ready)]
    settings = get_settings().models
    if settings.PE_CROP_MODEL in required:
        # The engine's built size is what the API letterboxes crops to: a mismatch would send
        # the server shapes it rejects, or vectors of a size the space was not built at.
        problem = crop_input_problem(
            await ModelControlService().get_model_config(settings.PE_CROP_MODEL),
            settings.PE_CROP_MODEL,
            settings.PE_CROP_SIZE,
        )
        if problem:
            bad = [{'name': settings.PE_CROP_MODEL, 'state': 'MISCONFIGURED', 'reason': problem}]
            return False, problem, bad
    core = install_encoder()
    if core.key == 'mobileclip' and core.frame.model in required:
        problem = encoder_input_problem(
            await ModelControlService().get_model_config(core.frame.model), core.frame.model
        )
        if problem:
            bad = [{'name': core.frame.model, 'state': 'MISCONFIGURED', 'reason': problem}]
            return False, problem, bad
    ocr = await _ocr_input_problem(required)
    if ocr is not None:
        name, problem = ocr
        return False, problem, [{'name': name, 'state': 'MISCONFIGURED', 'reason': problem}]
    detail = f'{len(required)} required models READY'
    loadable = list(dict.fromkeys([*on_demand, *(n for n in unloaded_ok if n not in ready)]))
    if loadable:
        detail += f', loadable on demand: {", ".join(loadable)}'
    return True, detail, []


async def _ocr_input_problem(required: list[str]) -> tuple[str, str] | None:
    """The first required OCR model that takes no UINT8 input, as ``(name, why)``. OCR is not
    in the default list; a deployment that requires it must have the models the engine runs."""
    settings = get_settings().models
    for name in dict.fromkeys((settings.OCR_DET_MODEL, settings.OCR_REC_MODEL)):
        if name in required:
            problem = ocr_input_problem(await ModelControlService().get_model_config(name), name)
            if problem:
                return name, problem
    return None


async def _disk_entry() -> dict[str, Any]:
    """The ``services.disk`` report: ``ok``, ``low`` (a warning; still ready) or ``critical``
    (not ready). The database volume lives in the Postgres container, which this process
    cannot see; its own healthcheck and the Postgres exporter cover it."""
    volumes = [disk_space.data_volume()]
    level = disk_space.worst(volumes)
    return {
        'ok': level != 'critical',
        'status': level,
        'volumes': {
            v.volume: {'free_ratio': round(v.free_ratio, 4), 'level': v.level} for v in volumes
        },
    }


def _maintenance_entry() -> dict[str, Any]:
    """The ``services.maintenance`` report: not ready while a restore (or an unreadable maintenance
    file) holds the install, so a load balancer drains it. ``/`` stays 200, so no container restarts."""
    state = read_state().state
    return {
        'ok': state.level == 'off',
        'level': state.level,
        'reason': state.reason,
        'detail': state.label or 'off',
    }


async def _face_data_counts() -> FaceDataCounts:
    with system_actor('readiness probe'):
        return await asyncio.wait_for(stored_face_counts(), timeout=_READY_PROBE_TIMEOUT_S)


async def _faces_entry() -> dict[str, Any]:
    """The ``services.faces`` report. Informational: it never changes readiness, because
    stored face data is refused by every route and 503 would take the API down for it."""
    if faces_enabled():
        return {'enabled': True}
    try:
        counts = await _face_data_counts()
    except _FACE_STATE_ERRORS as exc:
        return {
            'enabled': False,
            'stored': None,
            'detail': f'face data state unknown: {type(exc).__name__}',
        }
    stored = asdict(counts)
    if counts.is_empty():
        return {'enabled': False, 'stored': stored, 'detail': 'faces are off; no face data stored'}
    return {'enabled': False, 'stored': stored, 'detail': stored_summary(counts)}


async def _opentranscribe_entry() -> dict[str, Any]:
    """The ``services.opentranscribe`` report: it reads the stored link, a database read with no caller."""
    with system_actor('readiness probe'):
        return await transcript_link.health_entry()


async def readiness_payload() -> tuple[int, dict[str, Any]]:
    """Probe every dependency in turn (no fan-out); build the payload. ``/ready`` serves it and so
    does the curation ``system/status`` route.

    Returns the HTTP status code (200 if every dep and required model is
    ready, 503 otherwise)
    and a JSON-serializable body listing per-service status + detail.
    """
    settings = get_settings()
    database_ok, database_detail = await _probe_dependency('database')
    queue_ok, queue_detail = await _probe_dependency('queue')
    triton_ok, triton_detail = await _probe_triton()

    services: dict[str, Any] = {
        'database': {'ok': database_ok, 'detail': database_detail},
        'queue': {'ok': queue_ok, 'detail': queue_detail},
        'triton': {'ok': triton_ok, 'detail': triton_detail, 'url': frame_engine_url()},
    }
    all_ok = database_ok and queue_ok and triton_ok
    if database_ok:
        core_ok, core_detail = await _probe_core_library()
        services['core_library'] = {'ok': core_ok, 'detail': core_detail}
        all_ok = all_ok and core_ok
    if triton_ok:
        # Without a reachable Triton the models cannot be judged; the triton
        # entry already fails the probe.
        required = required_model_names()
        models_ok, models_detail, not_ready = await _probe_required_models()
        services['models'] = {
            'ok': models_ok,
            'detail': models_detail,
            'not_ready': not_ready,
            'required': len(required),
            'loadable': list(
                dict.fromkeys(
                    [*on_demand_model_names(required), *unloaded_ok_model_names(required)]
                )
            ),
        }
        all_ok = all_ok and models_ok
    services['faces'] = await _faces_entry()
    services['opentranscribe'] = await _opentranscribe_entry()
    services['disk'] = await _disk_entry()
    all_ok = all_ok and services['disk']['ok']
    services['maintenance'] = _maintenance_entry()
    all_ok = all_ok and services['maintenance']['ok']
    payload: dict[str, Any] = {
        'status': 'ready' if all_ok else 'not_ready',
        'version': settings.api_version,
        'api_version': 'v1',
        'services': services,
    }
    return (200 if all_ok else 503), payload


@router.get('/', response_model=None)
def root() -> dict[str, Any]:
    """
    Service information endpoint.

    Returns available endpoints, models, and backend configuration.
    """
    settings = get_settings()
    faces_on = faces_enabled()
    core = install_encoder()

    return {
        'service': 'Visual AI API',
        'version': settings.api_version,
        'api_versions': {
            'current': 'v1',
            'supported': ['v1'],
            'deprecated': [],
        },
        'status': 'running',
        'endpoints': {
            'detection': '/detect (or /v1/detect)',
            'faces': '/faces (or /v1/faces)' if faces_on else _FACES_OFF,
            'embed': '/embed (or /v1/embed)',
            'search': '/search (or /v1/search)',
            'ingest': '/ingest (or /v1/ingest)',
            'analyze': '/analyze (or /v1/analyze)',
            'ocr': '/ocr (or /v1/ocr)',
            'clusters': '/clusters (or /v1/clusters)',
            'query': '/query (or /v1/query)',
            'persons': '/persons (or /v1/persons)' if faces_on else _FACES_OFF,
        },
        'models': {
            'detection': settings.models.YOLO_MODEL,
            'face_detection': FRAME_ENGINE_FACE_DETECTOR if faces_on else None,
            'face_embedding': FRAME_ENGINE_FACE_RECOGNISER if faces_on else None,
            'core_encoder': core.key,
            'core_image_encoder': core.frame.model,
            'core_text_encoder': core.text_model,
            'ocr_detection': settings.models.OCR_DET_MODEL,
            'ocr_recognition': settings.models.OCR_REC_MODEL,
        },
        'backend': {
            'triton_url': f'grpc://{frame_engine_url()}',
            'gpu_available': len(visible_devices()) > 0,
        },
    }


@router.get('/live')
def live() -> dict[str, str]:
    """Liveness probe — process is responsive, no dependency probing.

    Designed for k8s ``livenessProbe`` and the container HEALTHCHECK: a
    true response here means the event loop is healthy and the process
    should NOT be restarted. A degraded dependency (Triton)
    must NOT flap liveness; use /ready for that.
    """
    return {'status': 'alive'}


@router.get('/ready')
async def ready() -> JSONResponse:
    """Readiness probe — the database, the queue, Triton, its required models and free disk space.

    Returns 200 with ``status='ready'`` when every dep responds; 503
    with per-service detail when at least one is unreachable. Designed
    for k8s ``readinessProbe`` and for an upstream LB to drain traffic
    from this instance during dependency degradation without killing
    the process.
    """
    status_code, payload = await readiness_payload()

    # Best-effort process / GPU resource snapshot — informational only;
    # never gates readiness. Kept off /live to keep liveness probes
    # branch-free.
    settings = get_settings()
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    payload['resources'] = {
        'memory_mb': round(memory_info.rss / 1024 / 1024, 2),
        'cpu_percent': process.cpu_percent(),
    }
    payload.setdefault('version', settings.api_version)
    return JSONResponse(status_code=status_code, content=payload)


@router.get('/health')
async def health() -> JSONResponse:
    """Backward-compat alias for :func:`ready`.

    Existing dashboards, scripts, and operator runbooks call /health and
    expect the dep-probing behavior. New callers should target /live
    (liveness) or /ready (readiness) explicitly.
    """
    return await ready()


@router.get('/health/pe_text')
def pe_text_health(request: Request) -> JSONResponse:
    """PE-Core text encoder status (backs ``GET /curation/search/text``).

    200 once the Triton text model is bound; 503 while cold or when the model was not ready.
    Local to this process; does not probe Triton.
    """
    encoder = getattr(request.app.state, 'pe_encoder', None)
    if encoder is None:
        return JSONResponse(
            status_code=503, content={'ready': False, 'detail': 'PE encoder not constructed'}
        )
    status = encoder.text_status()
    return JSONResponse(status_code=200 if status['ready'] else 503, content=status)


@router.get('/metrics')
def metrics() -> Response:
    """Prometheus exposition endpoint (scraped by the monitoring stack)."""
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)


@router.get('/connection_pool_info', response_model=None)
def connection_pool_info() -> dict[str, Any]:
    """
    Triton gRPC connection pool statistics.

    Useful for monitoring shared client usage and A/B testing.
    """
    stats = get_client_pool_stats()

    return {
        'shared_client_pool': {
            'active': stats['active_connections'] > 0,
            'connection_count': stats['active_connections'],
            'triton_urls': stats['urls'],
        },
        'usage_info': {
            'shared_client_enabled': 'Use ?shared_client=true (default)',
            'per_request_client': 'Use ?shared_client=false for testing',
            'performance_impact': {
                'shared_mode': 'Enables batching, 400-600 RPS (recommended)',
                'per_request_mode': 'No batching, 50-100 RPS (testing only)',
            },
        },
        'testing': {
            'example_shared': "curl 'http://localhost:9600/predict/small?shared_client=true' -F 'image=@test.jpg'",
            'example_per_request': "curl 'http://localhost:9600/predict/small?shared_client=false' -F 'image=@test.jpg'",
            'check_batching': "docker compose logs frame-engine | grep 'batch size'",
        },
    }
