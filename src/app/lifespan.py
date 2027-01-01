"""Application lifecycle: startup steps and shutdown."""

import asyncio
import contextlib
import inspect
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError
from starlette.types import Message, Scope

from src.app import startup_gate
from src.app.resources import AppResources
from src.clients.model_pool import AsyncModelPool
from src.config.api_pools import executor_threads, model_channels, model_inflight
from src.config.direct_upload import check_direct_upload_config
from src.config.engine_client import declare_api_process, require_engine_secret
from src.config.frame_engine import frame_engine_url
from src.core.dependencies import FrameEngineClientFactory
from src.core.logging import get_logger
from src.db.engine import dispose_engines
from src.db.session import system_actor
from src.domain.query_language import warm_detector
from src.domain.query_sentence import warm_dates
from src.services.models import residency
from src.utils.cpu_pool import shutdown_cpu_executor
from src.utils.metrics_processes import forget_process


logger = get_logger(__name__)


def _preflight() -> None:
    """Refuse to start on a misconfiguration that would otherwise serve a broken store."""
    # Fail loudly on any retired env-var name before anything else initializes.
    from src.config.gpu_arbiter import reject_arbiter_on_home_footprint
    from src.config.retired_env import reject_retired_env

    reject_retired_env()
    reject_arbiter_on_home_footprint()

    # The API's engine calls are ones a person waits on; a secret that cannot be read stops it here.
    declare_api_process()
    require_engine_secret()

    # Ingest, combine and project delete call the front and read the kept photos: both settings
    # are needed from the first request on, not from the first photo.
    from src.clients.photo_path import require_front_settings

    require_front_settings()

    # A malformed OP_FACES_ENABLED refuses startup instead of guessing a privacy switch.
    from src.config.faces import faces_enabled

    faces_enabled()

    # Likewise a malformed OP_PLATE_TEXT_MAX_MODE: an unreadable ceiling must not read as `raw`.
    from src.config.plate_text import plate_text_ceiling

    plate_text_ceiling()

    # The lifespan runs unbound; steps that touch project data bind each
    # project in turn (src.services.projects.bootstrap).
    from src.services.accounts.passwords import log_blocklist_state

    log_blocklist_state()


async def _check_store_versioning() -> None:
    """With a bucket store, refuse to start on a bucket that keeps old versions: deleting there only
    adds a delete marker, so an erase would not remove a photo. The front starts only after this
    process is healthy, so a versioned bucket stops both."""
    from src.config.storage import store_is_bucket, store_s3_settings

    if not store_is_bucket():
        return
    from src.clients.storage.s3 import s3_store

    store = s3_store(store_s3_settings())
    await asyncio.to_thread(store.check_unversioned)
    logger.info('store_bucket_unversioned')


async def _start_pools() -> None:
    """The shared CPU executor and the high-throughput async model pool."""
    # Sizes are this process's share of the deployment totals (src/config/api_pools.py).
    threads = executor_threads()
    channels = model_channels()
    inflight = model_inflight()

    # Shared ThreadPoolExecutor for CPU-bound tasks (JPEG decode, resize).
    AppResources.shared_executor = ThreadPoolExecutor(
        max_workers=threads,
        thread_name_prefix='ingest-worker-',
    )
    logger.info('executor_initialized', workers=threads, type='ThreadPoolExecutor')

    # High-throughput async model pool: one gRPC channel is one TCP connection. The router
    # follows the active serving profile; with none it is the single configured server.
    from src.services.serving_router import build_router

    AppResources.async_model_pool = AsyncModelPool(
        url=frame_engine_url(),
        pool_size=channels,
        max_concurrent=inflight,
        verbose=False,
        router=await build_router(frame_engine_url()),
        make_room=residency.make_room,
    )
    await AppResources.async_model_pool.initialize()
    logger.info('model_pool_initialized', channels=channels, max_concurrent=inflight)
    from src.clients.frame_engine import open_pool

    AppResources.frame_engine_pool = await open_pool(pool_size=channels, max_concurrent=inflight)

    _open_video_engine()


def _open_video_engine() -> None:
    """Open the client of the video engines when analysis is on. A wrong setting is logged by its variable and
    leaves the client out: the photo library keeps working and the video side says nothing about engines."""
    from src.clients.video_engine import VideoEngineClient
    from src.config.env import EnvError
    from src.config.video_engine import VideoEngineSettings

    try:
        settings = VideoEngineSettings.from_env()
    except EnvError as exc:
        logger.error('video_engine_settings_invalid', detail=str(exc))
        return
    if settings.analyse == 'on':
        AppResources.video_engine = VideoEngineClient(settings.urls)


async def _report_stored_face_data() -> None:
    """Faces off: say at startup whether face data is still stored (counts only)."""
    from src.config.faces import faces_enabled

    if faces_enabled():
        return
    from src.services.face_privacy import stored_face_counts, stored_summary

    try:
        counts = await stored_face_counts()
    except (TimeoutError, OSError, SQLAlchemyError) as exc:
        logger.warning('faces_disabled_state_unknown', error_type=type(exc).__name__)
        return
    if counts.is_empty():
        logger.info('faces_disabled')
    else:
        logger.warning('faces_disabled_with_stored_data', detail=stored_summary(counts))


async def _check_core_library() -> None:
    """Look at the built-in ``core`` library; never create it (``db-migrate`` does, as the one
    service holding the vector role). An incomplete ``core`` is logged and served by ``/ready``
    as 503 with the reason, while ``/live`` stays 200: a restart loop would not make it."""
    from src.services.core_library import core_library_problem

    problem = await core_library_problem()
    if problem is not None:
        logger.error('core_library_not_ready', reason=problem)


async def _start_background_tasks() -> None:
    """Project registry, ops gauges, curation indexes and the config store poll."""
    # Projects foundation (P1): default record + poll loop, best-effort.
    from src.services.projects.bootstrap import startup_bootstrap_project_registry_safe

    AppResources.project_registry_poll_task = await startup_bootstrap_project_registry_safe()

    # Snapshot gauges (queue depth, embedding state, shards) for the dashboards.
    from src.services.curation.ops_metrics_refresh import refresh_loop as ops_metrics_refresh_loop

    AppResources.ops_metrics_task = asyncio.create_task(ops_metrics_refresh_loop())

    await _report_stored_face_data()

    # Config store poll task: fans out per active project, not `default`.
    from src.services.config_store import startup_bootstrap_config_store_safe
    from src.services.serving_router import refresh_tick

    pool = AppResources.async_model_pool
    AppResources.config_store_poll_task = await startup_bootstrap_config_store_safe(
        on_tick=refresh_tick(pool) if pool is not None else None
    )


async def _start_event_listener() -> None:
    # One Valkey subscription per process. ``start_listener`` only creates the two loop tasks: a Valkey
    # outage is handled inside them (the 2 s database tick keeps running), so nothing here is swallowed.
    from src.services.events.listener import start_listener

    await start_listener()
    AppResources.event_bus_started = True
    logger.info('event_listener_started')


def _warm_pe_encoder(app: FastAPI) -> None:
    # Best-effort: bind the PE-Core text encoder for GET /curation/search/text to the frame engine's
    # pe_text_encoder (src/clients/pe_encoder.py). Non-fatal when it is not ready yet: the
    # search endpoint retries the probe and answers 503 naming the model until it is.
    from tritonclient.utils import InferenceServerException

    from src.clients.pe_encoder import PEEncoder
    from src.utils.retry import RetryExhaustedError

    app.state.pe_encoder = PEEncoder(
        model_pool=AppResources.async_model_pool,
        make_room=residency.make_room_sync(frame_engine_url()),
    )
    try:
        app.state.pe_encoder.warm_text_encoder()
        app.state.pe_encoder.prime_text_backend()
        logger.info('pe_text_encoder_warmed', model=app.state.pe_encoder.text_model)
    except (RuntimeError, InferenceServerException, RetryExhaustedError) as exc:
        logger.warning('pe_text_encoder_warm_skipped', error=str(exc))


async def _warm_routes(app: FastAPI) -> None:
    """Build FastAPI's lazily constructed route state before the first real request.

    FastAPI 0.143 builds the effective route tables of every included router on the first
    request that is matched against them (about 0.9 s for 321 routes, once per uvicorn
    worker). One request that matches no route walks every router, so the cost is paid here
    instead of by the first search a worker answers (#356). A no-match request runs no
    handler and no dependency, so there is no side effect and no auth or project guard to
    bypass. Best-effort: a failure is logged and startup continues.
    """
    status: list[int] = []

    async def receive() -> Message:
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message: Message) -> None:
        if message['type'] == 'http.response.start':
            status.append(int(str(message['status'])))

    scope: Scope = {
        'type': 'http',
        'asgi': {'version': '3.0'},
        'http_version': '1.1',
        'method': 'GET',
        'scheme': 'http',
        'path': '/_route_warmup_no_match',
        'raw_path': b'/_route_warmup_no_match',
        'query_string': b'',
        'root_path': '',
        'headers': [(b'host', b'localhost')],
        'client': ('127.0.0.1', 0),
        'server': ('localhost', 80),
        'app': app,
    }
    try:
        await app(scope, receive, send)
        logger.info('route_state_warmed', status=status[0] if status else None)
    except (RuntimeError, OSError, ValueError) as exc:
        logger.warning('route_state_warm_skipped', error=str(exc))


async def _shutdown_step(step: str, run: Callable[[], Awaitable[None] | None]) -> None:
    """Run one shutdown step on its own: a failure is logged with the step name and
    never stops the steps after it. Startup is not routed through here, so a startup
    failure still propagates."""
    try:
        result = run()
        if inspect.isawaitable(result):
            await result
    except Exception:  # shutdown boundary: one failing step never stops the ones after it
        logger.warning('shutdown_step_failed', step=step, exc_info=True)


async def _stop_ops_metrics() -> None:
    if AppResources.ops_metrics_task is not None:
        AppResources.ops_metrics_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await AppResources.ops_metrics_task
        AppResources.ops_metrics_task = None


async def _stop_project_registry() -> None:
    from src.services.projects.bootstrap import shutdown_project_registry

    task = AppResources.project_registry_poll_task
    AppResources.project_registry_poll_task = None
    await shutdown_project_registry(task)


async def _stop_config_store_poll() -> None:
    from src.services.config_store import shutdown_config_store_poll

    task = AppResources.config_store_poll_task
    AppResources.config_store_poll_task = None
    await shutdown_config_store_poll(task)


async def _stop_event_bus() -> None:
    if AppResources.event_bus_started:
        AppResources.event_bus_started = False
        from src.services.events.listener import stop_listener

        await stop_listener()
        logger.info('event_listener_stopped')


async def _close_model_pool() -> None:
    pool, AppResources.async_model_pool = AppResources.async_model_pool, None
    if pool is not None:
        await pool.close()
        logger.info('model_pool_closed')
    engine, AppResources.frame_engine_pool = AppResources.frame_engine_pool, None
    if engine is not None:
        await engine.close()
    video, AppResources.video_engine = AppResources.video_engine, None
    if video is not None:
        await video.close()


def _shutdown_shared_executor() -> None:
    executor, AppResources.shared_executor = AppResources.shared_executor, None
    if executor is not None:
        executor.shutdown(wait=True)
        logger.info('executor_shutdown')


async def _run_shutdown() -> None:
    steps: list[tuple[str, Callable[[], Awaitable[None] | None]]] = [
        ('ops_metrics', _stop_ops_metrics),
        ('project_registry', _stop_project_registry),
        ('config_store_poll', _stop_config_store_poll),
        ('event_bus', _stop_event_bus),
        ('model_pool', _close_model_pool),
        # the ingest CPU pool: let running pixel work finish
        ('cpu_executor', shutdown_cpu_executor),
        ('shared_executor', _shutdown_shared_executor),
        ('model_clients', FrameEngineClientFactory.close_all),
        ('database', dispose_engines),
        ('metrics_files', lambda: forget_process(os.getpid())),
    ]
    for step, run in steps:
        await _shutdown_step(step, run)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifecycle manager.

    Args:
        app: FastAPI application instance (required by API contract, not used in implementation)

    Startup:
    - Refuse to start unless the database, queue and the frame engine answer and the
      database is at this image's schema head
    - Create shared ThreadPoolExecutor for CPU-bound tasks
    - Create AsyncModelPool for high-throughput inference
    - Shared frame engine gRPC client auto-created on first use
    - Reconcile orphaned job state left behind by a killed process

    Shutdown:
    - Close AsyncModelPool
    - Shutdown shared ThreadPoolExecutor
    - Close all frame engine gRPC connections
    - Dispose the database pools
    """
    # =========================================================================
    # STARTUP
    # =========================================================================
    logger.info('startup_begin', phase='initialization')

    # The startup work and every task it starts (they copy the context) act as the system; the warm-up
    # request below does not, as no request does: its actor comes from the principal.
    with system_actor('api startup'):
        _preflight()
        await _check_store_versioning()
        check_direct_upload_config()
        await startup_gate.require_control_plane()
        await _start_pools()
        await _check_core_library()
        await _start_background_tasks()
        await _start_event_listener()
        _warm_pe_encoder(app)
        await asyncio.to_thread(warm_dates)
        await asyncio.to_thread(warm_detector)
    await _warm_routes(app)

    logger.info(
        'service_ready',
        engine_url=frame_engine_url(),
    )

    yield

    # =========================================================================
    # SHUTDOWN
    # =========================================================================
    logger.info('shutdown_begin', phase='cleanup')

    with system_actor('api shutdown'):
        await _run_shutdown()

    logger.info('shutdown_complete')
