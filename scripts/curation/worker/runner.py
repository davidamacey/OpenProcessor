"""The detection worker's ``run()`` entry point: wiring and shutdown.

The pipeline's tasks live in ``flow``, ``stage_a``, ``stage_sam`` and
``stage_b``; shared state in ``pipeline``.
"""

from __future__ import annotations

import asyncio
import collections
import contextlib
import functools
import os
import signal
import time
from functools import partial
from typing import TYPE_CHECKING, Any

from scripts.curation.worker.client import SegmenterClient
from scripts.curation.worker.crash import log_drain_results, spawn_critical
from scripts.curation.worker.crop_gate import CropGate
from scripts.curation.worker.fairness import FairnessScheduler, liveness_loop
from scripts.curation.worker.flow import metrics_reporter, producer, writer
from scripts.curation.worker.no_verdict import NoVerdictCounter, max_no_verdict_attempts
from scripts.curation.worker.pipeline import COMBINED_CHUNK, VISIBLE_CHUNK, PipelineContext
from scripts.curation.worker.stage_a import stage_a_consumer, stage_a_vlm_visible
from scripts.curation.worker.stage_b import stage_b_combined
from scripts.curation.worker.stage_sam import stage_a_sam_consumer
from scripts.curation.worker.vlm_outage import VlmOutage
from src.clients.frame_engine import open_pool as open_engine_pool
from src.core.logging import get_logger
from src.services.curation.worker_liveness import heartbeat_loop
from src.services.detection.cascade_detect.ocr_recognizer import PaddleOcrTextRecognizer
from src.services.detection.cascade_detect.region_detector import RegionDetector
from src.services.detection.profile_registry import get_active_region_profile
from src.services.labeling.vlm_factory import build_uncached_labeler as build_vlm_labeler
from src.services.models import residency
from src.services.models.model_control import ModelControlService
from src.services.models.model_readiness import installed_models
from src.services.models.model_wait import wait_while_models_load
from src.services.serving_router import open_routed_pool, sync_router
from src.utils.upstream_errors import UpstreamError


logger = get_logger('curation_worker')

if TYPE_CHECKING:
    import argparse
    from collections.abc import Coroutine

    from aiohttp import web

    from scripts.curation.worker.state import _ItemTask


async def _start_metrics_http_server(*, port: int) -> web.AppRunner:
    """Stand up a minimal aiohttp /metrics endpoint inside the worker.

    The worker process otherwise has no HTTP surface, so Prometheus
    cannot scrape its in-process registry. This helper exposes the
    process-default :mod:`prometheus_client` registry — which is the
    same registry the stage histograms register on at import time —
    at ``GET /metrics``.

    Returned :class:`aiohttp.web.AppRunner` is the cleanup handle the
    caller stops on shutdown.
    """
    from aiohttp import web as _web
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    async def _metrics_handler(_request: _web.Request) -> _web.Response:
        return _web.Response(body=generate_latest(), content_type=CONTENT_TYPE_LATEST.split(';')[0])

    app = _web.Application()
    app.router.add_get('/metrics', _metrics_handler)
    runner = _web.AppRunner(app, access_log=None)
    await runner.setup()
    site = _web.TCPSite(runner, host='0.0.0.0', port=port)  # nosec B104  container-internal metrics port, published nowhere; Prometheus scrapes it over the compose network
    await site.start()
    logger.info('region_worker_metrics_server_started', port=port)
    return runner


def _install_stop_signal_handlers() -> asyncio.Event:
    """Return an event set by the first SIGINT/SIGTERM."""
    stop_event = asyncio.Event()

    def _on_signal(*_: object) -> None:
        if not stop_event.is_set():
            logger.info('stop_requested')
            stop_event.set()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _on_signal)
    return stop_event


async def _build_region_embedder() -> Any:
    """The frame-engine pool that embeds the boxes, or None when disabled or the crop encoder is not
    installed. An installed one that is not loaded is loaded by the first flush (``call_engine``)."""
    region_embed_engine = None
    if os.environ.get('OP_REGION_EMBED_ENABLED', 'true').strip().lower() not in (
        '0',
        'false',
        'no',
    ):
        from src.app.resources import get_frame_engine_pool
        from src.clients.pe_encoder import PE_CROP_MODEL

        try:
            index = await ModelControlService().get_repository_index()
        except UpstreamError as exc:
            # not known to be missing: each flush asks the engine again
            logger.warning('region_embed_readiness_probe_failed', error=str(exc))
            index = None
        if index is None or PE_CROP_MODEL in installed_models(index):
            region_embed_engine = get_frame_engine_pool()
        else:
            logger.warning(
                'region_embed_disabled_model_not_installed',
                model=PE_CROP_MODEL,
                detail='box vectors will not be written this run',
            )
    return region_embed_engine


def _spawn_into(
    pipeline: list[asyncio.Task[Any]], coro: Coroutine[Any, Any, Any], *, name: str
) -> asyncio.Task[Any]:
    task = spawn_critical(coro, name=name)
    pipeline.append(task)
    return task


async def _cancel_all(tasks: list[asyncio.Task[Any]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run(args: argparse.Namespace) -> int:
    """Streaming producer/consumer pipeline.

    Replaces the burst pattern (fetch -> gather all -> bulk write -> repeat)
    with a continuous flow:

      Producer task: pulls _ItemTask batches from the record store, builds the
        crop JPEG in a thread (RAM cache or HDD fallback), and feeds a
        bounded asyncio.Queue. Tracks an ``in_flight`` set so it
        doesn't re-fetch crops the consumers haven't finished updating
        in the store yet.

      Writer task: drains completed tasks via asyncio.Queue and bulk-
        updates the record store on a small interval (or when a soft-batch
        threshold hits). Decoupled from consumers so store writes don't
        block GPU work.

      Consumer tasks (N = ``--concurrency``): pull from input queue,
        run the segmenter + VLM + OCR chain in ``_process_crop``, push
        the result to the writer queue.

    Result: the secondary-segmenter GPU and the shared VLM stay
    continuously fed; the OS poll + bulk-write phases overlap with GPU
    work instead of stopping it.
    """
    stop_event = _install_stop_signal_handlers()

    from src.app.resources import AppResources

    pool = await open_routed_pool(
        pool_size=args.pool_size, max_concurrent=64, url=args.frame_engine
    )
    # Sync callers (the OCR service, PE text) route through the same router.
    AppResources.async_model_pool = pool
    # Derived files and the region detector call the engine through this pool.
    AppResources.frame_engine_pool = await open_engine_pool(
        pool_size=args.pool_size, max_concurrent=64
    )

    # LG-1: write the box embedding at flush time so a fresh install
    # doesn't depend solely on the re-index of the box space
    # (the one-off catch-up for items ingested before this stage existed).
    # Gated: disabled entirely by OP_REGION_EMBED_ENABLED=false, or
    # auto-disabled with a warning if the model server doesn't report the PE crop encoder
    # READY at startup -- a missing/unloaded model must not spam a failure
    # log every flush.
    # Asked once, at start: the models must be READY first, or the embedder would be switched off
    # for the life of this process because the crop encoder was still loading.
    await wait_while_models_load(stop_event.is_set, sleep_s=args.claim_poll_interval)
    region_embed_engine = await _build_region_embedder()

    started_at = time.monotonic()

    from src.services.projects.registry import ProjectRegistry
    from src.services.projects.script_binding import only_project

    registry = ProjectRegistry()
    project_filter = getattr(args, 'project', None)

    class _WorkerProjects:
        """The registry as this worker sees it: active projects, narrowed
        to ``--project`` when given."""

        async def ensure_fresh(self) -> None:
            await registry.ensure_fresh()
            # Once per producer cycle: follow a serving-profile change and the ready rows.
            await sync_router(pool)

        def active_projects(self) -> list[Any]:
            return only_project(registry.active_projects(), project_filter)

    project_registry = _WorkerProjects()
    fairness_scheduler = FairnessScheduler()

    # Per-project: one RegionRuntime per active project,
    # each fed by its OWN pinned ConfigStore -- alpha activating a
    # profile never touches beta's runtime because each slug's store
    # and holder entry are independent. The worker is multi-project by default (no
    # ``--project``); ``project_registry.active_projects()`` (already
    # narrowed to ``--project`` when given, via ``only_project``) is the
    # single source of truth for which slugs to hold a runtime for --
    # never the process's own (often unbound) context.
    from scripts.curation.worker.runtime import RuntimeHolder, aclose_logged, maybe_hot_reload
    from src.config.project_context import bind_project
    from src.services.config_store.global_store import get_global_config_store
    from src.services.config_store.store import get_config_store as _get_config_store
    from src.services.labeling.vlm_endpoints import active_vlm_endpoint as _active_vlm_endpoint
    from src.services.labeling.vlm_prompts import active_prompt_pack as _active_prompt_pack

    runtime_holder = RuntimeHolder()
    # slug -> that project's pinned ConfigStore. Built the FIRST time
    # each project is seen, strictly before anything else for that
    # project resolves a store (B3: an accidental `mode='live'` store
    # from some other, earlier, default-mode `get_config_store()` call
    # would make the pinned design inert -- the store is created here,
    # pinned, before this project's first item is ever fetched).
    project_stores: dict[str, Any] = {}
    # the deployment-wide VLM registry. ONE pinned store shared by every
    # project's sync, created here (before anything can create a live one) so
    # its snapshot only moves at a quiesce point like a project's own.
    registry_store = get_global_config_store(mode='pinned')
    # The worker's `config_runtime_reports` row is written at startup, at every swap, and at
    # least every 60s -- throttled per project so N active projects don't turn into N writes
    # every single poll cycle.
    _runtime_doc_last_written: dict[str, float] = {}
    _RUNTIME_DOC_INTERVAL_S = 60.0
    import socket as _socket

    _hostname = _socket.gethostname()

    async def _sync_project_runtime(record: Any) -> None:
        """One project's hot-reload check (sec 4.5 step 2), run once per
        producer cycle for every active project. Binds ``record`` for
        the duration of the store refresh/build so every config read
        (``get_active_region_profile()``, ``active_prompt_pack()``,
        ``get_curation_config()``) resolves THIS project's own config,
        never whatever project happened to be bound before. Never
        suppresses ``ProjectNotBoundError`` or any other exception silently
        -- a failure here is logged and this project's existing runtime
        (if any) simply keeps running unchanged until the next cycle.
        """
        try:
            with bind_project(record):
                store = project_stores.get(record.slug)
                if store is None:
                    store = _get_config_store(mode='pinned')
                    project_stores[record.slug] = store
                rt = await maybe_hot_reload(
                    store=store,
                    registry=registry_store,
                    holder=runtime_holder,
                    slug=record.slug,
                    args=args,
                    queues=[in_q, vlm_visible_q, sam_q, combined_q, out_q],
                    get_active_profile=get_active_region_profile,
                    get_active_pack=_active_prompt_pack,
                    get_active_vlm=_active_vlm_endpoint,
                    region_detector_cls=RegionDetector,
                    ocr_recognizer_cls=PaddleOcrTextRecognizer,
                    segmenter_cls=SegmenterClient,
                    build_vlm=partial(build_vlm_labeler, usage_source='vlm_worker'),
                )
                if rt is None:
                    return
                rt.models_off = await residency.turned_off()
                last = _runtime_doc_last_written.get(record.slug, 0.0)
                if time.monotonic() - last < _RUNTIME_DOC_INTERVAL_S:
                    return
                from scripts.curation.worker.runtime import (
                    applied_config_revision,
                    report_applied_config,
                )

                await report_applied_config(
                    hostname=_hostname,
                    config_revision=applied_config_revision(
                        store, registry_store, runtime_holder, record.slug
                    ),
                )
                _runtime_doc_last_written[record.slug] = time.monotonic()
        except Exception as exc:
            logger.warning('project_runtime_sync_failed', project=record.slug, error=str(exc))

    in_flight: set[str] = set()
    # crop_id -> owning project slug, for the per-project in-flight caps
    # and liveness counts (projects_plan.md §5.1).
    in_flight_owner: dict[str, str] = {}
    in_flight_lock = asyncio.Lock()
    # crop_id -> monotonic time the writer released it after a successful
    # write. A pending search that STARTED before that moment may carry the
    # pre-write (still pending) doc, so the producer drops those hits; a
    # search started after it sees the write (the bulk uses
    # refresh='wait_for'). Without this, a crop released between a
    # search's start and its response was re-queued and ran the whole
    # cascade a second time.
    released_at: dict[str, float] = {}

    # Pipeline (hybrid: ≤ 2 VLM round-trips per crop, with the cheap
    # visibility pre-filter shielding the slow segmenter GPU and the
    # heavy combined call from non-region crops):
    #
    #   in_q             -> Stage A.primary (pending_verification + primary-
    #                       detector model call)
    #                       splits into:
    #                         - has candidate         -> combined_q
    #                         - primary miss / secondary-shape -> vlm_visible_q
    #
    #   vlm_visible_q  -> Stage A.vlm_visible (batched yes/no
    #                       VISIBLE_CHUNK per call, fail-OPEN on parse error)
    #                       splits into:
    #                         - visible=True          -> sam_q
    #                         - visible=False         -> out_q (no_region_visible)
    #
    #   sam_q            -> Stage A.secondary + text-hint OCR re-pass
    #                       splits into:
    #                         - high-conf skip        -> out_q (detected)
    #                         - candidate found        -> combined_q
    #                         - all detectors miss     -> out_q (no_region_box)
    #
    #   combined_q       -> Stage B (batched combined VLM call,
    #                       COMBINED_CHUNK per call)
    #                       writes detected / verify_rejected / no_region_visible
    #                       to out_q
    #
    #   out_q            -> writer (batched OS bulk_update)
    #
    # Visible filter rationale: the secondary segmenter is the
    # bottleneck. A yes/no VLM call is cheap batched but skips the
    # segmenter + combined call for every "no region visible" crop.
    # Even a modest skip rate recovers more segmenter + VLM budget than
    # the pre-filter consumes. Primary-hit crops bypass the filter
    # entirely (we already know there's a region); only primary-miss +
    # secondary-shape crops walk it.
    #
    # Inter-stage queues are sized large so the slow side never starves
    # the fast side. RAM cost is ~30 KB JPEG per task, so even 2k
    # queued = ~60 MB.
    in_q: asyncio.Queue[_ItemTask | None] = asyncio.Queue(maxsize=args.concurrency * 2)
    vlm_visible_q: asyncio.Queue[_ItemTask | None] = asyncio.Queue(maxsize=2000)
    sam_q: asyncio.Queue[_ItemTask | None] = asyncio.Queue(maxsize=args.concurrency * 2)
    combined_q: asyncio.Queue[_ItemTask | None] = asyncio.Queue(maxsize=2000)
    out_q: asyncio.Queue[_ItemTask | None] = asyncio.Queue(maxsize=args.concurrency * 8)
    # Number of Stage B (combined VLM) consumers. Each consumer drains
    # combined_q in chunks of COMBINED_CHUNK (6 per upstream call) so
    # the effective VLM concurrency = consumers x chunk = 16 x 6 = 96
    # in-flight. The removed visibility stage no longer competes for
    # VLM slots, so we can spend the full VLM budget on the combined
    # call (which subsumes both old calls).
    vlm_concurrency = int(os.environ.get('OP_REGION_WORKER_VLM_CONCURRENCY') or '16')
    # Visibility pre-filter: cheap yes/no, packed VISIBLE_CHUNK per call.
    # Default 8 consumers gives 8 x 6 = 48 in-flight calls at the
    # upstream VLM, well under the combined-call budget of 16 x 6 = 96.
    # The visible filter is fast (~2s/call) so it doesn't need as many
    # consumers as the heavier combined call.
    vlm_visible_concurrency = int(os.environ.get('OP_REGION_WORKER_VLM_VISIBLE_CONCURRENCY') or '8')

    metrics = {
        'total_processed': 0,
        'total_written': 0,
        'consecutive_empty_polls': 0,
        # vlm_visible_skipped: primary-miss / secondary-shape crops
        # that the visibility pre-filter short-circuited to
        # no_region_visible (no segmenter call, no combined call). The
        # point of this stage; bigger is better.
        'vlm_visible_skipped': 0,
        # vlm_visible_kept: crops that passed the filter and went on
        # to the secondary-segmenter stage. Together with skipped, lets
        # us compute the filter's skip rate at a glance.
        'vlm_visible_kept': 0,
        # visible_no_verdict: crops the visibility VLM call answered with
        # nothing (empty reply). Left pending for a retry, up to the
        # no-verdict cap.
        'visible_no_verdict': 0,
        # visible_no_verdict_cap_hits: crops that reached the cap there and
        # were sent on to detection (fail open).
        'visible_no_verdict_cap_hits': 0,
        # combined_bbox_wrong: the VLM said the region IS visible but
        # the proposed bbox was wrong. We write verify_rejected and do
        # NOT re-loop the segmenter (avoids re-introducing a 2nd VLM
        # call). If this counter climbs high, future work could add a
        # text-hint retry path.
        'combined_bbox_wrong': 0,
        # combined_parse_failure: per-crop entry missing or unparseable
        # in the batched response. Crop is dropped from in_flight so
        # the next producer poll re-fetches it, up to the no-verdict cap.
        'combined_parse_failure': 0,
        # combined_no_bbox_verdict: the VLM said a region is visible but
        # answered null / nothing on the candidate box. Left pending (no
        # write) for a retry, up to the no-verdict cap.
        'combined_no_bbox_verdict': 0,
        # combined_no_verdict_cap_hits: crops whose combined replies gave no
        # verdict (either kind above) on every allowed attempt; written
        # verify_rejected / verifier_no_verdict for human review.
        'combined_no_verdict_cap_hits': 0,
        # combined_no_region_visible: the VLM confirmed no region is
        # visible at all. Terminal write.
        'combined_no_region_visible': 0,
    }

    # A no-verdict reply (see no_verdict.py) is retried at most this many
    # times per item and stage; transport failures are never counted.
    no_verdict_cap = max_no_verdict_attempts()
    visible_no_verdict = NoVerdictCounter(no_verdict_cap)
    combined_no_verdict = NoVerdictCounter(no_verdict_cap)

    crop_gate = CropGate()
    ctx = PipelineContext(
        args=args,
        stop_event=stop_event,
        started_at=started_at,
        region_embed_engine=region_embed_engine,
        project_registry=project_registry,
        fairness_scheduler=fairness_scheduler,
        runtime_holder=runtime_holder,
        in_q=in_q,
        vlm_visible_q=vlm_visible_q,
        sam_q=sam_q,
        combined_q=combined_q,
        out_q=out_q,
        in_flight=in_flight,
        in_flight_owner=in_flight_owner,
        in_flight_lock=in_flight_lock,
        released_at=released_at,
        metrics=metrics,
        no_verdict_cap=no_verdict_cap,
        visible_no_verdict=visible_no_verdict,
        combined_no_verdict=combined_no_verdict,
        crop_gate=crop_gate,
        vlm_outage=VlmOutage(first_s=args.poll_interval),
    )

    logger.info(
        'region_worker_start_streaming',
        frame_engine=args.frame_engine,
        segmenter_url=args.segmenter_url,
        batch_size=args.batch_size,
        concurrency=args.concurrency,
        continuous=args.continuous,
        max_iterations=args.max_iterations,
        max_no_verdict_attempts=no_verdict_cap,
    )

    pipeline: list[asyncio.Task[Any]] = []

    _spawn = functools.partial(_spawn_into, pipeline)

    try:
        prod_task = _spawn(producer(ctx, _sync_project_runtime), name='producer')
        # Stage A.primary pool: primary-detector + pending_verification
        # routing only. Sized to keep the primary-detector frame engine
        # instances saturated; secondary-segmenter work has moved to
        # its own pool below.
        stage_a_tasks = [
            _spawn(stage_a_consumer(ctx, i), name=f'stage-a-{i}') for i in range(args.concurrency)
        ]
        # Stage A.vlm_visible pool: batched yes/no region-visibility
        # filter for primary-miss / secondary-shape crops. Sized
        # smaller than the combined pool because the visibility prompt
        # is cheap.
        stage_a_visible_tasks = [
            _spawn(stage_a_vlm_visible(ctx, i), name=f'stage-a-visible-{i}')
            for i in range(vlm_visible_concurrency)
        ]
        # Stage A.secondary pool: secondary-segmenter run on every crop
        # the visibility filter said could contain a region. Sized to
        # keep the secondary-segmenter deployment saturated.
        stage_a_sam_tasks = [
            _spawn(stage_a_sam_consumer(ctx, i), name=f'stage-a-sam-{i}')
            for i in range(args.concurrency)
        ]
        # Stage B pool: batched combined VLM call (COMBINED_CHUNK
        # crops per upstream call). vlm_concurrency x COMBINED_CHUNK
        # in-flight (16 x 6 = 96 by default). Each crop gets at most
        # ONE combined VLM round-trip here (plus at most ONE yes/no
        # call up in the visibility stage = ≤ 2 per crop total).
        stage_b_tasks = [
            _spawn(stage_b_combined(ctx, i), name=f'stage-b-{i}') for i in range(vlm_concurrency)
        ]
        writer_task = _spawn(writer(ctx), name='writer')
        metrics_task = asyncio.create_task(metrics_reporter(ctx))
        liveness_task = asyncio.create_task(
            liveness_loop(
                project_registry.active_projects,
                lambda: collections.Counter(
                    owner for cid, owner in in_flight_owner.items() if cid in in_flight
                ),
                stop_event,
            )
        )
        heartbeat_task = asyncio.create_task(
            heartbeat_loop(
                'detection_worker',
                lambda: {'producer': not prod_task.done(), 'writer': not writer_task.done()},
                stop_event,
                stall_fn=ctx.vlm_outage.reason,
            )
        )
        pipeline.extend((metrics_task, liveness_task, heartbeat_task))
        # Phase 4c: stand up an aiohttp /metrics endpoint inside the
        # worker process so Prometheus can scrape the stage-timing
        # histograms (the worker is not an HTTP server otherwise).
        # Port 4609 inside container, mapped 1:1 on the host so the
        # default prometheus scrape config can reach it.
        metrics_server_runner = await _start_metrics_http_server(
            port=int(os.environ.get('OP_REGION_WORKER_METRICS_PORT', '4609')),
        )
        logger.info(
            'region_worker_pipeline_ready',
            stage_a_detector_consumers=args.concurrency,
            stage_a_visible_consumers=vlm_visible_concurrency,
            stage_a_sam_consumers=args.concurrency,
            stage_b_consumers=vlm_concurrency,
            visible_chunk=VISIBLE_CHUNK,
            combined_chunk=COMBINED_CHUNK,
            in_q_max=in_q.maxsize,
            vlm_visible_q_max=vlm_visible_q.maxsize,
            sam_q_max=sam_q.maxsize,
            combined_q_max=combined_q.maxsize,
            out_q_max=out_q.maxsize,
        )

        # Wait for stop signal or producer-drained.
        await stop_event.wait()
        # Wait for producer to finish its current iteration.
        await prod_task
        # Drain Stage A.primary first: consumers push to either
        # combined_q or vlm_visible_q before exiting.
        for _ in range(args.concurrency):
            await in_q.put(None)
        log_drain_results('stage_a', await asyncio.gather(*stage_a_tasks, return_exceptions=True))
        # Drain Stage A.vlm_visible: pushes to sam_q or out_q.
        for _ in range(vlm_visible_concurrency):
            await vlm_visible_q.put(None)
        log_drain_results(
            'stage_a_visible', await asyncio.gather(*stage_a_visible_tasks, return_exceptions=True)
        )
        # Drain Stage A.secondary: pushes to combined_q or out_q.
        for _ in range(args.concurrency):
            await sam_q.put(None)
        log_drain_results(
            'stage_a_sam', await asyncio.gather(*stage_a_sam_tasks, return_exceptions=True)
        )
        # Drain Stage B: poison pills to combined_q, wait for consumers
        # to exit; they route their results to out_q.
        for _ in range(vlm_concurrency):
            await combined_q.put(None)
        log_drain_results('stage_b', await asyncio.gather(*stage_b_tasks, return_exceptions=True))
        # Now tell writer to flush + exit.
        await out_q.put(None)
        await writer_task
        # Stop the metrics + heartbeat tasks.
        metrics_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await metrics_task
        heartbeat_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await heartbeat_task
        liveness_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await liveness_task
        # Shut the /metrics HTTP server down cleanly.
        await aclose_logged(metrics_server_runner.cleanup, 'metrics_server', 'all')
    finally:
        # A cancelled run() ends with its stage tasks still alive; they would go on against the
        # clients closed below and their crash handler would take the process down.
        await _cancel_all(pipeline)
        # Close every project's own segmenter/VLM clients (B1: no
        # single process-wide pair to close anymore).
        for _slug, _rt in runtime_holder.current.items():
            await aclose_logged(_rt.segmenter.aclose, 'segmenter', _slug)
            if _rt.vlm is not None:
                await aclose_logged(_rt.vlm.aclose, 'vlm', _slug)
        await pool.close()
        if AppResources.frame_engine_pool is not None:
            await AppResources.frame_engine_pool.close()
        AppResources.async_model_pool = None
        AppResources.frame_engine_pool = None

    elapsed_total = time.monotonic() - started_at
    logger.info(
        'region_worker_done',
        processed=metrics['total_processed'],
        written=metrics['total_written'],
        elapsed_s=round(elapsed_total, 2),
        avg_cps=round(metrics['total_processed'] / max(elapsed_total, 1e-6), 2),
    )
    return 0
