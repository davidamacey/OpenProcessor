#!/usr/bin/env python3
"""Async VLM labeling worker — overlaps the VLM (GPU 2) with ingest (GPU 0).

Background loop that polls the record for crops that need the VLM's vision
verdict and dispatches them to /curation/vlm/label_batch in parallel with
ongoing image ingestion. This unsticks the pipeline at HDD scale where
the previous "ingest everything → then VLM" sequence wasted 50%+ of
elapsed time waiting for one GPU while the other was idle.

Selection matches ``pipeline_auto_label``'s skip logic. Idempotent
(a stored VLM opinion drops the crop from the next poll's statement),
auto-exits after ``--idle-stop-after`` empty polls, and is stoppable
with SIGINT/SIGTERM (finishes the in-flight batch first).

Usage
-----
    .venv/bin/python scripts/curation/vlm_worker.py
    .venv/bin/python scripts/curation/vlm_worker.py --batch-size 32 --concurrency 4
    .venv/bin/python scripts/curation/vlm_worker.py --until-empty   # one drain pass

Projects: each producer cycle discovers the active projects, skips
paused ones (``projects.paused_at``) and gives
each a fair share of the fetch, rotating which project goes first. A
project's crops are read from the record (bound to that project) and sent to its own
``{prefix}/projects/{slug}/vlm/label_batch``. ``--project SLUG``
restricts the worker to one project.

Or as the long-lived compose service (G-10: there is no
``make curation-vlm-worker`` target -- use one of these instead):
    docker compose --profile curation up -d curation-vlm-worker
    docker compose exec api-py python scripts/curation/vlm_worker.py --until-empty
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
import time
from typing import TYPE_CHECKING, Any

import httpx

from scripts.curation._project_worker_utils import curation_api_prefix, rotated, scoped_url
from scripts.curation._vlm_activity import (
    idle_backoff_s,
    project_has_item_classes,
    projects_with_active_vlm,
)
from scripts.curation.vlm_cli import parse_args
from scripts.curation.vlm_pending import SweepCursor, fetch_pending_ids
from scripts.curation.worker.crash import crash_on_unhandled_exception
from scripts.curation.worker.vlm_outage import VlmOutage
from src.config.project_context import bind_project
from src.core.logging import configure_logging_from_settings
from src.db.engine import run_with_engine
from src.services.accounts import service_keys
from src.services.curation.ops_metrics import start_worker_metrics_server
from src.services.curation.vlm_scope import ScopeCache
from src.services.curation.worker_liveness import heartbeat_loop
from src.services.jobs.gpu_pause import vlm_paused
from src.services.jobs.stream_claims import ProjectClaims
from src.services.projects.script_binding import (
    bind_script_actor,
    bind_script_project,
    script_project_registry,
)


if TYPE_CHECKING:
    import argparse

_TERMINAL = frozenset({'completed', 'completed_with_errors', 'failed', 'cancelled'})
_POLL_S = 1.0
_JOB_TIMEOUT_S = 300.0


async def label_batch(
    client: httpx.AsyncClient,
    *,
    api: str,
    api_prefix: str,
    slug: str,
    crop_ids: list[str],
) -> dict:
    """Queue one chunk with the scoped ``/vlm/label_batch`` and poll its job until it ends.

    Returns the job's result: ``{'no_classes': True}`` when the project has no classes yet,
    ``{'vlm_unreachable': True, 'message': ...}`` when the VLM endpoint did not answer (the
    caller backs off instead of logging a failure per chunk), else the counts. A job that
    failed or was cancelled, or one still running after the timeout, raises."""
    r = await client.post(
        scoped_url(api, api_prefix, slug, '/vlm/label_batch'),
        json={'crop_ids': crop_ids},
        timeout=_JOB_TIMEOUT_S,
    )
    r.raise_for_status()
    job_url = scoped_url(api, api_prefix, slug, f'/jobs/{r.json()["job_id"]}')
    deadline = time.monotonic() + _JOB_TIMEOUT_S
    while True:
        polled = await client.get(job_url, timeout=30.0)
        polled.raise_for_status()
        job = polled.json()
        if job['status'] in _TERMINAL:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(f'label_batch job {job["id"]} still {job["status"]} after timeout')
        await asyncio.sleep(_POLL_S)
    if job['status'] in ('failed', 'cancelled'):
        raise RuntimeError(f'label_batch job {job["status"]}: {job.get("error_message") or ""}')
    result: dict = job.get('result') or {}
    return result


def _is_job_busy(exc: httpx.HTTPError) -> bool:
    """The 409 ``job_busy`` of ``label_batch``: the project's one label job is already active."""
    if not isinstance(exc, httpx.HTTPStatusError) or exc.response.status_code != 409:
        return False
    try:
        return bool(exc.response.json()['detail']['error'] == 'job_busy')
    except (ValueError, KeyError, TypeError):
        return False


class _StreamWorker:
    """The state one ``run`` shares between its producer, consumers and reporters."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.api_prefix = curation_api_prefix()
        self.registry = script_project_registry()
        # The projects this replica serves: its fair share of the live replicas (02b section 5).
        self.claims = ProjectClaims('vlm')
        self.scope_cache = ScopeCache()
        self.rotation = 0
        self.stop_event = asyncio.Event()
        self.started_at = time.monotonic()
        self.metrics = {
            'total_processed': 0,
            'total_updated': 0,
            'total_chunks': 0,
            'consecutive_empty_polls': 0,
        }
        # Crop ids currently being processed by a consumer (or queued for
        # a consumer). The producer passes these to its next fetch so we
        # don't double-dispatch. Removed by the consumer once its chunk is
        # released: a committed write is read by the next poll.
        # Keyed by (project slug, crop id): the same image in two projects has
        # the same crop id.
        self.in_flight: set[tuple[str, str]] = set()
        self.in_flight_lock = asyncio.Lock()
        # Where each project's next poll starts (by slug): the work already read is not read again.
        self.cursors: dict[str, SweepCursor] = {}
        # The pause of each project whose batch got nowhere (the VLM endpoint or the API does
        # not answer, or the job fails, a refused key included): while it lasts the producer does
        # not fetch the project and the consumers release its chunks untouched; the first chunk
        # after it is the probe. Crops are never written as failed for an outage.
        self.outage = VlmOutage(first_s=args.poll_interval)
        # What each paused project's pause is about, for the line that says it is over.
        self.stalled_on: dict[str, str] = {}
        # A chunk was released because its project's label job was active: still pending.
        self.came_back = False
        # Slugs last seen without a class to label as, so the change is logged once.
        self.classless: set[str] = set()
        # Queue depth: small buffer between producer and consumers. Just
        # big enough to absorb one fetch latency. Larger doesn't help
        # — vLLM's max-num-seqs caps real throughput downstream.
        self.queue: asyncio.Queue[tuple[Any, list[str]] | None] = asyncio.Queue(
            maxsize=args.concurrency * 2
        )

    def _on_signal(self, *_: object) -> None:
        if not self.stop_event.is_set():
            print('[vlm-worker] stop requested — finishing in-flight chunks...')
            self.stop_event.set()

    async def _fetch_project(self, record: Any, n: int) -> list[str]:
        """This project's pending ids, read under its own binding; the ids in flight are not named."""
        async with self.in_flight_lock:
            exclude_ids = [cid for slug, cid in self.in_flight if slug == record.slug]
        with bind_project(record):
            ids = await fetch_pending_ids(
                slug=record.slug,
                scope_cache=self.scope_cache,
                batch_size=n,
                classifier_skip_conf=self.args.classifier_conf_skip,
                cursor=self.cursors.setdefault(record.slug, SweepCursor()),
                exclude_ids=exclude_ids,
            )
        # A chunk enqueued between the read of the in-flight set and the statement is still in it.
        async with self.in_flight_lock:
            return [cid for cid in ids if (record.slug, cid) not in self.in_flight]

    async def _enqueue_fresh(self, record: Any, fresh: list[str]) -> None:
        # Chunk + queue. Mark in-flight before queueing so a fast
        # consumer can't race a slow write.
        for i in range(0, len(fresh), self.args.vlm_batch_size):
            chunk = fresh[i : i + self.args.vlm_batch_size]
            async with self.in_flight_lock:
                self.in_flight.update((record.slug, cid) for cid in chunk)
            await self.queue.put((record, chunk))

    async def _fetch_cycle(self, projects: list[Any], share: int) -> bool:
        """Fetch and enqueue each project's pending ids; True when any came."""
        fetched_any = False
        for record in projects:
            try:
                fresh = await self._fetch_project(record, share)
            except Exception as exc:
                print(f'[vlm-worker] project={record.slug} fetch error: {exc}')
                continue
            if not fresh:
                continue
            fetched_any = True
            await self._enqueue_fresh(record, fresh)
        return fetched_any

    async def _idle_cycle(self, projects: list[Any], *, held_back: bool) -> bool:
        """An empty poll: stop the producer (True) once the idle limit is reached,
        otherwise sleep before the next poll. A poll is not empty while a project is paused or
        a chunk came back unlabelled: its items are still pending."""
        args = self.args
        if held_back:
            await asyncio.sleep(args.poll_interval)
            return False
        self.metrics['consecutive_empty_polls'] += 1
        if not args.continuous and (
            args.until_empty or self.metrics['consecutive_empty_polls'] >= args.idle_stop_after
        ):
            await self.queue.join()  # a chunk still out may come back
            if self.came_back:
                self.came_back = False
                return False
            # Drain: signal consumers to stop after the queue empties.
            print(
                f'[vlm-worker] producer idle '
                f'({self.metrics["consecutive_empty_polls"]} empty polls) — draining'
            )
            self.stop_event.set()
            return True
        await asyncio.sleep(
            args.poll_interval
            if projects
            else idle_backoff_s(args.poll_interval, self.metrics['consecutive_empty_polls'])
        )
        return False

    async def _labelable(self, projects: list[Any]) -> list[Any]:
        """The projects that have a class to label as. A project without one is not
        fetched, so its crops are never claimed in flight and cannot starve the rest."""
        labelable = []
        for record in projects:
            if await project_has_item_classes(record):
                if record.slug in self.classless:
                    self.classless.discard(record.slug)
                    print(f'[vlm-worker] project={record.slug} has classes now; labeling it')
                labelable.append(record)
            elif record.slug not in self.classless:
                self.classless.add(record.slug)
                print(
                    f'[vlm-worker] project={record.slug} has no classes yet; skipping it '
                    'until some exist'
                )
        return labelable

    def _enter_outage(self, slug: str, what: str, reason: str) -> None:
        """A chunk of ``slug`` got nowhere because of ``what``: pause that project, once for
        all consumers."""
        if self.outage.waiting(slug):
            return
        if reason != self.outage.last_reason(slug):
            print(f'[vlm-worker] project={slug} {reason}; backing off, crops stay pending')
        self.outage.failed(slug, reason)
        self.stalled_on[slug] = what

    def _leave_outage(self, slug: str) -> None:
        if (what := self.stalled_on.pop(slug, None)) is not None:
            print(f'[vlm-worker] project={slug} {what} recovered; resuming')
        self.outage.recovered(slug)

    async def _claimed(self, projects: list[Any]) -> list[Any]:
        """The projects this replica holds the claim for; one it gives up has no chunk in flight."""
        async with self.in_flight_lock:
            busy = {slug for slug, _ in self.in_flight}
        return await self.claims.select(projects, busy=busy)

    async def producer(self) -> None:
        """Continuously fetch eligible crops, project by project, and chunk
        them into the queue."""
        args = self.args
        while not self.stop_event.is_set():
            # Pause while a run holds cards or a model swap is in progress.
            if await vlm_paused():
                await asyncio.sleep(args.pause_poll_interval)
                continue
            # Backpressure: don't outpace the consumers.
            if self.queue.full():
                await asyncio.sleep(0.05)
                continue
            projects = await self._claimed(
                await projects_with_active_vlm(self.registry, args.project)
            )
            projects = rotated(projects, self.rotation)
            self.rotation += 1
            # In-flight ids are excluded server-side (must_not ids), so a
            # fetch only needs to refill the queue.
            fetch_n = min(args.vlm_batch_size * args.concurrency * 2, 9000)  # one statement's cap
            ready = [r for r in projects if not self.outage.waiting(r.slug)]
            labelable = await self._labelable(ready)
            share = max(1, fetch_n // max(1, len(labelable)))
            if not await self._fetch_cycle(labelable, share):
                if await self._idle_cycle(projects, held_back=len(ready) < len(projects)):
                    return
                continue
            self.metrics['consecutive_empty_polls'] = 0

    def _count_chunk(self, consumer_id: int, chunk: list[str], result: dict, t0: float) -> None:
        metrics = self.metrics
        metrics['no_classes_logged'] = 0
        metrics['total_processed'] += int(result.get('predicted', 0))
        metrics['total_updated'] += int(result.get('updated', 0))
        metrics['total_chunks'] += 1
        rate = len(chunk) / max(time.monotonic() - t0, 1e-6)
        # Throttle the per-chunk log to 1-in-10 to keep logs readable.
        if metrics['total_chunks'] % 10 == 0:
            elapsed_total = time.monotonic() - self.started_at
            rate_avg = metrics['total_processed'] / max(elapsed_total, 1e-6)
            print(
                f'[vlm-worker] chunk {metrics["total_chunks"]} '
                f'(consumer {consumer_id}): {len(chunk)} crops in '
                f'{time.monotonic() - t0:.1f}s ({rate:.1f} cps)  '
                f'session={metrics["total_processed"]} '
                f'avg={rate_avg:.1f} cps'
            )

    async def _label_chunk(
        self, consumer_id: int, client: httpx.AsyncClient, record: Any, chunk: list[str]
    ) -> None:
        t0 = time.monotonic()
        labelled = False
        slug = record.slug
        try:
            if self.outage.waiting(slug):
                return  # released untouched below; the producer's probe comes after the pause
            result = await label_batch(
                client,
                api=self.args.api,
                api_prefix=self.api_prefix,
                slug=record.slug,
                crop_ids=chunk,
            )
            if result.get('vlm_unreachable'):
                message = result.get('message') or 'no answer'
                self._enter_outage(slug, 'VLM endpoint', f'VLM endpoint unreachable: {message}')
                return
            self._leave_outage(slug)
            if result.get('no_classes'):
                if not self.metrics.get('no_classes_logged'):
                    print('[vlm-worker] project has no classes yet; idling until some exist')
                    self.metrics['no_classes_logged'] = 1
                await asyncio.sleep(self.args.poll_interval)
                return
            self._count_chunk(consumer_id, chunk, result, t0)
            labelled = True
        except httpx.HTTPError as exc:
            if _is_job_busy(exc):
                # One label job of a project runs at a time: another consumer's. Not a fault.
                self.came_back = True
                await asyncio.sleep(self.args.poll_interval)
                return
            print(f'[vlm-worker] consumer {consumer_id} HTTP error: {exc}')
            if isinstance(exc, httpx.TransportError):
                self._enter_outage(slug, 'API', f'curation API unreachable: {exc}')
            else:
                self._enter_outage(slug, 'API', f'curation API refused the batch: {exc}')
        except Exception as exc:
            # A failed job (its message names the endpoint and the provider's words when the
            # VLM refused the request) or one that never ended. The crops stay pending, so
            # without a pause they would be sent again at once, without end.
            print(f'[vlm-worker] consumer {consumer_id} error: {exc}')
            self._enter_outage(slug, 'labeling', str(exc))
        finally:
            async with self.in_flight_lock:
                for cid in chunk:
                    self.in_flight.discard((record.slug, cid))
            if not labelled and (cursor := self.cursors.get(record.slug)) is not None:
                cursor.rewind()  # a released chunk is behind the project's cursor: read the range again
            self.queue.task_done()

    async def consumer(self, consumer_id: int, client: httpx.AsyncClient) -> None:
        """Pull a chunk from the queue, call its project's label_batch, repeat."""
        while True:
            item = await self.queue.get()
            if item is None:  # poison pill = drain complete
                self.queue.task_done()
                return
            record, chunk = item
            await self._label_chunk(consumer_id, client, record, chunk)

    async def metrics_reporter(self) -> None:
        """Steady-state metrics every 30s — queue depth, in-flight, cps."""
        metrics = self.metrics
        last_processed = 0
        last_t = time.monotonic()
        while not self.stop_event.is_set():
            await asyncio.sleep(30.0)
            now = time.monotonic()
            window_processed = metrics['total_processed'] - last_processed
            window_cps = window_processed / max(now - last_t, 1e-6)
            async with self.in_flight_lock:
                in_flight_count = len(self.in_flight)
            print(
                f'[vlm-worker] metrics: queue={self.queue.qsize()}/{self.queue.maxsize} '
                f'in_flight={in_flight_count} '
                f'window_cps={window_cps:.1f} '
                f'session={metrics["total_processed"]} '
                f'chunks={metrics["total_chunks"]}'
            )
            last_processed = metrics['total_processed']
            last_t = now

    async def run(self) -> None:
        args = self.args
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, self._on_signal)
        print(
            f'[vlm-worker] streaming: api={args.api} '
            f'vlm_batch={args.vlm_batch_size} concurrency={args.concurrency} '
            f'queue_max={self.queue.maxsize} idle_stop_after={args.idle_stop_after}'
        )
        # the worker holds one key of its own (``vlm-worker``); with none it does not start
        async with httpx.AsyncClient(headers=service_keys.authorization_header()) as client:
            prod_task = asyncio.create_task(self.producer(), name='producer')
            prod_task.add_done_callback(crash_on_unhandled_exception)
            cons_tasks = [
                asyncio.create_task(self.consumer(i, client), name=f'consumer-{i}')
                for i in range(args.concurrency)
            ]
            for t in cons_tasks:
                t.add_done_callback(crash_on_unhandled_exception)
            metrics_task = asyncio.create_task(self.metrics_reporter())
            heartbeat_task = asyncio.create_task(
                heartbeat_loop(
                    'vlm_worker',
                    lambda: {
                        'producer': not prod_task.done(),
                        'consumers': any(not t.done() for t in cons_tasks),
                    },
                    self.stop_event,
                    stall_fn=self.outage.reason,
                )
            )

            # Wait for either signal-stop or producer-drain.
            await self.stop_event.wait()
            # Wait for producer to finish current iteration.
            await prod_task
            # Drain the queue: wait for consumers to finish what's already
            # queued, then send poison pills.
            await self.queue.join()
            for _ in range(args.concurrency):
                await self.queue.put(None)
            await asyncio.gather(*cons_tasks, return_exceptions=True)
            metrics_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await metrics_task
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat_task
        await self.claims.arelease_all()

        elapsed_total = time.monotonic() - self.started_at
        rate_total = self.metrics['total_processed'] / max(elapsed_total, 1e-6)
        print(
            f'[vlm-worker] done: processed={self.metrics["total_processed"]} '
            f'updated={self.metrics["total_updated"]} chunks={self.metrics["total_chunks"]} '
            f'elapsed={elapsed_total:.1f}s avg_rate={rate_total:.1f} cps'
        )


async def run(args: argparse.Namespace) -> int:
    """Streaming producer/consumer pipeline across every served project.

    Replaces the old burst pattern (fetch -> gather all -> repeat) with
    a continuous flow:

      Producer task: pulls chunks of ``vlm_batch_size`` crop_ids
        from the record and feeds an asyncio.Queue. Sleeps when the
        queue is full (backpressure) or when the record returns
        nothing. Tracks an ``in_flight`` set so it doesn't re-fetch
        crops the consumers haven't finished updating yet (the
        statement only excludes them after the API stores their opinion). Each cycle splits the fetch evenly
        over the active, unpaused projects, rotating the first one.

      Consumer tasks (N = ``--concurrency``): each pulls a chunk
        from the queue, calls that chunk's project's scoped
        ``label_batch``, and removes
        the crop_ids from ``in_flight``. They never wait on each other
        or on the producer — vLLM stays continuously fed.

    Result: vLLM's ``Running:`` count stays steady at ~max-num-seqs
    instead of bursting between 0 and 60.
    """
    await _StreamWorker(args).run()
    return 0


def main(argv: list[str] | None = None) -> int:
    from src.config.retired_env import reject_retired_env

    reject_retired_env()
    configure_logging_from_settings()
    args = parse_args(argv)
    # Compose starts the worker without --project and it reads the project registry first, which the
    # database refuses to an unbound process (actor_not_set).
    bind_script_actor('curation vlm worker')
    if args.project:
        # Fails fast on an unknown/unbindable slug.
        bind_script_project(args.project)
    start_worker_metrics_server(os.environ.get('OP_VLM_WORKER_METRICS_PORT', '4610'))
    try:
        return asyncio.run(run_with_engine(run(args), 'op-vlm-worker'))
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
