"""The bulk-ingest runner: claim files, send them through the ingest route, settle the rows.

It runs inside the ``bulk_ingest_run`` job (``src/tasks/jobs_c.py``). The source's queue
(``ingest_source_files``) is the ledger: a file is ``claimed`` when a batch of it is in flight,
``done`` once the pipeline stored it, ``failed`` when it did not. A resume claims what is left,
so nothing stored is read again.

The runner is the orchestrator, not the pipeline. Each batch of paths goes to the API's own
``POST /ingest/batch`` over loopback (:class:`HttpBatchSender`): that route is the ingest
pipeline's one stable seam, so every data-path improvement behind it reaches bulk ingest
unchanged, and the batches spread over all ``api`` worker processes instead of the one process
this job runs in.

    claim 500 files (SKIP LOCKED) -> batches of ``batch_size`` paths, ``concurrency`` deep
      -> ``concurrency`` workers, each one batch in flight at a time
      -> rows settled, counters, progress and checkpoint

An engine that refuses the server's sign-in ends the run at once as ``engine_credentials_refused``: the files
of the batches in flight are handed back ``pending``, with no attempt and no transient failure counted.

The runner holds paths, never image bytes, so its memory does not grow with the source or the
images. Re-running is idempotent: ``ingest_batch`` dedups by content hash.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from src.core.logging import get_logger
from src.domain.job_failure import EngineCredentialsRefusedError
from src.domain.job_perf import RESULT_KEY, JobPerfSummary
from src.services.curation.bulk_ingest.limits import (
    CLAIM_BATCH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONCURRENCY,
    MAX_CONSECUTIVE_FAILED_BATCHES,
    METRICS_SAMPLE_INTERVAL_S,
    PROGRESS_WRITE_INTERVAL_S,
    RATE_WINDOW_S,
    RETRY_WAIT_SLICE_S,
)
from src.services.curation.bulk_ingest.sender import (
    BatchBusyError,
    BatchRequestError,
    BatchSignInRefusedError,
)
from src.services.curation.ingest_models import ERROR_KIND_BUSY, TRANSIENT_ERROR_KINDS


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from src.services.curation.bulk_ingest.sender import BatchSender


logger = get_logger(__name__)

ERROR_KIND_BATCH = 'batch_error'
STAGE_INGEST = 'ingest'
# The stage the job reports (and the key under ``stage_s`` that adds up the seconds) while the run
# waits for files whose transient failure told them to retry later.
STAGE_RETRY_WAIT = 'retry_wait'
WAIT_SLEEP = asyncio.sleep
# Totals taken from the batch answer's summary (``ingested`` and ``duplicates`` come from its results).
SUMMARY_KEYS = (
    'crops_indexed',
    'n_embedded',
    'n_not_embedded',
    'n_embed_failed',
    'indexed_global',
    'indexed_vehicles',
    'indexed_people',
    'indexed_faces',
    'indexed_ocr',
    'near_duplicates',
)
COUNTER_KEYS = ('ingested', 'duplicates', *SUMMARY_KEYS)


def _add_own_photos(delta: dict[str, Any], photos: Sequence[OwnPhoto]) -> None:
    """Add the crops of the photos this run stored and the route did not count again (its summary
    counts them for ``success`` only). ``indexed_*`` and ``near_duplicates`` are the route's own and
    stay as it answered: nothing in the store says which batch produced them."""
    for photo in photos:
        delta['crops_indexed'] += photo.n_items
        delta['n_embedded'] += photo.n_embedded
        delta['n_not_embedded'] += photo.n_items - photo.n_embedded
        delta['n_embed_failed'] += photo.n_embed_failed
        routes = delta['decode_routes']
        routes[photo.decode_route] = routes.get(photo.decode_route, 0) + 1


def ended_with_errors(result: Mapping[str, Any]) -> bool:
    """Whether a finished run is ``completed_with_errors``: a file failed, an entry could not be
    queued, or the counts do not add up (``processed`` is not ``ingested + duplicates + failed``),
    so a person reading the totals must not take them for a clean import."""
    return bool(result['failed'] or result['unreadable'] or result['unaccounted'])


@dataclass(frozen=True)
class BulkOptions:
    source_tag: str = 'bulk_ingest'
    batch_size: int = DEFAULT_BATCH_SIZE
    concurrency: int = DEFAULT_CONCURRENCY
    stages: Mapping[str, bool] = field(default_factory=dict)
    """The stages the run skips, sent with every batch."""

    def to_dict(self) -> dict[str, Any]:
        return {
            'source_tag': self.source_tag,
            'batch_size': self.batch_size,
            'concurrency': self.concurrency,
            'stages': dict(self.stages),
        }


class BulkRunAbortedError(RuntimeError):
    """The run gave up: the source could not be read, or batch after batch failed entirely."""


@dataclass(frozen=True)
class ClaimedPath:
    file_key: str
    path: str
    stages: Mapping[str, bool] = field(default_factory=dict)
    """The stages this photo skips on top of the run's (a manifest entry's own set); a batch holds one set."""


def _by_stage_set(claimed: Sequence[ClaimedPath]) -> list[list[ClaimedPath]]:
    """``claimed`` in groups of one stage set each, in the order the sets first appear: a batch body never mixes sets."""
    groups: dict[tuple[tuple[str, bool], ...], list[ClaimedPath]] = {}
    for path in claimed:
        groups.setdefault(tuple(sorted(path.stages.items())), []).append(path)
    return list(groups.values())


@dataclass(frozen=True)
class RetryWait:
    """Files waiting after a transient failure: how many, and seconds until the first is due."""

    rows: int
    due_in_s: float


@dataclass(frozen=True)
class OwnPhoto:
    """What the store holds of a photo the run stored and no row has settled (the crops the route
    counted when it stored the photo, and that the answer to a resend does not repeat). Items with
    no vector are ``n_items - n_embedded``; ``n_embed_failed`` of them failed in the encoder."""

    n_items: int
    n_embedded: int
    n_embed_failed: int
    decode_route: str


class FileLedger(Protocol):
    """The queue rows of one source, as the runner needs them."""

    async def remaining(self) -> int:
        """Files a run would still send: pending, plus failed ones with attempts left."""
        ...

    async def claim(self, limit: int) -> list[ClaimedPath]: ...

    async def settle(
        self,
        done: Sequence[tuple[str, str | None]],
        failed: Sequence[tuple[str, str, str]],
        retry_after_s: float | None = None,
        delta: Mapping[str, Any] | None = None,
    ) -> Sequence[str]:
        """``(file_key, image_id)`` rows done; ``(file_key, error, error_kind)`` rows failed.
        A transient kind keeps the file's attempts and makes it wait (at least ``retry_after_s``
        when the API said so) until it has failed that way too often; any other kind counts an
        attempt. Returns the keys of the files that gave up on that count: they are failed for
        good and wait no more. ``delta``, what these rows add to the run's totals (a count per key,
        ``decode_routes`` a count per route), is added to the stored cursor in the same transaction,
        so a resumed run starts from the totals of exactly the rows that are settled. It is a delta
        and never a snapshot: settlements that overlap each add their own and none overwrites
        another's."""
        ...

    async def stored_unsettled(
        self, image_ids: Sequence[str], run_tag: str
    ) -> Mapping[str, OwnPhoto]:
        """Of ``image_ids``, the photos run ``run_tag`` stored whose file no row has settled, each
        with what the store holds of it: a run that died after the store and before the settlement,
        or a batch sent again after the route failed part-way. The answer to a file sent again is
        ``duplicate``, and the file is the run's own ingest with the crops it stored."""
        ...

    async def waiting(self) -> RetryWait | None:
        """The files of this source waiting for their retry time, or ``None``."""
        ...

    async def release(self) -> None:
        """Hand back the files this run claimed and did not settle."""
        ...


class Reporter(Protocol):
    """What the runner needs of its job: the stop signal and progress. The resume cursor goes
    through the ledger, in the transaction of the rows it counts."""

    def cancelled(self) -> bool: ...

    async def progress(
        self,
        done: int,
        total: int | None = None,
        stage: str | None = None,
        counters: Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> None: ...


class BulkIngestRun:
    def __init__(
        self,
        *,
        sender: BatchSender,
        ledger: FileLedger,
        reporter: Reporter,
        options: BulkOptions,
        run_id: str,
        prior: Mapping[str, Any] | None = None,
        servers: Sequence[str] = (),
        unreadable: int = 0,
        unreadable_samples: Sequence[str] = (),
    ) -> None:
        self.sender = sender
        self.ledger = ledger
        self.reporter = reporter
        self.options = options
        self.run_id = run_id
        self.servers = list(servers)
        self.discovered = 0
        self.discovery_complete = False
        # Entries discovery could not queue (see ScanResult); reported, never silently dropped.
        self.unreadable = unreadable
        self.unreadable_samples = list(unreadable_samples)
        # Files whose latest outcome is a failure that is not a wait: a file that failed and was
        # stored by a later pass leaves it, so the run's ``failed`` is what is still failed.
        self._failed_keys: set[str] = set()
        self.request_s = 0.0
        self.in_flight = 0
        # Totals continue from the earlier attempts of a resumed run (the checkpoint).
        self.totals = {key: int((prior or {}).get(key) or 0) for key in COUNTER_KEYS}
        self.decode_routes: dict[str, int] = {
            route: int(n) for route, n in ((prior or {}).get('decode_routes') or {}).items()
        }
        # Files the earlier attempts of this run settled as done (the totals are settled with the
        # rows, so this is exact): the run's discovered and processed count them.
        self._carried = self.totals['ingested'] + self.totals['duplicates']
        self._attempt_done = 0
        # Photos already counted as this run's own ingest (a second file with the same content is a
        # duplicate, as in a run never interrupted).
        self._counted_holders: set[str] = set()
        self._consecutive_failed_batches = 0
        self._abort: str | None = None
        # The route's sentence once it has answered that an engine refuses this server.
        self._refused: str | None = None
        self._stage = STAGE_INGEST
        self._waiting: RetryWait | None = None
        self._retry_wait_s = 0.0
        self._started = time.monotonic()
        self._last_flush = 0.0
        self._window: deque[tuple[float, int]] = deque()
        self._stage_base: dict[str, float] = {}
        self._stage_delta: dict[str, float] = {}
        self._stage_unavailable = False
        self._last_stage_sample = 0.0

    # ------------------------------------------------------------------ control

    def _stopping(self) -> bool:
        return self._abort is not None or self._refused is not None or self.reporter.cancelled()

    # ----------------------------------------------------------------- progress

    @property
    def failed(self) -> int:
        return len(self._failed_keys)

    @property
    def _handled(self) -> int:
        """Files this attempt has taken to an end; the rates are this attempt's."""
        return self._attempt_done + self.failed

    @property
    def processed(self) -> int:
        return self._carried + self._handled

    def _rates(self, now: float) -> tuple[float, float | None]:
        elapsed = max(now - self._started, 1e-6)
        overall = self._handled / elapsed
        while self._window and now - self._window[0][0] > RATE_WINDOW_S:
            self._window.popleft()
        recent: float | None = None
        if len(self._window) >= 2:
            span = self._window[-1][0] - self._window[0][0]
            if span > 0:
                recent = (self._window[-1][1] - self._window[0][1]) / span
        return overall, recent

    def counters(self, now: float) -> dict[str, Any]:
        overall, recent = self._rates(now)
        rate = recent or overall
        remaining = self.discovered - self.processed
        return {
            'discovered': self.discovered,
            'discovery_complete': self.discovery_complete,
            'failed': self.failed,
            'unreadable': self.unreadable,
            'unreadable_samples': self.unreadable_samples,
            **self.totals,
            'decode_routes': dict(self.decode_routes),
            'in_flight': self.in_flight,
            # Files waiting for their retry time after a transient failure; they use no attempt.
            'waiting': self._waiting.rows if self._waiting else 0,
            'images_per_s': round(overall, 3),
            'images_per_s_recent': round(recent, 3) if recent is not None else None,
            'eta_s': round(remaining / rate, 1)
            if self.discovery_complete and rate and remaining > 0
            else None,
            'elapsed_s': round(now - self._started, 1),
            'stage_s_unavailable': self._stage_unavailable,
            'stage_s': {
                **self._stage_delta,
                'batch_requests': round(self.request_s, 3),
                STAGE_RETRY_WAIT: round(self._retry_wait_s, 3),
            },
        }

    async def _sample_stages(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_stage_sample < METRICS_SAMPLE_INTERVAL_S:
            return
        self._last_stage_sample = now
        totals = await self.sender.stage_seconds()
        self._stage_unavailable = totals is None
        if totals is None:
            return
        if not self._stage_base:
            self._stage_base = totals
            return
        self._stage_delta = {
            stage: round(total - self._stage_base.get(stage, 0.0), 3)
            for stage, total in totals.items()
            if total > self._stage_base.get(stage, 0.0)
        }

    async def _flush(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_flush < PROGRESS_WRITE_INTERVAL_S:
            return
        self._last_flush = now
        # a file settled as a transient failure waits from that moment, not only once the drain
        # ends: ``failed`` leaves it out, so ``waiting`` must say where it is
        self._waiting = await self.ledger.waiting()
        self._window.append((now, self._handled))
        await self._sample_stages(force=force)
        await self.reporter.progress(
            self.processed, self.discovered, self._stage, self.counters(now), force=force
        )

    # ----------------------------------------------------------------- producer

    async def _produce(self, queue: asyncio.Queue[list[ClaimedPath] | None]) -> None:
        size = self.options.batch_size
        while not self._stopping():
            claimed = await self.ledger.claim(CLAIM_BATCH)
            if not claimed:
                self.discovery_complete = True
                return
            for group in _by_stage_set(claimed):
                for start in range(0, len(group), size):
                    await queue.put(group[start : start + size])
            await self._flush()

    # ------------------------------------------------------------------ workers

    async def _work(self, queue: asyncio.Queue[list[ClaimedPath] | None]) -> None:
        while True:
            batch = await queue.get()
            if batch is None:
                return
            if self._stopping():
                continue  # the producer's release hands these back
            self.in_flight += len(batch)
            try:
                await self._process(batch)
            except Exception as exc:  # one bad batch never stops the run
                logger.error(
                    'bulk_ingest_batch_crashed', error=str(exc), n=len(batch), exc_info=True
                )
                await self._record_failures(batch, str(exc), ERROR_KIND_BATCH)
            finally:
                self.in_flight -= len(batch)
            await self._flush()

    async def _record_failures(
        self,
        batch: Sequence[ClaimedPath],
        error: str,
        error_kind: str,
        retry_after_s: float | None = None,
    ) -> None:
        self._note_failed([c.file_key for c in batch], error_kind)
        gave_up = await self.ledger.settle(
            [], [(c.file_key, error[:300], error_kind) for c in batch], retry_after_s
        )
        self._failed_keys.update(gave_up)

    def _note_failed(self, keys: Sequence[str], error_kind: str) -> None:
        """A transient failure is a wait (reported as ``waiting``), not a failure of the run."""
        if error_kind not in TRANSIENT_ERROR_KINDS:
            self._failed_keys.update(keys)

    async def _process(self, batch: list[ClaimedPath]) -> None:
        started = time.perf_counter()
        by_path: dict[str, list[ClaimedPath]] = {}
        for claimed in batch:
            by_path.setdefault(claimed.path, []).append(claimed)
        try:
            body = await self.sender.post_batch(
                list(by_path),
                source=self.options.source_tag,
                run_id=self.run_id,
                stages=batch[0].stages,
            )
        except BatchSignInRefusedError as exc:
            self._refused = str(exc)  # the run stops; release() hands these files back
            return
        except BatchRequestError as exc:
            logger.error('bulk_ingest_batch_failed', error=str(exc), n=len(batch))
            if isinstance(exc, BatchBusyError):
                # the sender's retries ran out and nothing was processed: no fault of the files
                await self._record_failures(batch, str(exc), ERROR_KIND_BUSY, exc.retry_after)
            else:
                await self._record_failures(batch, str(exc), ERROR_KIND_BATCH)
            self._note_batch(all_failed=True, reason=str(exc))
            return
        finally:
            self.request_s += time.perf_counter() - started

        done: list[tuple[str, str | None]] = []
        failed: list[tuple[str, str, str]] = []
        ingested = duplicates = 0
        own_photos: list[OwnPhoto] = []
        holders = await self._unsettled_holders(body.get('results', []))
        for res in body.get('results', []):
            claimed_rows = by_path.pop(res.get('image_path'), [])
            if res.get('status') in ('success', 'duplicate'):
                own = (
                    self._take_holder(res.get('image_id'), holders)
                    if res.get('status') == 'duplicate'
                    else None
                )
                # one count per queue row the answer settles, so the counts add up to the rows
                if res.get('status') == 'success' or own is not None:
                    ingested += len(claimed_rows)
                else:
                    duplicates += len(claimed_rows)
                if own is not None:
                    own_photos.append(own)
                done.extend((c.file_key, res.get('image_id')) for c in claimed_rows)
            else:
                failed.extend(
                    (c.file_key, res.get('error') or 'ingest failed', res.get('error_kind') or '')
                    for c in claimed_rows
                )
        # a result the route never returned is a failure, not a success
        failed.extend(
            (c.file_key, 'no result returned', ERROR_KIND_BATCH)
            for rows in by_path.values()
            for c in rows
        )
        summary = body.get('summary', {})
        delta: dict[str, Any] = {key: int(summary.get(key, 0)) for key in SUMMARY_KEYS}
        delta['ingested'] = ingested
        delta['duplicates'] = duplicates
        delta['decode_routes'] = {
            route: int(n) for route, n in (summary.get('decode_routes') or {}).items()
        }
        _add_own_photos(delta, own_photos)
        # the totals move only once the rows they count are settled, in one transaction; the ledger
        # adds the delta to its stored cursor, so batches that settle at once lose no count
        gave_up = await self.ledger.settle(done, failed, delta=delta)
        self._add_to_totals(delta)
        self._attempt_done += len(done)
        self._failed_keys.difference_update(key for key, _ in done)
        for key, _, kind in failed:
            self._note_failed([key], kind)
        self._failed_keys.update(gave_up)  # waiting no more: failed for good
        first_error = next(
            (r.get('error') for r in body.get('results', []) if r.get('error')), None
        )
        self._note_batch(all_failed=not done, reason=first_error)

    def _add_to_totals(self, delta: Mapping[str, Any]) -> None:
        """Add one settled batch to the run's totals. No await between the read and the write, so
        batches that settled at once each count."""
        for key in COUNTER_KEYS:
            self.totals[key] += delta[key]
        for route, n in delta['decode_routes'].items():
            self.decode_routes[route] = self.decode_routes.get(route, 0) + n

    async def _unsettled_holders(
        self, results: Sequence[Mapping[str, Any]]
    ) -> Mapping[str, OwnPhoto]:
        """The photos among the batch's ``duplicate`` answers that this run stored and no row has
        settled: an earlier attempt died after the store, or a batch was sent again after the route
        failed part-way. The file sent again for one is counted as the run's ingest, not as a
        duplicate. Ids are in the wire form of the batch answer, on both sides."""
        ids = list(
            dict.fromkeys(
                r['image_id']
                for r in results
                if r.get('status') == 'duplicate' and r.get('image_id')
            )
        )
        return await self.ledger.stored_unsettled(ids, self.run_id) if ids else {}

    def _take_holder(
        self, image_id: str | None, holders: Mapping[str, OwnPhoto]
    ) -> OwnPhoto | None:
        """The photo once: the first file that answers for a photo the run stored is its ingest; a
        second file with the same content is a duplicate, as in a run never interrupted."""
        if image_id is None or image_id not in holders or image_id in self._counted_holders:
            return None
        self._counted_holders.add(image_id)
        return holders[image_id]

    def _note_batch(self, *, all_failed: bool, reason: str | None) -> None:
        if not all_failed:
            self._consecutive_failed_batches = 0
            return
        self._consecutive_failed_batches += 1
        if self._consecutive_failed_batches >= MAX_CONSECUTIVE_FAILED_BATCHES:
            self._abort = (
                f'{self._consecutive_failed_batches} batches in a row failed entirely'
                f' (last error: {reason})'
            )[:300]

    # ---------------------------------------------------------------------- run

    async def _drain(self) -> None:
        """Claim and send until the ledger has nothing claimable left (waiting rows are not)."""
        queue: asyncio.Queue[list[ClaimedPath] | None] = asyncio.Queue(
            maxsize=self.options.concurrency
        )
        async with asyncio.TaskGroup() as group:
            for _ in range(self.options.concurrency):
                group.create_task(self._work(queue))
            await self._produce(queue)
            for _ in range(self.options.concurrency):
                await queue.put(None)

    async def _wait_for_retries(self) -> bool:
        """Wait for the files that failed transiently; ``False`` when none waits or the run is
        stopping. The wait is in slices (a cancel is seen within one) and lasts at least one, so a
        row that is due but locked by someone else cannot make the run spin. The run reports the
        stage and the seconds, so a wait is visible and not a stall."""
        if self._stopping():
            return False
        self._waiting = await self.ledger.waiting()
        if self._waiting is None:
            return False
        self._stage = STAGE_RETRY_WAIT
        await self._flush(force=True)
        left = max(self._waiting.due_in_s, RETRY_WAIT_SLICE_S)
        while left > 0 and not self._stopping():
            step = min(left, RETRY_WAIT_SLICE_S)
            await WAIT_SLEEP(step)
            left -= step
            self._retry_wait_s += step
            await self._flush()
        self._stage = STAGE_INGEST
        self._waiting = None
        return not self._stopping()

    async def run(self) -> dict[str, Any]:
        """Drain the queue and return the job's result. Files that fail transiently are waited
        for and sent again; the run ends when none waits. Raises :class:`BulkRunAbortedError`
        when the run gave up (5 batches in a row failed entirely: the files stay ``failed``, none
        is dead); a stop request ends it early with the counts so far. Raises
        :class:`~src.domain.job_failure.EngineCredentialsRefusedError` when an engine refuses the server."""
        self.discovered = await self.ledger.remaining() + self._carried
        await self._sample_stages(force=True)
        await self.reporter.progress(
            self.processed, self.discovered, self._stage, self.counters(time.monotonic())
        )
        try:
            while True:
                await self._drain()
                if not await self._wait_for_retries():
                    break
        finally:
            await self.ledger.release()
        self._waiting = None
        await self._flush(force=True)
        if self._refused:
            raise EngineCredentialsRefusedError(self._refused)
        if self._abort:
            raise BulkRunAbortedError(self._abort)
        return self._result()

    def _result(self) -> dict[str, Any]:
        now = time.monotonic()
        wall = round(now - self._started, 3)
        images = self.totals['ingested'] + self.totals['duplicates']
        unaccounted = self.processed - images - self.failed
        if unaccounted:
            logger.error(
                'bulk_ingest_counts_do_not_add_up',
                run=self.run_id,
                processed=self.processed,
                ingested=self.totals['ingested'],
                duplicates=self.totals['duplicates'],
                failed=self.failed,
            )
        return {
            **self.counters(now),
            'processed': self.processed,
            # files processed that no count names: never non-zero unless a count was lost
            'unaccounted': unaccounted,
            'cancelled': self.reporter.cancelled(),
            RESULT_KEY: JobPerfSummary(
                images=images,
                wall_s=wall,
                images_per_s=round(images / wall, 3) if wall else 0.0,
                decode_routes=dict(self.decode_routes),
                stage_seconds={k: float(v) for k, v in self._stage_delta.items()},
                pe_calls_per_image=0.0,
                servers=self.servers,
            ).model_dump(),
        }
