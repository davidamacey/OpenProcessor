"""The ``open_vocab`` reprocess scope: run the project's ACTIVE prompt set on
stored photos (:func:`~src.services.curation.open_vocab_run.run_open_vocab_image`).

A dry run costs nothing but a count: photos selected, enabled targets, the
segmenter calls and minutes the pass will take, and the items a person decided that it will
leave alone (one count statement). A run that finds the segmenter down stops after
:data:`MAX_CONSECUTIVE_OUTAGES` photos in a row instead of timing out on every
remaining one; the photos it did not reach are counted, never marked done. Each photo's outcome is
its ``open_vocab`` entry of the analysis ledger (``done``, ``skipped`` with the reason ``gate``, or
``failed`` with the error); an outage writes nothing, so a queued (``pending``) photo stays queued.
"""

from __future__ import annotations

import asyncio
import math
from typing import TYPE_CHECKING

from sqlalchemy.exc import SQLAlchemyError

from src.config.project_context import current_project_id
from src.core.exceptions import EngineUnavailableError
from src.core.logging import get_logger
from src.db.queries.rerun_locks import count_locked_on_photos
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.session import async_session_factory, project_tx
from src.domain.open_vocab_status import OpenVocabStatus, ledger_state
from src.services.config_store import get_config_store
from src.services.config_store.open_vocab import active_open_vocab_set
from src.services.curation.dataset_import.limits import open_vocab_concurrency
from src.services.curation.open_vocab_gate import active_vlm_visible, load_tracker, save_tracker
from src.services.curation.open_vocab_run import (
    GateContext,
    SegmentImage,
    open_vocab_origin,
    run_open_vocab_image,
)
from src.services.curation.reprocess_models import ReprocessScopeResult
from src.services.curation.reprocess_targets import ReprocessTargetsError
from src.services.detection import segmenter_latency
from src.services.detection.segmenter_http import (
    SegmenterCallError,
    first_segmenter_url,
    segmenter_instances,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from src.db.repos.rerun_reads import StoredPhoto
    from src.services.curation.ingest import CurationIngestService
    from src.services.detection.open_vocab_set import OpenVocabSet

logger = get_logger(__name__)

MAX_CONSECUTIVE_OUTAGES = 3


async def current_active_set() -> tuple[OpenVocabSet, int | None] | None:
    """The activated set and revision (read fresh from the config store), or
    ``None`` when none is active."""
    store = get_config_store()
    await store.refresh()
    ov = active_open_vocab_set()
    ref = store.current.active_open_vocab
    if ov is None or not isinstance(ref, tuple):
        return None
    return ov, ref[1]


async def active_set_for_run() -> tuple[OpenVocabSet, int | None]:
    """:func:`current_active_set`, or :class:`ReprocessTargetsError` when none
    is active: a run never guesses or defaults a set."""
    found = await current_active_set()
    if found is None:
        raise ReprocessTargetsError('no open-vocabulary set is active; activate one first')
    return found


async def plan_open_vocab_scope(
    photos: Sequence[StoredPhoto], not_found: int
) -> ReprocessScopeResult:
    """The dry-run result of the scope (read-only)."""
    ov, _revision = await active_set_for_run()
    targets = len(ov.enabled_targets)
    url = first_segmenter_url()
    instances = await segmenter_instances(url) if url else None
    # One call per photo carries every target's prompt; a set with nothing enabled asks nothing.
    calls = len(photos) if targets else 0
    # Calls in flight are capped by the pass's image concurrency and by what the segmenter can run
    # at once.
    parallel = max(1, min(instances or 1, open_vocab_concurrency()))
    minutes = math.ceil(calls * segmenter_latency.seconds_per_call(targets) / parallel / 60)
    locked = 0
    if photos:
        async with async_session_factory()() as session, project_tx(session, current_project_id()):
            locked = await count_locked_on_photos(session, [p.photo_key for p in photos])
    return ReprocessScopeResult(
        scope='open_vocab',
        selected=len(photos),
        not_found=not_found,
        locked_skipped=locked,
        detail={
            'enabled_targets': targets,
            'estimated_calls': calls,
            'segmenter_instances': instances or 1,
            'segmenter_reachable': int(instances is not None),
            'estimated_minutes': minutes,
        },
    )


class OpenVocabPass:
    """One run of the scope over many images; accumulates into ``result``."""

    def __init__(
        self,
        ov: OpenVocabSet,
        revision: int | None,
        segment: SegmentImage,
        result: ReprocessScopeResult,
        gate: GateContext,
    ) -> None:
        self.ov, self.revision, self.segment, self.result = ov, revision, segment, result
        self.gate = gate
        self._outages = 0

    @classmethod
    async def start(
        cls,
        ov: OpenVocabSet,
        revision: int | None,
        segment: SegmentImage,
        result: ReprocessScopeResult,
    ) -> OpenVocabPass:
        """A pass with the gate inputs the set asks for: the vision model when
        ``tier2_vlm_precheck`` is on (without one, tier 2 does not run and
        ``detail.vlm_precheck_unavailable`` says so), and the persisted hit-rate
        windows when ``tier3_hit_rate`` is on."""
        gate = GateContext()
        if ov.gating.tier2_vlm_precheck:
            gate.vlm_visible = await active_vlm_visible()
            if gate.vlm_visible is None:
                result.detail['vlm_precheck_unavailable'] = 1
        if ov.gating.tier3_hit_rate.enabled:
            gate.tracker = await load_tracker()
        return cls(ov, revision, segment, result, gate)

    async def finish(self) -> None:
        """Persist what the pass learned (tier-3 windows)."""
        if self.gate.tracker is not None:
            await save_tracker(self.gate.tracker)

    @property
    def tripped(self) -> bool:
        return self._outages >= MAX_CONSECUTIVE_OUTAGES

    def _add(self, key: str, value: int) -> None:
        self.result.add_count(key, value)

    def skip(self) -> None:
        self._add('not_attempted_segmenter_down', 1)

    async def _stamp(self, photo: StoredPhoto, status: OpenVocabStatus, error: str = '') -> None:
        """Record the photo's state in the analysis ledger. Bookkeeping: a refused write is logged and
        never fails a photo whose items are already written."""
        state, reason = ledger_state(status)
        origin = open_vocab_origin(self.ov, self.revision)
        try:
            async with (
                async_session_factory()() as session,
                project_tx(session, current_project_id()),
            ):
                analyser = await get_or_create_analyser(
                    session,
                    kind='open_vocab',
                    name=origin.set_name,
                    version=origin.revision,
                    params=origin.params,
                )
                await record_ledger(
                    session,
                    current_project_id(),
                    [LedgerEntry(photo.photo_key, 'open_vocab', analyser, state, error or reason)],
                )
        except SQLAlchemyError as exc:
            logger.warning(
                'open_vocab_status_stamp_failed',
                image_id=photo.image_id,
                status=status,
                error=str(exc),
            )

    async def run_image(self, service: CurationIngestService, photo: StoredPhoto) -> None:
        """Run one photo and record its ledger state: ``done`` on success (``skipped_gate`` when the
        gate spent no call at all), ``failed`` when the photo itself could not be processed. A
        segmenter outage records nothing: the photo stays as it was (``pending`` when ingest queued
        it) so a later run picks it up."""
        try:
            out = await run_open_vocab_image(
                service,
                photo,
                self.ov,
                revision=self.revision,
                segment=self.segment,
                gate=self.gate,
            )
        except SegmenterCallError as exc:
            self._outages += 1
            logger.warning(
                'open_vocab_segmenter_unavailable', image_id=photo.image_id, error=str(exc)
            )
            self.result.failed += 1
            self._add('failed_segmenter_unavailable', 1)
            return
        except EngineUnavailableError:
            raise
        except Exception as exc:
            logger.warning(
                'open_vocab_image_failed', image_id=photo.image_id, error=str(exc), exc_info=True
            )
            self.result.failed += 1
            await self._stamp(photo, 'failed', str(exc)[:200])
            return
        self._outages = 0
        skipped = sum(out.skipped.values())
        await self._stamp(photo, 'skipped_gate' if skipped and not out.calls else 'done')
        self.result.queued += 1
        self.result.locked_skipped += out.locked_untouched
        for key, value in out.as_counts().items():
            if key != 'locked_untouched':
                self._add(key, value)

    async def run_images(
        self,
        service: CurationIngestService,
        photos: Sequence[StoredPhoto],
        *,
        should_cancel: Callable[[], bool] = lambda: False,
        on_image: Callable[[], None] | None = None,
    ) -> bool:
        """:meth:`run_image` over ``photos`` with up to
        :func:`~...limits.open_vocab_concurrency` images in flight, so the
        segmenter's instances are not idle while one image waits on another.
        ``on_image`` fires after each image (done, skipped or failed) for
        per-image progress. After a trip every remaining image is counted
        ``not_attempted_segmenter_down``; ``True`` when ``should_cancel`` stopped
        the run (the images it did not reach are neither counted nor stamped)."""
        slots = asyncio.Semaphore(open_vocab_concurrency())
        cancelled = False

        async def one(photo: StoredPhoto) -> None:
            nonlocal cancelled
            async with slots:
                if should_cancel():
                    cancelled = True
                    return
                if self.tripped:
                    self.skip()
                else:
                    await self.run_image(service, photo)
            if on_image is not None:
                on_image()

        async with asyncio.TaskGroup() as group:
            for photo in photos:
                group.create_task(one(photo))
        return cancelled


__all__ = [
    'MAX_CONSECUTIVE_OUTAGES',
    'OpenVocabPass',
    'active_set_for_run',
    'current_active_set',
    'plan_open_vocab_scope',
]
