"""Requeue regions parked in a terminal failure status back to pending, on the record.

The region worker only picks up items whose ``item_region_results.status`` is pending (the poll of
``region_results.pending_region_statement``); once it writes a terminal failure
(``detection_failed``, ``verify_rejected``, ``no_region_box``, ``no_region_visible``) the item is
never retried. That is right until something upstream changes (a detector swap, a tightened verify
prompt), when the parked cohort deserves a second pass without a re-ingest.

This module is the ``region`` scope's engine, imported by :mod:`~src.services.curation.reprocess_region`
and the assist run's segment action. A requeue

* locks the items (rank 6), leaves out an item whose region set a person or an import validated, and
  an item whose status moved since the selection;
* puts the result row back to pending under a new ``region_stage`` analyser
  (:func:`~src.db.repos.rerun_writes.reset_region_results`; ``detected_at`` is never touched), and
  writes the photo's ledger entry as ``pending``;
* for a re-verify first turns the machine boxes a person did not reject back to ``proposed``, and
  leaves an item with none untouched;
* refolds the items. Box vectors stay until the region worker rewrites the boxes: they compare
  ``input_rev = region_revision`` in SQL, so a stale one is never served.

The worker's own write replaces the machine boxes and keeps a person's (``prepare_region_write``),
so a requeue never deletes a box.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.config import RegionStatus
from src.config.project_context import current_project_id
from src.config.region_state import NO_PROFILE_ANALYSER
from src.core.logging import get_logger
from src.db.repos.analysers import LedgerEntry, get_or_create_analyser, record_ledger
from src.db.repos.items import lock_items
from src.db.repos.rerun_reads import (
    NONE_BUCKET,
    RegionCohort,
    cohort_breakdown,
    cohort_keys_page,
    cohort_where,
    count_cohort,
    photos_of_items,
    region_state_of_items,
)
from src.db.repos.rerun_writes import repropose_rejected_boxes, reset_region_results
from src.db.session import async_session_factory, project_tx
from src.services.record.apply import apply
from src.services.record.context import fold_context


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter import FilterSql

logger = get_logger(__name__)

REQUEUEABLE_STATUSES: tuple[RegionStatus, ...] = (
    RegionStatus.DETECTION_FAILED,
    RegionStatus.VERIFY_REJECTED,
    RegionStatus.NO_REGION_BOX,
    RegionStatus.NO_REGION_VISIBLE,
)
REQUEUE_TARGETS: tuple[RegionStatus, ...] = (
    RegionStatus.PENDING_DETECTION,
    RegionStatus.PENDING_VERIFICATION,
)
PAGE_SIZE = 500
"""Items one requeue transaction takes (one lock round, one refold)."""
ANY_STATUS = object()
"""``expected`` of an explicit-id requeue: any current status."""


@dataclass(frozen=True)
class RequeueTotals:
    updated: int = 0
    skipped: int = 0
    """Items left as they were: a validated set, a status that moved since the selection, or a
    re-verify with no box to re-verify."""

    def __add__(self, other: RequeueTotals) -> RequeueTotals:
        return RequeueTotals(self.updated + other.updated, self.skipped + other.skipped)


def check_cohort(cohort: RegionCohort) -> None:
    allowed = (
        (*REQUEUEABLE_STATUSES, RegionStatus.DETECTED)
        if cohort.allow_detected
        else REQUEUEABLE_STATUSES
    )
    if cohort.status is not None and cohort.status not in allowed:
        raise ValueError(
            f'{cohort.status!s} is not requeueable; expected one of {[s.value for s in allowed]}'
        )
    if cohort.target not in REQUEUE_TARGETS:
        raise ValueError(f'{cohort.target!s} is not a pending status')


async def _requeue_analyser(session: AsyncSession, target: RegionStatus) -> int:
    """A new analyser row per requeue: the results it resets name it, so what the worker has not yet
    rewritten says it was queued by a re-run (and when)."""
    return await get_or_create_analyser(
        session,
        kind='region_stage',
        name=NO_PROFILE_ANALYSER,
        version='0',
        params={'requeue': target.value, 'at': datetime.now(UTC).isoformat()},
    )


async def _requeue_page(
    session: AsyncSession, project: Any, keys: Sequence[int], target: RegionStatus, expected: Any
) -> RequeueTotals:
    held = await lock_items(session, keys)
    state = await region_state_of_items(session, held)
    open_keys = [
        k for k in held if not state[k][1] and (expected is ANY_STATUS or state[k][0] == expected)
    ]
    if target is RegionStatus.PENDING_VERIFICATION:
        open_keys = await repropose_rejected_boxes(session, open_keys)
    if open_keys:
        analyser = await _requeue_analyser(session, target)
        await reset_region_results(session, project, open_keys, analyser, status=target)
        photos = await photos_of_items(session, open_keys)
        await record_ledger(
            session,
            project,
            [LedgerEntry(p.photo_key, 'region_stage', analyser, 'pending') for p in photos],
        )
        await apply(
            session,
            project,
            item_keys=open_keys,
            context=await fold_context(session, project),
        )
    return RequeueTotals(len(open_keys), len(keys) - len(open_keys))


async def requeue_item_keys(
    item_keys: Sequence[int], *, target: RegionStatus, expected: Any = ANY_STATUS
) -> RequeueTotals:
    """Requeue explicit items (the per-item and per-image buttons, the assist run), in transactions
    of :data:`PAGE_SIZE` items. ``expected`` is the status the selection saw (``None``: no result
    row), or :data:`ANY_STATUS`."""
    if target not in REQUEUE_TARGETS:
        raise ValueError(f'{target!s} is not a pending status')
    project = current_project_id()
    keys = sorted(set(item_keys))
    totals = RequeueTotals()
    for start in range(0, len(keys), PAGE_SIZE):
        async with async_session_factory()() as session, project_tx(session, project):
            totals += await _requeue_page(
                session, project, keys[start : start + PAGE_SIZE], target, expected
            )
    return totals


async def requeue_cohort(
    cohort: RegionCohort, base: FilterSql, *, max_items: int = 0
) -> RequeueTotals:
    """Move the cohort (the items ``base`` selects that are in ``cohort``) to its target status, a
    keyset page of :data:`PAGE_SIZE` items at a time; stops after ``max_items`` selected (0: no
    limit). An item a concurrent writer moved first keeps that write."""
    check_cohort(cohort)
    project = current_project_id()
    where = cohort_where(cohort, base)
    expected = cohort.status
    totals = RequeueTotals()
    after = 0
    seen = 0
    while not max_items or seen < max_items:
        size = PAGE_SIZE if not max_items else min(PAGE_SIZE, max_items - seen)
        async with async_session_factory()() as session, project_tx(session, project):
            keys = await cohort_keys_page(session, project, where, after=after, limit=size)
            if not keys:
                break
            totals += await _requeue_page(session, project, keys, cohort.target, expected)
        after = keys[-1]
        seen += len(keys)
        logger.info('region_requeue_page', status=expected, after=after, updated=totals.updated)
        if len(keys) < size:
            break
    return totals


async def requeue_breakdown(
    cohort: RegionCohort, base: FilterSql, *, include_locked: bool = False
) -> dict[str, Any]:
    """Count the cohort (the dry run): ``total`` items, ``no_box`` of them with no box at all, and
    the boxes by detector then rejection reason. The box buckets count boxes, not items, so their
    sum can exceed ``total - no_box``."""
    check_cohort(cohort)
    project = current_project_id()
    where = cohort_where(cohort, base, include_locked=include_locked)
    async with async_session_factory()() as session, project_tx(session, project):
        total, no_box = await count_cohort(session, project, where)
        rows = await cohort_breakdown(session, project, where) if total else []
    by_detector: dict[str, list[dict[str, Any]]] = {}
    for detector, reason, count in rows:
        by_detector.setdefault(detector, []).append({'reason': reason, 'count': count})
    return {
        'status': cohort.status.value if cohort.status is not None else NONE_BUCKET,
        'target': cohort.target.value,
        'total': total,
        'no_box': no_box,
        'by_detector': [
            {'detector': d, 'count': sum(r['count'] for r in reasons), 'reasons': reasons}
            for d, reasons in by_detector.items()
        ],
    }


__all__ = [
    'ANY_STATUS',
    'NONE_BUCKET',
    'PAGE_SIZE',
    'REQUEUEABLE_STATUSES',
    'REQUEUE_TARGETS',
    'RegionCohort',
    'RequeueTotals',
    'check_cohort',
    'requeue_breakdown',
    'requeue_cohort',
    'requeue_item_keys',
]
