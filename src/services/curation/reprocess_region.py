"""The ``region`` scope: regenerate an item's machine region boxes.

``redetect`` (default) queues the item for the detection worker (``pending_detection``), which
re-proposes around a person's boxes and replaces the machine ones. ``reverify`` turns the machine
boxes a person did not reject back to ``proposed`` and queues ``pending_verification``. The engine is
:mod:`~src.services.curation.region_requeue`; this module resolves the targets to it and does the
lock accounting. A region set a person or an import validated is never touched
(:data:`~src.db.queries.rerun_locks.REGION_SET_LOCKED`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config import RegionStatus
from src.config.project_context import current_project_id
from src.db.repos.rerun_reads import RegionCohort, region_state_of_items
from src.db.session import async_session_factory, project_tx
from src.services.curation.region_requeue import (
    ANY_STATUS,
    REQUEUEABLE_STATUSES,
    check_cohort,
    requeue_breakdown,
    requeue_cohort,
    requeue_item_keys,
)
from src.services.curation.reprocess_models import BreakdownRow, ReprocessScopeResult
from src.services.curation.reprocess_targets import (
    ReprocessTargetsError,
    has_profile_selector,
    item_base_where,
)
from src.services.detection.profile_registry import get_active_region_profile


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.services.curation.reprocess_models import RegionMode, ReprocessFilter


def _target_for(mode: RegionMode) -> RegionStatus:
    return (
        RegionStatus.PENDING_DETECTION if mode == 'redetect' else RegionStatus.PENDING_VERIFICATION
    )


def region_cohorts(f: ReprocessFilter, mode: RegionMode) -> list[RegionCohort]:
    """One :class:`RegionCohort` per source status the filter names.

    Raises :class:`ReprocessTargetsError` for a region filter that names no
    status, ``include_detected`` without a profile selector, or
    ``detected`` with ``reverify`` (accepted boxes have nothing to re-verify).
    """
    if f.include_detected and not has_profile_selector(f):
        raise ReprocessTargetsError(
            'include_detected needs profile_not or profile_revision_below: a detected set is '
            'only re-run when it was produced by another profile or revision'
        )
    statuses: list[RegionStatus | None]
    if f.missing_status:
        if f.region_status:
            raise ReprocessTargetsError('missing_status and region_status are exclusive')
        statuses = [None]
    else:
        try:
            parsed = [RegionStatus(s) for s in f.region_status]
        except ValueError as exc:
            raise ReprocessTargetsError(f'unknown region status: {exc}') from exc
        if not parsed:
            if not has_profile_selector(f):
                raise ReprocessTargetsError(
                    'the region scope needs region_status, missing_status or a profile selector'
                )
            parsed = list(REQUEUEABLE_STATUSES)
        if f.include_detected and RegionStatus.DETECTED not in parsed:
            parsed.append(RegionStatus.DETECTED)
        statuses = list(parsed)
    detected = RegionStatus.DETECTED in statuses
    if detected and mode == 'reverify':
        raise ReprocessTargetsError('a detected set cannot be re-verified; use redetect')
    if detected and not f.include_detected:
        raise ReprocessTargetsError('detected is only selectable with include_detected')
    # An item with no status is only ever seeded when its class is one of the
    # active profile's parent classes, so only those can be queued.
    active = get_active_region_profile()
    parents = (
        tuple(sorted({p.strip().lower() for p in active.parent_classes if p.strip()}))
        if active
        else ()
    )
    try:
        cohorts = [
            RegionCohort(
                status=status,
                target=_target_for(mode),
                detectors=tuple(f.detector),
                reasons=tuple(f.reason),
                missing_provenance=f.missing_provenance,
                profile_not=f.profile_not,
                profile_revision_below=f.profile_revision_below,
                parent_classes=parents if status is None else (),
                allow_detected=detected,
            )
            for status in statuses
        ]
        for cohort in cohorts:
            check_cohort(cohort)
    except ValueError as exc:
        raise ReprocessTargetsError(str(exc)) from exc
    return cohorts


async def plan_region_filter(f: ReprocessFilter, mode: RegionMode) -> ReprocessScopeResult:
    """The dry run of a filter target: items selected, those the lock leaves out, those with no box
    and the boxes by detector and reason. Two counts per status, never a page of items."""
    base = await item_base_where(f)
    result = ReprocessScopeResult(scope='region')
    rows: dict[tuple[str, str], int] = {}
    for cohort in region_cohorts(f, mode):
        with_locked = await requeue_breakdown(cohort, base, include_locked=True)
        unlocked = await requeue_breakdown(cohort, base)
        result.selected += int(with_locked['total'])
        result.locked_skipped += int(with_locked['total']) - int(unlocked['total'])
        # Items with no box at all are invisible to the per-box breakdown.
        result.add_count('no_box', int(unlocked['no_box']))
        for det in unlocked['by_detector']:
            for reason in det['reasons']:
                key = (det['detector'], reason['reason'])
                rows[key] = rows.get(key, 0) + int(reason['count'])
    result.breakdown = [
        BreakdownRow(detector=d, reason=r, count=c) for (d, r), c in sorted(rows.items())
    ]
    return result


async def apply_region_filter(f: ReprocessFilter, mode: RegionMode) -> int:
    base = await item_base_where(f)
    queued = 0
    for cohort in region_cohorts(f, mode):
        queued += (await requeue_cohort(cohort, base)).updated
    return queued


async def plan_region_keys(
    item_keys: Sequence[int], *, not_found: int = 0
) -> tuple[ReprocessScopeResult, list[int]]:
    """``(result, the keys whose region set is open)`` for explicit items: the lock accounting of a
    per-item or per-image button."""
    async with async_session_factory()() as session, project_tx(session, current_project_id()):
        state = await region_state_of_items(session, item_keys)
    open_keys = sorted(k for k, (_status, locked) in state.items() if not locked)
    result = ReprocessScopeResult(
        scope='region',
        selected=len(state),
        locked_skipped=len(state) - len(open_keys),
        not_found=not_found,
    )
    return result, open_keys


async def apply_region_keys(item_keys: Sequence[int], mode: RegionMode) -> int:
    if not item_keys:
        return 0
    totals = await requeue_item_keys(item_keys, target=_target_for(mode), expected=ANY_STATUS)
    return totals.updated


__all__ = [
    'apply_region_filter',
    'apply_region_keys',
    'plan_region_filter',
    'plan_region_keys',
    'region_cohorts',
]
