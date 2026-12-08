"""The five training-cohort modes of ``GET /regions/training_candidates``, read from the record.

A mode is a box predicate (every part holds on the SAME box; each matching box is a row), an item
predicate over ``item_state s`` and its ``item_region_results r`` (the chain a worker wrote), or
both. ``disagreement`` and ``human_corrected`` are item-level: one row per item, no box id. The
same description is the cohort's catalog entry (``training_cohorts``) and its ``selection_reason``.

Every mode skips the frozen holdout; a set-aside item is still a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.config.region_state import RegionStatus
from src.db.queries.item_filter import FilterSql, item_filter_sql, visibility_clauses
from src.db.queries.item_filter.boxes import BoxPageFilter, box_count_where
from src.db.queries.item_filter.scope import Binder
from src.db.repos.item_reads import resolve_scope
from src.db.session import project_tx
from src.services.curation.region_box_page import RegionRowPage, read_box_page
from src.services.curation.training_cohorts import REGION_LOW_SCORE_MAX, TRAINING_CANDIDATE_MODES


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.config.detection_profile import DetectionProfile
    from src.db.queries.item_filter import FilterScope
    from src.domain.item_filter import ItemFilter

_ACCEPTED = 'accepted'


class UnknownCandidateModeError(ValueError):
    """The ``mode`` is none of :data:`TRAINING_CANDIDATE_MODES`."""


@dataclass(frozen=True)
class CandidateMode:
    """One mode: the box predicate (``boxes``; no box filter for an item-level mode) and the item
    predicates.

    ``chain`` entries must all be in the item's detector chain; ``verified`` is the VLM verdict
    ``item_region_results.verified``; ``has_chain`` and ``human_label`` are the two item tests of
    ``human_corrected`` (a person wrote a region and a detector chain exists)."""

    reason: str
    boxes: BoxPageFilter
    item_level: bool = False
    verified: bool = False
    chain: tuple[str, ...] = ()
    has_chain: bool = False
    human_label: bool = False
    needs_accepted_box: bool = False


def candidate_mode(mode: str, profile: DetectionProfile) -> CandidateMode:
    """The predicates of ``mode`` for ``profile``'s detector and segmenter.

    Raises:
        UnknownCandidateModeError: no such mode.
    """
    if mode not in TRAINING_CANDIDATE_MODES:
        msg = (
            f'unknown training-cohort mode: {mode}. Choose from {tuple(TRAINING_CANDIDATE_MODES)}.'
        )
        raise UnknownCandidateModeError(msg)
    reason = TRAINING_CANDIDATE_MODES[mode].description
    if mode == 'detector_blind_spots':
        # The primary detector missed, the segmenter found a region and the VLM verified it: the
        # segmenter's box is the row.
        return CandidateMode(
            reason,
            BoxPageFilter(states=(_ACCEPTED,), detector=profile.segmenter_name),
            verified=True,
            chain=(f'{profile.detector_model}:miss',),
        )
    if mode == 'low_conf_correct':
        # The box itself must be accepted: a rejected low-score box on an item with another
        # accepted box would contaminate "the primary detector was right but unsure".
        return CandidateMode(
            reason,
            BoxPageFilter(
                states=(_ACCEPTED,),
                detector=profile.detector_model,
                below_score=REGION_LOW_SCORE_MAX,
            ),
            verified=True,
        )
    if mode == 'disagreement':
        # Both fired; the IoU disagreement itself is the client's to judge.
        return CandidateMode(
            reason,
            BoxPageFilter(),
            item_level=True,
            chain=(f'{profile.detector_model}:hit', f'{profile.segmenter_name}:hit'),
            needs_accepted_box=True,
        )
    if mode == 'human_corrected':
        return CandidateMode(
            reason, BoxPageFilter(), item_level=True, has_chain=True, human_label=True
        )
    # false_positives: boxes a person marked "not a region", geometry and provenance kept, whatever
    # the item's status.
    return CandidateMode(reason, BoxPageFilter(states=(RegionStatus.FALSE_POSITIVE.value,)))


def _chain_test(spec: CandidateMode, b: Binder) -> str | None:
    tests = ['r.item_key = s.item_key', 'r.project_id = s.project_id']
    if spec.verified:
        tests.append('r.verified')
    if spec.chain:
        tests.append(f'r.detector_chain @> {b.bind(list(spec.chain), cast="text[]")}')
    if spec.has_chain:
        tests.append('cardinality(r.detector_chain) > 0')
    if len(tests) == 2:
        return None
    return f'EXISTS (SELECT 1 FROM item_region_results r WHERE {" AND ".join(tests)})'  # nosec B608  constant fragments; values are bound


def candidate_where(
    spec: CandidateMode,
    scope: FilterScope,
    f: ItemFilter,
    *,
    with_boxes: bool,
) -> FilterSql:
    """The items a mode selects, over ``item_state s``, inside the item filter ``f`` (its
    ``class_id``). ``with_boxes``: also require the item to have a matching box (a count of items;
    a page already bounds itself by the boxes)."""
    base = item_filter_sql(
        f, scope, extra=visibility_clauses(include_test=False, include_excluded=True)
    )
    mine = Binder(prefix='cm')
    parts = [base.where] if base.where else []
    chain = _chain_test(spec, mine)
    if chain is not None:
        parts.append(chain)
    if spec.human_label:
        parts.append('s.region_label_source IS NOT NULL')
    if with_boxes and spec.boxes.has_box_filter():
        parts.append(box_count_where(spec.boxes, mine))
    if spec.needs_accepted_box:
        parts.append(box_count_where(BoxPageFilter(states=(_ACCEPTED,)), mine))
    return FilterSql(' AND '.join(parts), {**base.params, **mine.params})


async def candidate_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    mode: str,
    profile: DetectionProfile,
    *,
    f: ItemFilter,
    cursor: str | None,
    limit: int,
) -> tuple[CandidateMode, RegionRowPage]:
    """One page of ``mode``'s rows, read in one transaction.

    Raises:
        UnknownCandidateModeError: no such mode.
        CursorError: a cursor another route minted.
    """
    spec = candidate_mode(mode, profile)
    async with project_tx(session, project_id):
        scope = await resolve_scope(session, project_id, f)
        where = candidate_where(spec, scope, f, with_boxes=False)
        page = await read_box_page(
            session,
            project_id,
            spec.boxes,
            where,
            item_level=spec.item_level,
            cursor=cursor,
            limit=limit,
        )
    return spec, page


__all__ = [
    'CandidateMode',
    'UnknownCandidateModeError',
    'candidate_mode',
    'candidate_page',
    'candidate_where',
]
