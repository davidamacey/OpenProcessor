"""The accuracy audit: draw a stratified sample of machine-labelled crops for a
human to label, then report how right the detector and the VLM were.

Nothing here writes a class: drawing a crop only marks it, with one ``audit_sampled`` claim per
crop in one ``audit_start`` operation, and queues it; the human's label goes through the normal
label routes, and the fold stamps the verdict (``audit_outcome``) on a later human class of a
marked crop. The audited crops a human labelled are ordinary human labels, so they are
holdout-eligible like any other. Which crops are candidates and the report are still read from the
search index (lane S2b moves those reads).
"""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from src.config.curation_accessors import items_index
from src.config.project_context import current_project_id
from src.domain import claim_builders
from src.domain.audit_math import (
    AUDIT_HUMAN,
    AUDIT_LABEL_NAME,
    AUDIT_LABEL_SOURCE,
    AUDIT_OUTCOME,
    AUDIT_SAMPLE,
    AuditRow,
    allocate_sample,
    build_report,
)
from src.domain.fold_locks import is_locked_class
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.services.curation.class_sources import VLM_CLASS_SOURCES
from src.services.curation.reprocess_targets import scan_items
from src.services.record.human import Act, run_act


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.record.human import Builder, Seen

AUDIT_WRITER = 'human:audit_start'
DEFAULT_MIN_PER_CLASS = 30
DEFAULT_SAMPLE_SIZE = 300
# Safety valve on the candidate scan, not a sampling cap.
MAX_SCANNED = 500_000


def candidate_query() -> dict[str, Any]:
    """Crops eligible to be drawn: carrying a machine class and the detector's
    answer, not validated, not in the frozen holdout, not excluded or dismissed,
    not an imported suggestion and not already drawn."""
    return {
        'bool': {
            'filter': [
                {'exists': {'field': 'detector_class_name'}},
                {'exists': {'field': 'class_name'}},
            ],
            'must_not': [
                {'term': {'class_validated': True}},
                {'term': {'test_holdout': True}},
                {'term': {'class_excluded': True}},
                {'exists': {'field': 'review_dismissed_at'}},
                {'term': {'class_source': LABEL_IMPORT_CLASS_SOURCE}},
                {'term': {AUDIT_SAMPLE: True}},
            ],
        }
    }


def _rank(crop_id: str) -> str:
    """Stable pseudo-random order of a crop (a shuffle key, not a security hash):
    the same population and parameters always draw the same crops."""
    return hashlib.sha1(f'audit:{crop_id}'.encode(), usedforsecurity=False).hexdigest()


def audit_builder(batch_id: str, op_id: str) -> Builder:
    """Mark an item as drawn, with the machine label it has now. Re-checked under the item's lock:
    an item a person or the holdout claimed since the scan, one already drawn, or one with no
    machine class or no detector answer is left alone."""

    def build(seen: Seen) -> Act:
        state = seen.state
        if (
            state.class_validated
            or is_locked_class(
                class_source=state.class_source,
                class_validated=state.class_validated,
                holdout=state.holdout,
            )
            or state.audit_sample
            or not state.class_name
            or not state.detector_class_name
        ):
            return Act()
        return Act(
            claims=claim_builders.audit_sample(
                seen.view,
                batch_id=batch_id,
                label_name=state.class_name,
                label_source=state.class_source or '',
                op_id=op_id,
            )
        )

    return build


async def _mark(crop_ids: Sequence[str], batch_id: str) -> set[str]:
    """Write the marks as one ``audit_start`` operation; the ids a mark landed for."""

    async def build_for(_session: AsyncSession, op_id: str) -> Builder:
        return audit_builder(batch_id, op_id)

    done = await run_act(
        current_project_id(),
        crop_ids,
        kind='audit_start',
        created_by=AUDIT_WRITER,
        params={'selected': len(crop_ids), 'batch_id': batch_id},
        build_for=build_for,
    )
    return set(done.written)


async def start_audit(
    opensearch: Any,
    *,
    min_per_class: int = DEFAULT_MIN_PER_CLASS,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Draw and mark a sample. ``sample_size`` is the total budget (see
    :func:`allocate_sample`); strata are detector classes. A crop a human
    validated, or that entered the holdout, between the scan and the write is not
    marked. Returns the batch id, what was drawn per stratum and the strata that
    fall short of ``min_per_class``."""
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    # Microsecond timestamp keeps ids sortable by time; the random suffix keeps two
    # starts in the same instant apart.
    batch_id = f'audit-{moment:%Y%m%dT%H%M%S%f}-{uuid.uuid4().hex[:6]}'
    found = await scan_items(
        opensearch,
        candidate_query(),
        index=items_index(),
        includes=['crop_id', 'detector_class_name'],
        max_docs=MAX_SCANNED,
    )
    strata: dict[str, list[str]] = defaultdict(list)
    for crop_id, source in found:
        strata[str(source['detector_class_name'])].append(crop_id)
    alloc = allocate_sample(
        {name: len(ids) for name, ids in strata.items()},
        min_per_class=min_per_class,
        total=sample_size,
    )
    chosen = [
        crop_id for name, ids in strata.items() for crop_id in sorted(ids, key=_rank)[: alloc[name]]
    ]

    marked = await _mark(chosen, batch_id) if chosen else set()
    per_stratum = [
        {
            'detector_class': name,
            'available': len(ids),
            'sampled': len(marked.intersection(sorted(ids, key=_rank)[: alloc[name]])),
            'short_of_floor': alloc[name] < min(len(ids), min_per_class),
        }
        for name, ids in sorted(strata.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    return {
        'batch_id': batch_id,
        'sampled': len(marked),
        'requested': sample_size,
        'min_per_class': min_per_class,
        'strata': per_stratum,
    }


def verdict_query() -> dict[str, Any]:
    """Audited crops a human labelled and that still stand (an undone label is
    no longer validated)."""
    return {
        'bool': {
            'filter': [
                {'term': {AUDIT_SAMPLE: True}},
                {'term': {'class_validated': True}},
                {'exists': {'field': AUDIT_OUTCOME}},
            ]
        }
    }


def pending_query() -> dict[str, Any]:
    """Drawn crops still waiting for a human."""
    return {
        'bool': {
            'filter': [{'term': {AUDIT_SAMPLE: True}}],
            'must_not': [{'term': {'class_validated': True}}],
        }
    }


async def has_pending_sample(opensearch: Any) -> bool:
    """Whether any drawn crop still waits for a human (the audit queue exists only then)."""
    resp = await opensearch.count(index=items_index(), body={'query': pending_query()})
    return int(resp.get('count', 0)) > 0


async def load_report(
    opensearch: Any, *, min_per_class: int = DEFAULT_MIN_PER_CLASS
) -> dict[str, Any]:
    """The audit report over every human verdict so far."""
    found = await scan_items(
        opensearch,
        verdict_query(),
        index=items_index(),
        includes=[
            'detector_class_name',
            AUDIT_LABEL_NAME,
            AUDIT_LABEL_SOURCE,
            AUDIT_HUMAN,
            AUDIT_OUTCOME,
        ],
        max_docs=MAX_SCANNED,
    )
    rows = [
        AuditRow(
            detector=str(src['detector_class_name']),
            label=str(src[AUDIT_LABEL_NAME]),
            label_is_vlm=src.get(AUDIT_LABEL_SOURCE) in VLM_CLASS_SOURCES,
            human=str(src[AUDIT_HUMAN]),
            outcome=src[AUDIT_OUTCOME],
        )
        for _, src in found
        if src.get('detector_class_name') and src.get(AUDIT_LABEL_NAME) and src.get(AUDIT_HUMAN)
    ]
    pending = int(
        (await opensearch.count(index=items_index(), body={'query': pending_query()})).get(
            'count', 0
        )
    )
    return build_report(rows, min_per_class=min_per_class, pending=pending)
