"""Per-item review reasons: why an item sits in the ``disagreements`` and ``regions`` queues.

The queue-level reason is :func:`queue_reason`; these refine it per item.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.config.region_rejection import compose_rejection_reason
from src.config.region_state import RegionStatus


if TYPE_CHECKING:
    from src.db.repos.item_records import ItemRecord

QUEUE_REASONS: dict[str, str] = {
    'to_label': 'no class yet',
    'check_machine': 'a machine set this class: confirm or fix it',
    'new_class_proposals': 'needs a class the registry does not have yet',
    'audit': 'drawn for the accuracy audit: label it',
    'disagreements': 'the labels disagree: a person decides',
}
"""Why an item sits in a queue, per queue; ``regions`` has one per ``region_status`` value."""

REGION_REASONS: dict[str, str] = {
    'all': 'region detected — needs human confirmation',
    'detected': 'region detected — needs human confirmation',
    'verify_rejected': 'verifier rejected this candidate — needs human review',
    'has_rejected_box': 'a box was rejected — needs human review',
}


def queue_reason(tab: str, region_status: str | None) -> str:
    """The queue-level reason of ``tab`` (for ``regions``, of the ``region_status`` filter)."""
    if tab == 'regions':
        return REGION_REASONS[region_status or 'all']
    return QUEUE_REASONS[tab]


def disagreement_reason(src: dict[str, Any], registry_names: frozenset[str]) -> str:
    """Per-item reason in the ``disagreements`` queue: which of its three sources holds the item.

    A validated item is there because the new model disagrees with its label; a VLM reply that
    matched no class is a mismatch; the rest are VLM classes that differ from the detector's.
    """
    if src.get('class_validated'):
        return 'new model disagrees with the validated label'
    if src.get('class_source') == 'vlm_unmatched':
        return mismatch_reason(src, registry_names, "VLM's reply did not match any registry class")
    return "VLM's class differs from the detector's class"


def mismatch_reason(src: dict[str, Any], registry_names: frozenset[str], default: str) -> str:
    """Per-item reason on the ``mismatches`` tab.

    ``vlm_unmatched`` covers more than "the VLM named something outside
    the registry": a low-confidence answer that *is* a registry class is
    routed here unapplied, and legacy rows carry no answer at all. The
    tab's generic reason was false for both. ``registry_names`` are the
    normalized active class names.
    """
    from src.services.curation.new_class_terms import normalize_term

    raw = str(src.get('vlm_raw_class') or src.get('vlm_raw_label') or '').strip()
    if not raw:
        return 'VLM gave no class answer'
    if normalize_term(raw) in registry_names:
        confidence = src.get('vlm_confidence') or 'unknown'
        return f'VLM named registry class {raw!r} at {confidence} confidence; not applied'
    return default


def region_reason(record: ItemRecord, default: str) -> str:
    """Per-item reason on the ``regions`` tab (mirrors :func:`mismatch_reason`).

    A verifier-rejected candidate needs a different reason than an accepted-but-unreviewed box:
    the reviewer is confirming or reversing a rejection. :func:`compose_rejection_reason` words
    the reason from the served rejection-reason vocabulary and only says "needs human review" for
    a ``needs_human``-kind reason. The first rejected box's reason is used.
    """
    if record.state.region_status != RegionStatus.VERIFY_REJECTED.value:
        return default
    why = next(
        (b.rejection_reason for b in record.boxes if b.state == 'rejected' and b.rejection_reason),
        None,
    )
    if why:
        return compose_rejection_reason(why)
    return 'needs human review: verifier rejected this candidate with no reason recorded'
