"""Review reasons: why an item sits in a queue (:func:`queue_reason`), refined per item on the ``regions`` tab."""

from __future__ import annotations

from typing import TYPE_CHECKING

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


def region_reason(record: ItemRecord, default: str) -> str:
    """Per-item reason on the ``regions`` tab.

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
