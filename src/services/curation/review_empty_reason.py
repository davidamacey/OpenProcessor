"""A real-state reason for a zero-result ``GET /review/{tab}``.

Split out of :mod:`review_queries` (which owns tab *selection*) to keep
that module under the 700-LOC pre-commit ceiling -- this module owns
*why a queue came back empty*, computed from the record's state rather than
a canned string, so the labeler can tell an operator what to actually do
instead of a bare "Queue empty."
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos.review_counts import has_item_scores, has_probe_predictions
from src.db.session import project_tx


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


REGION_PROFILE_OFF_REASON = (
    'the region profile is off for this project: activate one to review regions'
)


def region_queue_is_off(tab: str) -> bool:
    """The ``regions`` tab has nothing to serve while no region profile is
    active: rows written under an earlier profile are stale, not a queue."""
    from src.services.detection.profile_registry import get_active_region_profile

    return tab == 'regions' and get_active_region_profile() is None


async def compute_empty_reason(
    tab: str, filters: Any, session: AsyncSession, project_id: uuid.UUID
) -> str:
    """A real-state reason for a zero-result ``GET /review/{queue}``:

    - the caller asked for a ``min_mistakenness`` floor but no item has
      ever been scored -> "item scores never computed";
    - ``new_class_proposals`` with nothing pending -> "no unclassified
      proposals";
    - otherwise -> "no items match".
    """
    if getattr(filters, 'min_mistakenness', None) is not None and not await has_item_scores(
        session, project_id, 'mistakenness'
    ):
        return 'item scores never computed'
    if tab == 'new_class_proposals':
        return 'no unclassified proposals'
    return 'no items match'


async def review_tabs_empty_state(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """The underlying-state flags :func:`compute_empty_reason` reads, served once on
    ``GET /review/tabs`` so a client can annotate ANY tab's zero-result state without a read per
    tab. ``has_unembedded_items`` is ``None`` (``suggested_reprocess`` too) until the vector state
    moves to the record (lane S3): the interface then offers no embed action rather than a wrong
    one."""
    async with project_tx(session, project_id):
        return {
            'has_probe_predictions': await has_probe_predictions(session, project_id),
            'has_item_scores': await has_item_scores(session, project_id, 'mistakenness'),
            'has_unembedded_items': None,
            'suggested_reprocess': None,
        }


__all__ = [
    'REGION_PROFILE_OFF_REASON',
    'compute_empty_reason',
    'region_queue_is_off',
    'review_tabs_empty_state',
]
