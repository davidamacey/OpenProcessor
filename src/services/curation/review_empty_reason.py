"""A real-state reason for a zero-result ``GET /review/{tab}``.

Split out of :mod:`review_queries` (which owns tab *selection*) to keep
that module under the 700-LOC pre-commit ceiling -- this module owns
*why a queue came back empty*, computed from the record's state rather than
a canned string, so the labeler can tell an operator what to actually do
instead of a bare "Queue empty."
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.db.repos import embedding_spaces
from src.db.repos.review_counts import has_item_scores, has_probe_predictions
from src.db.repos.vector_search import count_unembedded
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.item_filter import ItemFilter
from src.services.curation.detections_summary import suggested_embed_request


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


async def _has_unembedded_items(session: AsyncSession, project_id: uuid.UUID) -> bool | None:
    """Some item of the project has no vector in the primary item space (a capped ``EXISTS``); ``None``
    when the project has no primary item space, so no embed action is offered."""
    space = await embedding_spaces.get_primary_space(session, project_id, Target.ITEM)
    if space is None:
        return None
    missing = await count_unembedded(
        session,
        project_id,
        target=Target.ITEM,
        table=space.vector_table,
        where='',
        params={},
        cap=1,
    )
    return missing > 0


async def review_tabs_empty_state(session: AsyncSession, project_id: uuid.UUID) -> dict[str, Any]:
    """The underlying-state flags :func:`compute_empty_reason` reads, served once on
    ``GET /review/tabs`` so a client can annotate ANY tab's zero-result state without a read per
    tab. ``suggested_reprocess`` (the shared embed request) is set exactly when
    ``has_unembedded_items``, so an empty queue can offer the embed action."""
    async with project_tx(session, project_id):
        unembedded = await _has_unembedded_items(session, project_id)
        return {
            'has_probe_predictions': await has_probe_predictions(session, project_id),
            'has_item_scores': await has_item_scores(session, project_id, 'mistakenness'),
            'has_unembedded_items': unembedded,
            'suggested_reprocess': suggested_embed_request(ItemFilter()) if unembedded else None,
        }


__all__ = [
    'REGION_PROFILE_OFF_REASON',
    'compute_empty_reason',
    'region_queue_is_off',
    'review_tabs_empty_state',
]
