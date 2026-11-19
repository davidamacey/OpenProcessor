"""What detection stored: items per detector label, split by embedding state.

The answer to "what did the detector find and what is embedded?" over the items
a shared item filter selects. Every label count carries the same embedding
breakdown the dataset stats serve, plus a ready-to-POST ``embed`` request for
the stored detections that have no vector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from src.db.queries.item_filter import FilterNotMovedError, refuse_pending
from src.domain.embedding_state import DEFERRED, FAILED, NOT_SELECTED
from src.services.curation.reprocess_models import (
    EmbedOptions,
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.stats_embedding import EmbeddingBreakdown


if TYPE_CHECKING:
    from src.domain.item_filter import ItemFilter

# Fields that read the photo, not the item: a reprocess of items cannot take them.
_IMAGE_PREDICATES = ('geo_bbox', 'geo_polygon', 'has_location', 'near_dup_group')


class LabelSummary(BaseModel):
    name: str
    count: int
    embedding: EmbeddingBreakdown


class DetectionsSummary(BaseModel):
    total: int
    embedding: EmbeddingBreakdown
    by_label: list[LabelSummary]
    # True when the project has more labels than ``by_label`` lists.
    labels_truncated: bool
    # A request to POST to ``/reprocess`` that embeds the stored detections that
    # have no vector (under the same filter); null when none are missing.
    suggested_reprocess: ReprocessRequest | None


def suggested_embed_request(flt: ItemFilter) -> ReprocessRequest | None:
    """The ``embed`` reprocess (dry run, only the missing) for ``flt``'s items
    that were stored without a vector for a recorded reason; ``None`` for a filter with
    image predicates (a reprocess cannot take them)."""
    if any(getattr(flt, name) is not None for name in _IMAGE_PREDICATES):
        return None
    missing = [NOT_SELECTED, DEFERRED, FAILED]
    selector = flt.model_copy(update={'embedding_state': missing})
    return ReprocessRequest(
        targets=ReprocessTargets(filter=ReprocessFilter(**selector.model_dump())),
        scopes=['embed'],
        embed=EmbedOptions(only_missing=True),
        dry_run=True,
    )


async def detections_summary(flt: ItemFilter) -> DetectionsSummary:
    """Not available until the vectors move (lane S3): every label count carries an embedding
    breakdown, which reads the vector tables.

    Raises:
        FilterNotMovedError: always: first the family of a filter field that has not moved, else
            the vectors."""
    refuse_pending(flt)
    raise FilterNotMovedError('vectors', ('the detections summary',))


__all__ = [
    'DetectionsSummary',
    'LabelSummary',
    'detections_summary',
    'suggested_embed_request',
]
