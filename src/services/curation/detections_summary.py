"""What detection stored: items per detector label, split by embedding state.

The answer to "what did the detector find and what is embedded?" over the items
a shared item filter selects. Every label count carries the same embedding
breakdown the dataset stats serve, plus a ready-to-POST ``embed`` request for
the stored detections that have no vector.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel

from src.db.queries.item_filter import item_filter_sql, refuse_pending
from src.db.repos.embedding_spaces import get_primary_space
from src.db.repos.item_reads import resolve_scope
from src.db.repos.vector_state_counts import StateCounts, count_by_label_and_state, count_by_state
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.embedding_state import DEFERRED, FAILED, NOT_SELECTED
from src.services.curation.reprocess_models import (
    EmbedOptions,
    ReprocessFilter,
    ReprocessRequest,
    ReprocessTargets,
)
from src.services.curation.stats_embedding import EmbeddingBreakdown, EmbeddingByState


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.item_filter import ItemFilter

MAX_LABELS = 500
NO_LABEL = '(no label)'


class NoPrimarySpaceError(Exception):
    """The project has no primary item space: which items are embedded is unknown."""

    def __init__(self, project_id: uuid.UUID) -> None:
        super().__init__(f'project {project_id} has no primary item embedding space')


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


def _breakdown(n: StateCounts) -> EmbeddingBreakdown:
    return EmbeddingBreakdown(
        embedded=n.embedded,
        not_embedded=n.not_selected + n.deferred + n.failed,
        by_state=EmbeddingByState(
            embedded=n.embedded, not_selected=n.not_selected, deferred=n.deferred, failed=n.failed
        ),
    )


async def detections_summary(
    session: AsyncSession, project_id: uuid.UUID, flt: ItemFilter
) -> DetectionsSummary:
    """The summary over the items ``flt`` selects, in one project transaction.

    Raises:
        FilterNotMovedError: a filter field whose family has not moved.
        NoPrimarySpaceError: the project has no primary item space, so the embedding state is
            unknown (never served as zero)."""
    refuse_pending(flt)
    async with project_tx(session, project_id):
        space = await get_primary_space(session, project_id, Target.ITEM)
        if space is None:
            raise NoPrimarySpaceError(project_id)
        where = item_filter_sql(flt, await resolve_scope(session, project_id, flt))
        rows = await count_by_label_and_state(
            session,
            project_id,
            table=space.vector_table,
            space_id=space.id,
            where=where,
            limit=MAX_LABELS + 1,
        )
        overall = await count_by_state(
            session, project_id, table=space.vector_table, space_id=space.id, where=where
        )
    shown = rows[:MAX_LABELS]
    embedding = _breakdown(overall)
    return DetectionsSummary(
        total=embedding.embedded + embedding.not_embedded,
        embedding=embedding,
        by_label=[
            LabelSummary(
                name=r.label or NO_LABEL,
                count=sum(r.counts),
                embedding=_breakdown(r.counts),
            )
            for r in shown
        ],
        labels_truncated=len(rows) > MAX_LABELS,
        suggested_reprocess=suggested_embed_request(flt) if embedding.not_embedded else None,
    )


__all__ = [
    'MAX_LABELS',
    'NO_LABEL',
    'DetectionsSummary',
    'LabelSummary',
    'NoPrimarySpaceError',
    'detections_summary',
    'suggested_embed_request',
]
