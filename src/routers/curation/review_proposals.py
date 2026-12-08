"""``GET /curation/review/new_class_proposals/summary`` — the proposed
new-class names over exactly the new-class queue, with junk terms flagged.

Split out of ``review.py`` (LOC ceiling). Selection and term rules live in
:mod:`src.services.curation.new_class_terms`, shared with the queue and
with ``POST /review/new_class_proposals/resolve``.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Query

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.routers.curation._common import router
from src.routers.curation._review_proposals_models import NewClassProposalSummary
from src.services.curation.new_class_terms import proposal_summary


@router.get('/review/new_class_proposals/summary', response_model=NewClassProposalSummary)
async def review_new_class_summary(
    session: DbSessionDep,
    size: Annotated[int, Query(ge=1, le=1000)] = 100,
    samples: Annotated[int, Query(ge=0, le=20)] = 5,
) -> dict[str, Any]:
    """The proposed new-class names across the ``new_class_proposals`` queue.

    ``{total_pending, without_term, top_terms, flagged_terms, term_rules}``:
    ``total_pending`` equals ``GET /review/new_class_proposals``'s ``total``
    (same selection); ``without_term`` counts queue items with no proposed
    name (e.g. a human flag). Each term is ``{label, count,
    sample_crop_ids, flag, class_id}``, most common first; ``count`` equals
    what a resolve for that label matches. ``top_terms`` holds terms worth
    creating (``flag`` null); ``flagged_terms`` holds the rest, ``flag``
    one of ``existing_class`` (``class_id`` set: map to it),
    ``generic_parent`` or ``non_object``. ``term_rules`` serves the rule.
    """
    return await proposal_summary(session, current_project_id(), size=size, samples=samples)
