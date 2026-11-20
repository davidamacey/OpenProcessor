"""The accuracy audit's reads from the record: the crops that may be drawn, and the human verdicts
with the machine label each was drawn with. One statement each, bounded by ``limit``.

A drawn crop is an ``audit_sampled`` claim (its ``label_name`` and ``label_source`` are the machine
label at the draw, kept in the claim) and ``item_state.audit_sample``; the verdict is
``item_state.audit_outcome`` with the class the person gave, joined from the registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, cast

from sqlalchemy import text

from src.domain.audit_math import AuditOutcome
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

# The three predicates written as literals are those of the partial index
# ``ix_item_state_review_confidence``, so the planner can prove it covers them.
CANDIDATES_SQL = text(
    'SELECT s.crop_id, s.detector_class_name FROM item_state s '
    'WHERE s.project_id = :project AND NOT s.class_validated AND NOT s.excluded '
    'AND s.review_dismissed_at IS NULL '
    'AND s.detector_class_name IS NOT NULL AND s.class_id IS NOT NULL AND NOT s.holdout '
    'AND NOT s.audit_sample AND s.class_source IS DISTINCT FROM :import_source '
    'LIMIT :limit'
)

# The report scan's predicate on ``item_state`` (a partial index would be keyed
# ``(project_id, item_key) WHERE audit_sample AND class_validated AND audit_outcome IS NOT NULL
# AND detector_class_name IS NOT NULL``); the per-row claim lookup is the claims index on
# ``(photo_key, subject_crop_id)``.
VERDICTS_SQL = text(
    'SELECT s.detector_class_name AS detector, a.label_name, a.label_source, '
    'pc.name AS human, s.audit_outcome AS outcome '
    'FROM item_state s '
    'JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'CROSS JOIN LATERAL ('
    "SELECT c.payload ->> 'label_name' AS label_name, c.payload ->> 'label_source' AS label_source "
    'FROM claims c WHERE c.photo_key = s.photo_key AND c.subject_crop_id = s.crop_id '
    "AND c.kind = 'audit_sampled' "
    'AND NOT EXISTS (SELECT 1 FROM claims w WHERE w.withdraws_claim_id = c.claim_id) '
    'ORDER BY c.claim_id DESC LIMIT 1) a '
    'WHERE s.project_id = :project AND s.audit_sample AND s.class_validated '
    'AND s.audit_outcome IS NOT NULL AND s.detector_class_name IS NOT NULL '
    'AND a.label_name IS NOT NULL '
    'LIMIT :limit'
)


class Verdict(NamedTuple):
    """One audited crop a person labelled."""

    detector: str
    label_name: str
    label_source: str | None
    human: str
    outcome: AuditOutcome


async def candidate_crops(
    session: AsyncSession, project_id: uuid.UUID, *, import_source: str, limit: int
) -> list[tuple[str, str]]:
    """``(crop_id, detector_class_name)`` of the crops that may be drawn: a machine class and the
    detector's answer, not validated, held out, excluded, dismissed, an imported suggestion or
    already drawn."""
    result = await session.execute(
        CANDIDATES_SQL, {'project': project_id, 'import_source': import_source, 'limit': limit}
    )
    return [(to_wire(row.crop_id), row.detector_class_name) for row in result]


async def verdicts(session: AsyncSession, project_id: uuid.UUID, *, limit: int) -> list[Verdict]:
    """The audited crops a person labelled and that still stand (an undone label is no longer
    validated), newest ``audit_sampled`` claim of each."""
    result = await session.execute(VERDICTS_SQL, {'project': project_id, 'limit': limit})
    # the outcome column holds only what the fold writes
    return [Verdict(row[0], row[1], row[2], row[3], cast('AuditOutcome', row[4])) for row in result]
