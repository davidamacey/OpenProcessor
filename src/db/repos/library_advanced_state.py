"""The outputs of chapter 5's folds that have a table of their own: ``photo_exclusions`` and
``memory_timelines``.

Every function takes a session inside ``project_tx`` and never commits. They are called only by the two
state writers (:func:`src.db.repos.photo_state.store_photo_states`,
:func:`src.db.repos.gallery_state.store_entity_states`) with the claims those writers loaded, so the rows
are written in the transaction of the claim and an undo or a withdraw (routed by subject kind to those two
writers) reaches them. A photo or memory with no claim of the kind has no row to write or to delete, so the
writers cost nothing for it. PostgreSQL 18 INSERT, "ON CONFLICT Clause", for the upsert
(https://www.postgresql.org/docs/18/sql-insert.html).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import ARRAY, BigInteger, bindparam, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.library_advanced import ExclusionRule, PhotoExclusion
from src.db.repos.upserts import any_of, upsert_distinct
from src.domain.fold_library_advanced import EXCLUSION_KINDS, exclusion_rule_ids, fold_exclusions


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import Claim

_KEYS = ARRAY(BigInteger())
# The exclusion decisions of the photos that are no longer decided (the primary key leads with the photo).
_DELETE_STALE_EXCLUSIONS = text(
    """DELETE FROM photo_exclusions p
WHERE p.project_id = :p AND p.photo_key = ANY(:photos)
  AND NOT EXISTS (
    SELECT 1 FROM unnest(:keep_photos, :keep_rules) AS u(photo_key, rule_key)
    WHERE u.photo_key = p.photo_key AND u.rule_key = p.rule_key)"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('photos', type_=_KEYS),
    bindparam('keep_photos', type_=_KEYS),
    bindparam('keep_rules', type_=_KEYS),
)


async def load_rule_keys(
    session: AsyncSession, project: uuid.UUID, rule_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """``rule_key`` of each rule that exists, by wire id: one set read through
    ``uq_exclusion_rules_rule_id`` (project, ``rule_id``). A rule that is gone is absent."""
    wanted = sorted(set(rule_ids))
    if not wanted:
        return {}
    rows = await session.execute(
        select(ExclusionRule.rule_id, ExclusionRule.rule_key).where(
            ExclusionRule.project_id == project, any_of(ExclusionRule.rule_id, wanted)
        )
    )
    return {r.rule_id: r.rule_key for r in rows}


async def store_photo_exclusions(
    session: AsyncSession, project: uuid.UUID, claims: Mapping[int, Sequence[Claim]]
) -> int:
    """Refold the exclusion decisions of the photos in ``claims`` (their claims, withdraws included, as
    :func:`src.db.repos.claims.load_photo_claims` loads them) and make ``photo_exclusions`` match: rows
    for the decided (photo, rule) pairs are written where they differ, rows no longer decided are
    deleted. Only photos holding an exclusion claim can have a row, so the others are skipped. The rows
    written and deleted."""
    touched = {k: c for k, c in claims.items() if any(claim.kind in EXCLUSION_KINDS for claim in c)}
    if not touched:
        return 0
    rule_keys = await load_rule_keys(
        session, project, {i for c in touched.values() for i in exclusion_rule_ids(c)}
    )
    decided = {k: fold_exclusions(c, rule_keys) for k, c in sorted(touched.items())}
    rows = [
        {'photo_key': photo, 'project_id': project, 'rule_key': rule, 'decision': decision}
        for photo, per_rule in decided.items()
        for rule, decision in sorted(per_rule.items())
    ]
    deleted = await session.execute(
        _DELETE_STALE_EXCLUSIONS,
        {
            'p': project,
            'photos': sorted(touched),
            'keep_photos': [r['photo_key'] for r in rows],
            'keep_rules': [r['rule_key'] for r in rows],
        },
    )
    written = await upsert_distinct(session, PhotoExclusion, rows, key=('photo_key', 'rule_key'))
    return written + int(deleted.rowcount)  # type: ignore[attr-defined]  # a DML result
