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

from sqlalchemy import ARRAY, BigInteger, bindparam, func, select, text
from sqlalchemy.dialects.postgresql import UUID

from src.db.models.library_advanced import (
    ExclusionRule,
    MemberDetail,
    MemoryTimeline,
    PhotoExclusion,
)
from src.db.repos.upserts import any_of, upsert_distinct
from src.domain.claim_kinds import ClaimKind
from src.domain.fold_library_advanced import (
    EXCLUSION_KINDS,
    exclusion_rule_ids,
    fold_exclusions,
    fold_memory_timeline,
)


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import Claim

COVER_ROLE = 'cover'
_KEYS = ARRAY(BigInteger())
# The timelines of the memories that no longer have one (the primary key is the entity).
_DELETE_STALE_TIMELINES = text(
    """DELETE FROM memory_timelines
WHERE project_id = :p AND entity_key = ANY(:entities) AND entity_key <> ALL(:keep)"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('entities', type_=_KEYS),
    bindparam('keep', type_=_KEYS),
)
# The exclusion decisions of the photos that are no longer decided (the primary key leads with the photo).
_DELETE_STALE_EXCLUSIONS = text(
    """DELETE FROM photo_exclusions p
WHERE p.project_id = :p AND p.photo_key = ANY(:photos)
  AND NOT EXISTS (
    SELECT 1 FROM unnest(:keep_photos, :keep_rules) AS u(photo_key, rule_key)
    WHERE u.photo_key = p.photo_key AND u.rule_key = p.rule_key)
RETURNING p.rule_key"""
).bindparams(
    bindparam('p', type_=UUID(as_uuid=True)),
    bindparam('photos', type_=_KEYS),
    bindparam('keep_photos', type_=_KEYS),
    bindparam('keep_rules', type_=_KEYS),
)
_DECISIONS_MOVED = text(
    """UPDATE exclusion_rules SET updated_at = now()
WHERE rule_key IN (
  SELECT rule_key FROM exclusion_rules WHERE rule_key = ANY(:keys) ORDER BY rule_key
  FOR NO KEY UPDATE)"""
).bindparams(bindparam('keys', type_=_KEYS))
"""Mark the rules whose decisions changed (primary key): a stored result computed under the view keeps
each rule's ``updated_at``, so a changed decision makes it stale. The rows are locked in key order, so
two writers that change decisions under the same rules never wait on each other in a cycle
(PostgreSQL 18, 13.3.4 "Deadlocks"); ``FOR NO KEY UPDATE`` does not conflict with the ``FOR KEY SHARE``
this transaction holds from :func:`load_rule_keys`."""


async def load_rule_keys(
    session: AsyncSession, project: uuid.UUID, rule_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """``rule_key`` of each rule that exists, by wire id: one set read through
    ``uq_exclusion_rules_rule_id`` (project, ``rule_id``). A rule that is gone is absent.

    The rows are held ``FOR KEY SHARE`` (the lock a foreign-key check takes) until the transaction
    ends: a rule delete waits for the decision rows this transaction writes, and a delete that came
    first leaves the rule absent here, so a decision never names a rule being deleted."""
    wanted = sorted(set(rule_ids))
    if not wanted:
        return {}
    rows = await session.execute(
        select(ExclusionRule.rule_id, ExclusionRule.rule_key)
        .where(ExclusionRule.project_id == project, any_of(ExclusionRule.rule_id, wanted))
        .with_for_update(read=True, key_share=True)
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
    dropped = {int(k) for k in deleted.scalars()}
    written = await upsert_distinct(session, PhotoExclusion, rows, key=('photo_key', 'rule_key'))
    if written or dropped:
        moved = dropped | {rule for per_rule in decided.values() for rule in per_rule}
        await session.execute(_DECISIONS_MOVED, {'keys': sorted(moved)})
    return written + len(dropped)


async def load_generator_covers(
    session: AsyncSession, entity_keys: Iterable[int]
) -> dict[int, int]:
    """The cover of each machine memory its generator chose: the ``photo_key`` of its
    ``memory_member_details`` row of role ``cover``, by set (the primary key leads with the entity). The
    base the entity fold gives a memory, so a person's ``entity_cover_set`` wins over it and a withdraw of
    that claim brings it back; it is read from here, never from the folded ``entity_state`` row."""
    wanted = sorted(set(entity_keys))
    if not wanted:
        return {}
    rows = await session.execute(
        select(MemberDetail.entity_key, func.min(MemberDetail.photo_key).label('photo_key'))
        .where(any_of(MemberDetail.entity_key, wanted), MemberDetail.role == COVER_ROLE)
        .group_by(MemberDetail.entity_key)
    )
    return {r.entity_key: r.photo_key for r in rows}


async def store_memory_timelines(
    session: AsyncSession, project: uuid.UUID, claims: Mapping[int, Sequence[Claim]]
) -> int:
    """Refold the timelines of the memories in ``claims`` (their field claims, withdraws included, as
    :func:`src.db.repos.claims.load_entity_claims` loads them) and make ``memory_timelines`` match: the
    newest live timeline is written where it differs, and the row of a memory whose timeline claims are
    all withdrawn is deleted. Only entities holding a ``memory_timeline_set`` claim can have a row, so
    the others are skipped. The rows written and deleted."""
    touched = {
        k: c
        for k, c in claims.items()
        if any(claim.kind is ClaimKind.MEMORY_TIMELINE_SET for claim in c)
    }
    if not touched:
        return 0
    folded = {k: fold_memory_timeline(c) for k, c in sorted(touched.items())}
    rows = [
        {'entity_key': k, 'project_id': project, 'timeline': r.timeline, 'revision': r.revision}
        for k, r in folded.items()
        if r is not None
    ]
    deleted = await session.execute(
        _DELETE_STALE_TIMELINES,
        {'p': project, 'entities': sorted(touched), 'keep': [r['entity_key'] for r in rows]},
    )
    written = await upsert_distinct(session, MemoryTimeline, rows, key=('entity_key',))
    return written + int(deleted.rowcount)  # type: ignore[attr-defined]  # a DML result
