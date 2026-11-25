"""The ranking of stacks after a duplicate run: the automatic top of every group, stored.

``src/domain/stack_pick.py`` is the one implementation of the order; this module only reads the facts
of the members in batches and stores the winner in ``near_dup_groups.auto_top_key``. A run copies the
top of a group it did not touch, so only new and regrouped groups are ranked. The members compared are
the ones in the default list (not trashed, hidden or archived), and every member when none is; a
utility photo (a stored match of a utility meaning) ranks below any member that is not one. The facts
of all the groups of a batch are read in a few statements, never one per member.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import library_stacks as repo, meaning_reads
from src.domain.stack_pick import Member, rank
from src.services.library import culling_profile


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from src.services.near_duplicates.runs import Env

GROUPS_PER_BATCH = 500


def member_of(facts: repo.MemberFacts, utility: Collection[int]) -> Member:
    """The tiers' view of one stored photo."""
    return Member(
        photo_key=facts.photo_key,
        utility=facts.photo_key in utility,
        face_sharpness=facts.face_sharpness,
        exposure=facts.exposure,
        face_side_px=None if facts.face_side_px is None else float(facts.face_side_px),
        sharpness=facts.sharpness,
        pixels=facts.pixels,
        taken=facts.taken,
    )


def top_of_each(
    groups: Sequence[tuple[uuid.UUID, Sequence[int]]],
    facts: Mapping[int, repo.MemberFacts],
    utility: Collection[int],
    weights: Mapping[str, float],
) -> dict[uuid.UUID, int]:
    """The best member of each group among those shown (every member when none is shown). A group
    none of whose members has a row is left out."""
    tops: dict[uuid.UUID, int] = {}
    for group_id, keys in groups:
        known = [facts[k] for k in keys if k in facts]
        pool = [f for f in known if f.shown] or known
        if pool:
            tops[group_id] = rank([member_of(f, utility) for f in pool], weights)[0].photo_key
    return tops


async def rank_stacks(env: Env, run_id: uuid.UUID) -> int:
    """Store the automatic top of every dedup group of ``run_id`` that has none; how many were stored."""
    async with env.scope() as session:
        weights = (await culling_profile.load(session, env.project_id)).body.weights.model_dump()
    stored = 0
    after: uuid.UUID | None = None
    while True:
        async with env.scope() as session:
            groups = await repo.groups_needing_a_top(session, run_id, after, GROUPS_PER_BATCH)
            if not groups:
                return stored
            keys = sorted({k for _gid, members in groups for k in members})
            facts = await repo.member_facts(session, keys)
            utility = await meaning_reads.utility_photo_keys(session, env.project_id, keys)
            stored += await repo.set_auto_tops(
                session, top_of_each(groups, facts, utility, weights)
            )
        after = groups[-1][0]
