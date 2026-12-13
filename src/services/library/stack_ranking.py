"""The ranking of stacks after a duplicate run: the automatic top of every group, stored.

``src/domain/stack_pick.py`` is the one implementation of the order; this module only reads the facts
of the members in batches and stores the winner in ``near_dup_groups.auto_top_key``. A run copies the
top of a group it did not touch, so only new and regrouped groups are ranked. The members compared are
the ones in the default list (not trashed, hidden or archived), and every member when none is; a
utility photo (a stored match of a utility meaning) ranks below any member that is not one. The facts
of all the groups of a batch are read in a few statements, never one per member. The counts of closed
eyes and smiles are read only while the library serves expressions (faces on and not covered in the
app, ``expressions_access``): with faces off a member has no count and the two tiers decide nothing.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import library_stacks as repo, meaning_reads, near_dup as near_dup_repo
from src.domain.stack_pick import Member, rank
from src.services.jobs.bound import bound_job_project
from src.services.library import culling_profile, expressions_access


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from src.services.near_duplicates.runs import SessionScope
    from src.tasks.runtime.context import JobContext

GROUPS_PER_BATCH = 500


def member_of(facts: repo.MemberFacts, utility: Collection[int]) -> Member:
    """The tiers' view of one stored photo."""
    return Member(
        photo_key=facts.photo_key,
        utility=facts.photo_key in utility,
        closed_faces=facts.closed_faces,
        smiling_faces=facts.smiling_faces,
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


async def rank_stacks(
    scope: SessionScope, project_id: uuid.UUID, run_id: uuid.UUID, *, redo: bool = False
) -> int:
    """Store the automatic top of every dedup group of ``run_id`` that has none (every group when
    ``redo``: the profile's weights changed); how many were stored."""
    async with scope() as session:
        weights = (await culling_profile.load(session, project_id)).body.weights.model_dump()
        traits = await expressions_access.served(session, project_id)
    stored = 0
    after: tuple[int, uuid.UUID] | None = None
    while True:
        async with scope() as session:
            groups = await repo.groups_needing_a_top(
                session, run_id, after, GROUPS_PER_BATCH, redo=redo
            )
            if not groups:
                return stored
            keys = sorted({k for g in groups for k in g.members})
            facts = await repo.member_facts(session, keys, traits=traits)
            utility = await meaning_reads.utility_photo_keys(session, project_id, keys)
            wanted = [(g.group_id, g.members) for g in groups]
            stored += await repo.set_auto_tops(
                session, top_of_each(wanted, facts, utility, weights)
            )
        after = (groups[-1].member_count, groups[-1].lineage_id)


async def run_rank_job(ctx: JobContext) -> dict[str, Any]:
    """``library_stack_rank``: every group of the current image run ranked again under the profile's
    weights. A profile saved while the pass runs makes it go round once more, so the stored tops end up
    under the revision that was current when it finished."""
    stored = 0
    async with bound_job_project(ctx) as project:
        while not ctx.cancelled():
            async with ctx.session() as session:
                revision = (await culling_profile.load(session, project)).revision
                run = await near_dup_repo.current_run(session, project, 'image')
            if run is None:
                return {'groups': stored, 'reason': 'no_image_run'}
            stored += await rank_stacks(ctx.session, project, run.id, redo=True)
            await ctx.progress(stored, None, 'stacks', {'groups': stored})
            async with ctx.session() as session:
                if (await culling_profile.load(session, project)).revision == revision:
                    break
    return {'groups': stored}
