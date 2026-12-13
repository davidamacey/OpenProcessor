"""Cluster partitions, near-duplicate groups and the frozen holdout of a seeded project, written by the product's own
services (plan 18, section 5.3): ``record_partition``, ``activate`` and ``fill_and_serve`` for the partitions, the
near-duplicate repository's ``start_run``, ``write_groups`` and ``flip_current`` for the groups, and
``freeze_test_holdout`` for the holdout. Nothing here writes a summary or a pointer itself.

Every function is a coroutine to run inside ``run_with_engine`` and a bound script actor. The shapes (cluster
sizes, review share, group sizes) come from :mod:`seed_plan`.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from scripts.bench.sqlaudit import seed_plan as plan


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.services.clustering.partitions import PartitionMember, PartitionSpace

ACTOR: Final = 'sqlaudit-seed'
LEVEL: Final = 'class'
METHOD: Final = 'ivf'
NEAR_DUP_COSINE: Final = 0.98
"""The cut the seeded near-duplicate run records (the default image cut of the product's profile)."""


def partition_members(
    role: str,
    subjects: Sequence[tuple[int, int, int]],
    shape: plan.ClusterShape,
    uids: dict[int, uuid.UUID],
) -> list[PartitionMember]:
    """The memberships of partition ``role``: ``subjects`` are ``(subject key, item number, real vector)``."""
    from src.services.clustering.partitions import PartitionMember

    members = []
    for key, item, base in subjects:
        rank, state, score, margin = plan.membership(shape, role, base, item)
        members.append(
            PartitionMember(key, None if rank is None else uids[rank], state, score, margin)
        )
    return members


async def seed_partitions(
    project: uuid.UUID,
    *,
    target: str,
    space: PartitionSpace,
    subjects: Sequence[tuple[int, int, int]],
    clusters: int,
) -> dict[str, int]:
    """The three partitions of one space, in the order of :data:`seed_plan.PARTITION_ROLES`: the first is
    activated and filled (it serves), the second replaces it (activated, filled, serving; the first is retired) and
    the third is activated and left pending (no fill). Returns the cluster and review counts of the serving one."""
    from src.db.session import async_session_factory, project_tx
    from src.services.clustering import activation, fill, partitions

    shape = plan.ClusterShape.of(clusters)
    factory = async_session_factory()
    async with factory() as session, project_tx(session, project):
        minted = await partitions.mint_uids(session, clusters)
    uids = dict(enumerate(minted))
    parent: uuid.UUID | None = None
    serving: uuid.UUID | None = None
    revision: int | None = None
    counts: dict[str, int] = {}
    for role in plan.PARTITION_ROLES:
        members = partition_members(role, subjects, shape, uids)
        async with factory() as session, project_tx(session, project):
            partition = await partitions.record_partition(
                session,
                project=project,
                target=target,
                level=LEVEL,
                space=space,
                method=METHOD,
                params={'bench': role},
                members=members,
                record=partitions.PartitionRecord(
                    parent_partition_id=parent, created_by=ACTOR, seed=plan.SEED
                ),
            )
            activated = await activation.activate(
                session,
                project=project,
                partition_id=partition,
                expected_serving=serving,
                expected_revision=revision,
                by=ACTOR,
            )
        revision = activated.revision
        parent = partition
        if role != 'pending':
            outcome = await fill.fill_and_serve(factory, project, partition)
            if outcome != fill.SERVING:
                msg = f'the {role} partition of {target} ended {outcome!r}, not serving'
                raise RuntimeError(msg)
            serving = partition
        if role == 'serving':
            counts = {
                'clusters': len({m.cluster_uid for m in members if m.cluster_uid}),
                'review': sum(m.state == 'review' for m in members),
                'unassigned': sum(m.state == 'unassigned' for m in members),
            }
    return counts


def near_dup_members(
    item_keys: Sequence[int], first: int, size: int
) -> tuple[list[int], dict[int, float]]:
    """The item keys of the group that starts at item ``first`` and each one's cosine to the first (1.0 for it)."""
    members = [item_keys[first + k] for k in range(size)]
    cosines = {
        key: 1.0 if k == 0 else round(0.985 + 0.014 * plan.unit(plan.S_SCORE, first, k), 5)
        for k, key in enumerate(members)
    }
    return members, cosines


async def seed_near_dups(
    project: uuid.UUID, *, space_key: str, item_keys: Sequence[int], frame_model_key: str
) -> dict[str, int]:
    """The product's default near-duplicate profile, then one current item-level run holding the groups of
    :func:`seed_plan.near_dup_groups` (groups of 2 to 5, about 5 % of the items)."""
    from src.db.repos import near_dup as repo
    from src.db.session import async_session_factory, project_tx
    from src.domain import near_dup as rules
    from src.services.near_duplicates import profiles

    factory = async_session_factory()
    async with factory() as session, project_tx(session, project):
        await profiles.seed_default_profile(session, project, frame_model_key)
        profile = await profiles.active_profile(session, project)
    layout = plan.near_dup_groups(len(item_keys))
    async with factory() as session, project_tx(session, project):
        run_id = await repo.start_run(
            session,
            project_id=project,
            level='item',
            mode='full',
            job_id=None,
            started_at=dt.datetime.now(dt.UTC),
            parent_run_id=None,
            profile=(profile.config_id, profile.revision),
            params={'dedup_cosine': NEAR_DUP_COSINE},
            space=space_key,
            algorithm_version=rules.ALGORITHM_VERSION,
        )
        lineages = await repo.new_ids(session, len(layout))
        groups: list[Any] = []
        for lineage, (first, size) in zip(lineages, layout, strict=True):
            members, cosines = near_dup_members(item_keys, first, size)
            groups.append(
                repo.GroupToWrite(
                    lineage_id=lineage,
                    representative_id=members[0],
                    members=members,
                    cosine_to_rep=cosines,
                    min_edge_cosine=min(cosines.values()),
                    min_cosine_to_rep=min(cosines.values()),
                )
            )
        await repo.write_groups(session, run_id, 'dedup', groups)
        run = await repo.get_run(session, run_id)
        if run is None:
            msg = 'the near-duplicate run just written is not there'
            raise RuntimeError(msg)
        sizes = [len(g.members) for g in groups]
        counters = {
            'members_scored': len(item_keys),
            'dedup_groups': len(groups),
            'leak_groups': 0,
            'grouped_members': sum(sizes),
            'largest_group': max(sizes, default=0),
            'oversized_split': 0,
        }
        await repo.flip_current(session, run, counters)
    return counters


async def seed_holdout(slug: str, *, percent: float = plan.HOLDOUT_PERCENT) -> dict[str, Any]:
    """Freeze the holdout with the product's service (a per-class share of the validated items, the near-duplicates of
    the selection joining it). Binds the project for this process first. A project too small to select anything
    reports the product's refusal instead of a freeze."""
    from src.db.session import async_session_factory
    from src.services.curation.holdout_freeze import EmptyHoldoutCohortError, freeze_test_holdout
    from src.services.projects.script_binding import abind_script_project

    await abind_script_project(slug)
    async with async_session_factory()() as session:
        try:
            result = await freeze_test_holdout(session, percent=percent, force=False)
        except EmptyHoldoutCohortError as exc:
            return {'frozen': 0, 'refused': str(exc)}
    return {
        'frozen': result.n_frozen,
        'moved_by_near_dup': result.moved_by_near_dup,
        'classes_covered': result.n_classes_covered,
        'percent': result.percent,
    }
