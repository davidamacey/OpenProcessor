"""The incremental path: claim pending members, re-score them, regroup only what they touch.

Components are closed under the edges: the members of the claimed members' current groups, their
new neighbours, and (by repeating the edge read until nothing new appears) every member joined to
them. Groups untouched by that set are copied into the new run unchanged (same lineage), so an
incremental run equals a full build on the same state for the components it touched.

A pending member whose vector is gone is not an error when its reason is ``deleted``; for any
other reason it is counted, its edges are dropped, and its pending row stays so the next tick
retries it until its row is older than ``MISSING_MAX_AGE``: then the row is dropped and the id
is reported in ``RescoreOutcome.expired`` (a terminal "missing", not a retry every tick forever).
The run is written only when every claimed row was handled or kept.

The core level (no project, no build step) starts from the pending rows: with no current run the
first pass is a ``full`` run over the claimed members and what they join; a project level
refuses to start incrementally.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import (
    duplicate_verdicts as verdicts,
    near_dup as repo,
    near_dup_pending as pending_repo,
)
from src.db.repos.vector_search import knn_by_keys
from src.domain import near_dup as rules
from src.domain.embedding_spaces import Target
from src.domain.near_dup import order_pair
from src.services.near_duplicates import candidates
from src.services.near_duplicates.grouping import copied, group_edges, with_lineage
from src.services.near_duplicates.runs import Env, RunSummary, write_and_flip
from src.services.near_duplicates.vectors import MemberDoc, fetch_members, project_source


if TYPE_CHECKING:
    from collections.abc import Mapping

    from src.services.near_duplicates.runs import CoreSource

CLAIM_BATCH = 5000
MISSING_MAX_AGE = dt.timedelta(hours=24)


class NoCurrentRunError(RuntimeError):
    """An incremental run needs a parent: the level must be built in full first."""


@dataclass(frozen=True)
class RescoreOutcome:
    summary: RunSummary | None
    claimed: int
    missing_vectors: int
    regrouped: frozenset[int] = frozenset()
    """The member keys whose groups were recomputed (the claimed ones and everything joined to them)."""
    expired: tuple[str, ...] = ()
    """The wire (core: image) ids of pending members dropped for staying without a vector past
    ``MISSING_MAX_AGE``."""


async def _leak_partitions(env: Env) -> dict[int, list[int]]:
    """Item level: each photo key mapped to the photo keys of its current image ``leak`` group."""
    async with env.scope() as session:
        run = await repo.current_run(session, env.project_id, 'image')
        groups = [] if run is None else await repo.load_groups(session, run.id, 'leak')
    return {photo: list(g.members) for g in groups for photo in g.members}


async def _core_edges(
    env: Env, core: CoreSource, members: Mapping[int, MemberDoc]
) -> list[tuple[int, int, float]]:
    """The core level's kNN in the core global index, by image id, back to content keys at the
    boundary (a neighbour with no content row cannot be stored and is left out)."""
    async with env.scope() as session:
        image_ids = await repo.core_image_ids(session, members)
    found = await candidates.knn_edges(
        core.client,
        index=core.index,
        field=core.field,
        members={image_ids[m]: d.vector for m, d in members.items() if m in image_ids},
        k=env.plan.k,
        min_cosine=env.plan.lowest_cut,
    )
    async with env.scope() as session:
        keys = await repo.core_keys(session, {i for a, b, _ in found for i in (a, b)})
    return sorted(
        (*order_pair(keys[a], keys[b]), s) for a, b, s in found if a in keys and b in keys
    )


async def _item_edges(env: Env, members: Mapping[int, MemberDoc]) -> list[tuple[int, int, float]]:
    """Item level: each claimed item's neighbours inside its photo's image leak group, one
    statement per group (an item whose photo is in no leak group has no candidate)."""
    project, table, _dim = project_source(env)
    partitions = await _leak_partitions(env)
    by_group: dict[tuple[int, ...], list[int]] = {}
    for key, doc in members.items():
        group = partitions.get(doc.photo_key) if doc.photo_key is not None else None
        if group is not None:
            by_group.setdefault(tuple(sorted(group)), []).append(key)
    edges: list[tuple[int, int, float]] = []
    async with env.scope() as session:
        for scope, keys in sorted(by_group.items()):
            found = await knn_by_keys(
                session, project, table=table, keys=keys, k=env.plan.k, target=Target.ITEM,
                scope=scope, same_class=env.plan.same_detector_class,
            )  # fmt: skip
            edges.extend(candidates.neighbour_edges(found, env.plan.lowest_cut))
    return sorted(set(edges))


async def _new_edges(env: Env, members: Mapping[int, MemberDoc]) -> list[tuple[int, int, float]]:
    if not members:
        return []
    if env.core is not None:
        return await _core_edges(env, env.core, members)
    if env.plan.is_item:
        return await _item_edges(env, members)
    project, table, _dim = project_source(env)
    async with env.scope() as session:
        found = await knn_by_keys(
            session, project, table=table, keys=sorted(members), k=env.plan.k, target=Target.FRAME
        )
    return candidates.neighbour_edges(found, env.plan.lowest_cut)


async def _closure(
    env: Env, seeds: set[int], decisions: Mapping[tuple[int, int], str]
) -> tuple[set[int], list[tuple[int, int, float]]]:
    """The members reachable from ``seeds`` over stored edges and ``same`` decisions."""
    reached = set(seeds)
    frontier = set(seeds)
    edges: dict[tuple[int, int], float] = {}
    while frontier:
        async with env.scope() as session:
            found = await repo.load_edges(
                session,
                env.project_id,
                env.plan.level,
                env.plan.space_key,
                min_score=env.plan.lowest_cut,
                touching=sorted(frontier),
            )
        edges.update(((a, b), s) for a, b, s in found)
        step = {n for a, b, _ in found for n in (a, b)}
        for (a, b), decision in decisions.items():
            if decision == 'same' and (a in frontier or b in frontier):
                step.update((a, b))
        frontier = step - reached
        reached |= frontier
    return reached, [(a, b, s) for (a, b), s in edges.items()]


async def _affected(
    env: Env,
    claimed: list[int],
    parent_groups: tuple[list[repo.StoredGroup], list[repo.StoredGroup]],
    decisions: Mapping[tuple[int, int], str],
) -> tuple[set[int], list[tuple[int, int, float]]]:
    """The members to regroup and every stored edge among them: claimed members, whole parent
    groups they touch, and everything joined to either, repeated until nothing new joins."""
    affected = set(claimed)
    while True:
        affected, edges = await _closure(env, affected, decisions)
        grown = set(affected)
        for groups in parent_groups:
            for group in _touching(groups, affected):
                grown.update(group.members)
        if grown == affected:
            return affected, edges
        affected = grown


def _touching(groups: list[repo.StoredGroup], nodes: set[int]) -> list[repo.StoredGroup]:
    return [g for g in groups if nodes.intersection(g.members)]


async def rescore(env: Env) -> RescoreOutcome:
    """One incremental pass over up to ``CLAIM_BATCH`` pending members of the level."""
    assert env.job_id is not None  # a rescore is always a job
    async with env.scope() as session:
        parent = await repo.current_run(session, env.project_id, env.plan.level)
        if parent is None and env.plan.level != rules.CORE:
            msg = f'the {env.plan.level} level has no current run; build it in full first'
            raise NoCurrentRunError(msg)
        claimed = await pending_repo.claim_pending(
            session, env.project_id, env.plan.level, env.job_id, CLAIM_BATCH
        )
    if not claimed:
        return RescoreOutcome(None, 0, 0)
    claimed_ids = sorted(c.member_id for c in claimed)
    live = [c.member_id for c in claimed if c.reason != 'deleted']
    members = await fetch_members(env, live)
    gone = sorted(set(live) - members.keys())
    edges = await _new_edges(env, members)
    async with env.scope() as session:
        await repo.replace_edges(
            session, env.project_id, env.plan.level, env.plan.space_key, claimed_ids, edges
        )
        decisions = await verdicts.live_pairs(session, env.project_id, env.plan.level)
        parent_dedup = [] if parent is None else await repo.load_groups(session, parent.id, 'dedup')
        parent_leak = [] if parent is None else await repo.load_groups(session, parent.id, 'leak')
    affected, scoped_edges = await _affected(
        env, claimed_ids, (parent_dedup, parent_leak), decisions
    )
    grouped = await group_edges(
        env,
        scoped_edges,
        {p: d for p, d in decisions.items() if p[0] in affected or p[1] in affected},
        members,
    )
    split = len(grouped.dedup)
    async with env.scope() as session:
        fresh = await repo.new_ids(session, 2 * len(scoped_edges) + 2)
    dedup = with_lineage(grouped.dedup, _touching(parent_dedup, affected), fresh[:split])
    leak = with_lineage(grouped.leak, _touching(parent_leak, affected), fresh[split:])
    dedup += [copied(g) for g in parent_dedup if not affected.intersection(g.members)]
    leak += [copied(g) for g in parent_leak if not affected.intersection(g.members)]
    summary = await write_and_flip(
        env,
        mode='full' if parent is None else 'incremental',
        parent_run_id=None if parent is None else parent.id,
        dedup=dedup,
        leak=leak,
        scored=len(members),
        oversized=grouped.oversized_split,
    )
    async with env.scope() as session:
        await pending_repo.drain_claimed(
            session, env.job_id, [m for m in claimed_ids if m not in set(gone)]
        )
        expired = await pending_repo.expire_claimed(session, env.job_id, gone, MISSING_MAX_AGE)
        if env.project_id is None:
            named = await repo.core_image_ids(session, expired)
        else:
            named = await repo.member_wire_ids(session, env.project_id, env.plan.level, expired)
    return RescoreOutcome(
        summary, len(claimed_ids), len(gone), frozenset(affected), tuple(sorted(named.values()))
    )
