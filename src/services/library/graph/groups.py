"""The stage ``groups`` of the graph build: the social groups of the library (``knowledge_graph_plan.md`` 7.6, 11).

The graph is the persons present on enough days, joined by the stored ``with`` weights. Its communities come from
seeded hierarchical Leiden (Traag, Waltman and van Eck, "From Louvain to Leiden", Scientific Reports 9:5233,
https://doi.org/10.1038/s41598-019-41695-z), run by ``graspologic_native.hierarchical_leiden`` (MIT, pinned 1.3.1):
the README (https://github.com/graspologic-org/graspologic-native) names the package and leaves the call to the
function's own docstring, which says a cluster with ``>= max_cluster_size`` members is isolated and split again, that
``seed`` makes runs over the same network and parameters give the same result, and that each returned
``HierarchicalCluster`` carries ``node``, ``cluster``, ``level``, ``parent_cluster`` and ``is_final_cluster``
(https://graspologic-org.github.io/graspologic/reference/reference/partition.html describes the same result for
graspologic's wrapper). The edges are therefore handed over in one fixed order and the seed is a constant.

Because a cluster of ``max_cluster_size`` members is already split, the call gets ``group_max_size + 1``: a group of
exactly the largest size is a final cluster. A cluster the algorithm cannot split below that size is no group.

The stage writes ``member`` (group to person) and ``gathered_at`` (group to event) through the one relation writer,
the group entities and their details, and removes a stored group nothing continues unless a person's claim keeps it
alive. Persons under a ``block`` or ``hide`` rule are never nodes, so no group, member row or gathering names them.
The reads and the Leiden run come first, in their own transaction; every write is in one second transaction, so a killed
build leaves nothing half written and the stage starts again.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import TYPE_CHECKING, Final

import graspologic_native

from src.db.repos import graph_entities, graph_reads, graph_relations, library_events
from src.db.repos.entities import lock_entities
from src.db.session import async_session_factory, project_tx
from src.domain import graph_groups as gg
from src.domain.graph_model import StageResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.graph_entities import StoredGroup
    from src.domain.graph_model import Relation
    from src.services.library.graph.stages import StageContext

GROUPS_VERSION: Final = '1'
SEED: Final = 20_261_204
"""The fixed seed of the Leiden run: the same graph gives the same groups."""
RESOLUTION: Final = 1.0
WITH_PAGE: Final = 2_000
"""Source keys per page when the stored ``with`` rows are read."""
STORED_PAGE: Final = 5_000
"""Source keys per page when the stored ``member`` and ``gathered_at`` rows are read."""
PERSONS_PER_READ: Final = 500
"""Persons per read of their ``present_at`` rows."""
_NOTHING: Final = StageResult(0, 0, 0)


def cluster(edges: Sequence[tuple[str, str, float]], *, max_size: int) -> list[gg.Cluster]:
    """The final clusters of 2 to ``max_size`` members of the graph, by seeded hierarchical Leiden (blocking
    work: run it in a thread)."""
    if not edges:
        return []
    found = graspologic_native.hierarchical_leiden(
        list(edges),
        resolution=RESOLUTION,
        max_cluster_size=max_size + 1,
        seed=SEED,
    )
    return gg.final_clusters(
        ((c.node, c.cluster, c.level, c.is_final_cluster) for c in found), max_size=max_size
    )


def _rules(ctx: StageContext) -> gg.GroupRules:
    p = ctx.profile
    return gg.GroupRules(
        p.group_min_person_days, p.group_min_days, p.group_min_span_days, p.group_max_size
    )


async def _with_pairs(session: AsyncSession, project: uuid.UUID) -> list[tuple[int, int, float]]:
    pairs: list[tuple[int, int, float]] = []
    after = 0
    while page := await graph_reads.with_page(session, project, after, WITH_PAGE):
        pairs.extend((e.src, e.dst, e.weight) for e in page)
        after = page[-1].src
    return pairs


async def _stored_rows(
    session: AsyncSession, project: uuid.UUID, relation: str
) -> list[tuple[int, int]]:
    stored: list[tuple[int, int]] = []
    after = 0
    while page := await graph_relations.stored_chunk(
        session, project, relation, after, STORED_PAGE
    ):
        stored.extend(page)
        after = page[-1][0]
    return stored


async def _read_presence(
    session: AsyncSession,
    project: uuid.UUID,
    persons: Iterable[int],
    known: dict[int, list[gg.Presence]],
) -> None:
    """Add the ``present_at`` rows of the persons not read yet to ``known`` (every asked person gets an entry)."""
    missing = sorted(set(persons) - known.keys())
    for start in range(0, len(missing), PERSONS_PER_READ):
        chunk = missing[start : start + PERSONS_PER_READ]
        by_person: dict[int, list[gg.Presence]] = defaultdict(list)
        for row in await graph_reads.presence_of(session, project, chunk):
            by_person[row.person].append(row)
        known.update({p: by_person.get(p, []) for p in chunk})


async def _held(
    session: AsyncSession,
    ctx: StageContext,
    left: Sequence[StoredGroup],
    present: frozenset[int],
    rows: dict[int, list[gg.Presence]],
) -> tuple[list[tuple[int, gg.Group]], list[int]]:
    """Of the stored groups nothing continues: the ones a person touched (a name, a note) that keep at least two
    present members, as ``(entity key, group)``, and the keys of the rest that no person touched, to delete. A group
    a person touched with fewer than two present members stays as an entity with no members."""
    if not left:
        return [], []
    keys = [s.entity_key for s in left]
    await lock_entities(session, keys)
    pinned = await library_events.pinned_among(session, keys)
    held: list[tuple[int, gg.Group]] = []
    for stored in left:
        if stored.entity_key not in pinned:
            continue
        members = stored.members & present
        if len(members) >= 2:
            await _read_presence(session, ctx.project, members, rows)
            held.append(
                (stored.entity_key, gg.assess(gg.Cluster(frozenset(members), stored.level), rows))
            )
    return held, [k for k in keys if k not in pinned]


def _details(key: int, analyser_id: int, group: gg.Group) -> dict[str, object]:
    return {
        'entity_key': key,
        'analyser_id': analyser_id,
        'member_count': len(group.members),
        'n_gatherings': len(group.gatherings),
        'n_days': group.n_days,
        'first_at': group.first,
        'last_at': group.last,
        'level': group.level,
    }


async def groups(ctx: StageContext) -> StageResult:
    """``member`` and ``gathered_at`` rows, the group entities and their details; groups nothing continues are
    removed."""
    if ctx.cancelled():
        return _NOTHING
    rules = _rules(ctx)
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        days = await graph_reads.presence_days(session, ctx.project)
        pairs = await _with_pairs(session, ctx.project)
        stored = await graph_entities.groups(session, ctx.project)
    edges = gg.graph_edges(
        pairs, days, excluded=ctx.excluded, min_person_days=rules.min_person_days
    )
    clusters = await asyncio.to_thread(cluster, edges, max_size=rules.max_size)
    async with async_session_factory()() as session, project_tx(session, ctx.project):
        rows: dict[int, list[gg.Presence]] = {}
        await _read_presence(session, ctx.project, {p for c in clusters for p in c.members}, rows)
        kept = [
            g for c in clusters if gg.keeps(g := gg.assess(c, rows), rules, excluded=ctx.excluded)
        ]
        carried = gg.carry_over(
            {s.entity_key: s.members for s in stored}, [frozenset(g.members) for g in kept]
        )
        if ctx.cancelled():
            return _NOTHING
        left = [s for s in stored if s.entity_key not in set(carried.values())]
        present = frozenset(
            p for p, n in days.items() if n >= rules.min_person_days and p not in ctx.excluded
        )
        held, removable = await _held(session, ctx, left, present, rows)
        fresh = [i for i in range(len(kept)) if i not in carried]
        made = await graph_entities.create_groups(
            session,
            ctx.project,
            ctx.analyser_id,
            [gg.machine_name(len(kept[i].members)) for i in fresh],
        )
        keys = {**carried, **dict(zip(fresh, made, strict=True))}
        placed = sorted([(keys[i], g) for i, g in enumerate(kept)] + held, key=lambda kg: kg[0])
        written = await graph_entities.write_group_details(
            session, ctx.project, [_details(k, ctx.analyser_id, g) for k, g in placed]
        )
        members: list[Relation] = [r for k, g in placed for r in gg.member_relations(k, g)]
        gathered: list[Relation] = [r for k, g in placed for r in gg.gathered_relations(k, g)]
        total = StageResult(written, 0, 0)
        for relation, wanted in ((gg.MEMBER, members), (gg.GATHERED_AT, gathered)):
            done = await graph_relations.write_diff(
                session,
                ctx.project,
                relation,
                ctx.analyser_id,
                ctx.today,
                wanted,
                await _stored_rows(session, ctx.project, relation),
            )
            total = StageResult(
                total.written + done.written,
                total.deleted + done.deleted,
                total.unchanged + done.unchanged,
            )
        await library_events.delete_entities(session, ctx.project, sorted(removable))
    return StageResult(total.written, total.deleted + len(removable), total.unchanged)
