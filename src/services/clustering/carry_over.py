"""Cluster identity carry-over for one run (research clustering plan 5.1).

A new run's clusters are matched to the parent partition's by member Jaccard with Hungarian
assignment (``src.domain.group_lineage``); a matched cluster keeps its ``cluster_uid``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import cluster_partitions
from src.domain.group_lineage import match_groups
from src.services.clustering.partitions import ClusterLineage, mint_uids


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class CarryOver:
    uid_of_label: dict[int, uuid.UUID]
    """The identity of every fitted cluster (label >= 0)."""
    lineage: dict[uuid.UUID, ClusterLineage]
    stability: float
    """Share of the parent's clusters whose identity a new cluster inherited."""
    counts: dict[str, int]
    """Parent clusters by what became of them, plus ``new`` and ``dropped``."""


async def parent_memberships(
    session: AsyncSession, parent_partition_id: uuid.UUID
) -> dict[uuid.UUID, set[int]]:
    rows = await cluster_partitions.memberships(session, parent_partition_id)
    out: dict[uuid.UUID, set[int]] = defaultdict(set)
    for uid, key in rows:
        out[uid].add(key)
    return out


def _group_by_label(keys: Sequence[int], labels: Sequence[int]) -> dict[int, list[int]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for key, label in zip(keys, labels, strict=True):
        if label >= 0:
            groups[int(label)].append(key)
    return groups


async def carry_over(
    session: AsyncSession,
    *,
    keys: Sequence[int],
    labels: Sequence[int],
    parent_partition_id: uuid.UUID | None,
) -> CarryOver:
    """Identities for the fitted clusters (``labels`` >= 0; -1 is unassigned)."""
    new_groups = _group_by_label(keys, labels)
    old_groups: Mapping[uuid.UUID, set[int]] = (
        await parent_memberships(session, parent_partition_id) if parent_partition_id else {}
    )
    result = match_groups(old_groups, new_groups)
    fresh = [label for label, lin in result.by_new.items() if lin.inherited is None]
    minted = iter(await mint_uids(session, len(fresh)))
    uid_of_label: dict[int, uuid.UUID] = {}
    lineage: dict[uuid.UUID, ClusterLineage] = {}
    for label, lin in result.by_new.items():
        inherited = lin.inherited
        uid = inherited if inherited is not None else next(minted)
        uid_of_label[int(label)] = uid
        lineage[uid] = ClusterLineage(lin.transition, tuple(lin.predecessors))
    inheriting = {lin.inherited for lin in result.by_new.values() if lin.inherited is not None}
    counts = {
        'parent_clusters': len(old_groups),
        'inherited': len(inheriting),
        'new': sum(1 for lin in result.by_new.values() if lin.transition == 'new'),
        'split': sum(1 for lin in result.by_new.values() if lin.transition == 'split'),
        'merged': sum(1 for lin in result.by_new.values() if lin.transition == 'merged'),
        'dropped': len(result.dropped),
    }
    stability = len(inheriting) / len(old_groups) if old_groups else 1.0
    return CarryOver(uid_of_label, lineage, stability, counts)
