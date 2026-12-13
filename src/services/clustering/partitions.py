"""``record_partition``: write one immutable partition in one transaction (plan 5.1).

The partition, its clusters, their identities and every membership are written in the caller's
scoped transaction and the partition is marked ``ready`` last, so a crash leaves nothing behind.
Memberships go in with ``COPY`` (https://www.psycopg.org/psycopg3/docs/basic/copy.html) through a
temporary table, the only way a 1M-row snapshot stays a matter of seconds under row-level security. Identities are supplied by the caller: a carried
identity keeps its uid (``carry_over``), a new one is minted by ``mint_uids`` (the database's ``uuidv7()``).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from src.db.repos import cluster_partitions
from src.domain import clustering_vocab as vocab


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.embedding_spaces import ResolvedSpace

UNASSIGNED = 'unassigned'


class PartitionError(ValueError):
    """The members or the record break a rule of the partition tables."""


@dataclass(frozen=True)
class PartitionSpace:
    """The vector space a partition was fitted in; a calibration is valid for exactly one."""

    embedding_field: str
    embedding_model: str
    preprocess_id: str

    @classmethod
    def of(cls, space: ResolvedSpace) -> PartitionSpace:
        """The registry's space: its key names the model version and the preprocessing."""
        return cls(
            embedding_field=space.vector_field,
            embedding_model=f'{space.model_key}@v{space.model_version}',
            preprocess_id=space.space_key,
        )


@dataclass(frozen=True)
class PartitionMember:
    subject_key: int
    """An ``item_key`` or a ``box_key`` by the partition's ``target``."""
    cluster_uid: uuid.UUID | None
    state: str = 'assigned'
    score: float | None = None
    margin: float | None = None


@dataclass(frozen=True)
class ClusterLineage:
    """How one cluster of the partition descends from the parent's (``carry_over``)."""

    transition: str = 'new'
    predecessor_uids: tuple[uuid.UUID, ...] = ()


@dataclass(frozen=True)
class PartitionRecord:
    """Provenance and measurements that are not part of the fixed ``record_partition`` call."""

    method_version: str = '1'
    profile: tuple[uuid.UUID, int] | None = None
    calibration_id: uuid.UUID | None = None
    pool_filter: Mapping[str, Any] = field(default_factory=dict)
    input_digest: str = ''
    seed: int = 0
    backend: str = 'cpu'
    backend_detail: Mapping[str, Any] = field(default_factory=dict)
    parent_partition_id: uuid.UUID | None = None
    job_id: uuid.UUID | None = None
    created_by: str = 'system'
    metrics: Mapping[str, Any] = field(default_factory=dict)
    diff: Mapping[str, Any] | None = None
    stage_durations: Mapping[str, Any] = field(default_factory=dict)
    lineage: Mapping[uuid.UUID, ClusterLineage] = field(default_factory=dict)
    prototypes: Mapping[uuid.UUID, Sequence[Mapping[str, Any]]] = field(default_factory=dict)
    dispersion: Mapping[uuid.UUID, float] = field(default_factory=dict)


@dataclass(frozen=True)
class _Cluster:
    uid: uuid.UUID
    size: int
    first_key: int


def _validate(members: Sequence[PartitionMember]) -> None:
    seen: set[int] = set()
    for member in members:
        if member.state not in vocab.MEMBERSHIP_STATES:
            raise PartitionError(f'unknown membership state {member.state!r}')
        if (member.state == UNASSIGNED) != (member.cluster_uid is None):
            raise PartitionError(f'{member.subject_key}: unassigned iff no cluster')
        if member.subject_key in seen:
            raise PartitionError(f'{member.subject_key} is a member twice')
        seen.add(member.subject_key)


def _clusters(members: Sequence[PartitionMember]) -> list[_Cluster]:
    """Largest first, then by smallest member key: the order of the UI numbers."""
    sizes: Counter[uuid.UUID] = Counter()
    first: dict[uuid.UUID, int] = {}
    for member in members:
        if member.cluster_uid is None:
            continue
        sizes[member.cluster_uid] += 1
        if member.cluster_uid not in first or member.subject_key < first[member.cluster_uid]:
            first[member.cluster_uid] = member.subject_key
    return sorted(
        (_Cluster(uid, n, first[uid]) for uid, n in sizes.items()),
        key=lambda c: (-c.size, c.first_key),
    )


async def _insert_partition(
    session: AsyncSession,
    *,
    project: uuid.UUID,
    target: str,
    level: str,
    space: PartitionSpace,
    method: str,
    params: Mapping[str, Any],
    members: Sequence[PartitionMember],
    clusters: Sequence[_Cluster],
    record: PartitionRecord,
) -> uuid.UUID:
    config_id, revision = record.profile or (None, None)
    counts = Counter(m.state for m in members)
    return await cluster_partitions.insert_partition(
        session,
        {
            'project': project,
            'target': target,
            'level': level,
            'field': space.embedding_field,
            'model': space.embedding_model,
            'preprocess': space.preprocess_id,
            'method': method,
            'method_version': record.method_version,
            'config_id': config_id,
            'revision': revision,
            'params': json.dumps(params),
            'calibration': record.calibration_id,
            'pool_filter': json.dumps(record.pool_filter),
            'digest': record.input_digest,
            'seed': record.seed,
            'backend': record.backend,
            'backend_detail': json.dumps(record.backend_detail),
            'parent': record.parent_partition_id,
            'job': record.job_id,
            'n_items': len(members),
            'n_clusters': len(clusters),
            'n_review': counts['review'],
            'n_unassigned': counts[UNASSIGNED],
            'metrics': json.dumps(record.metrics),
            'diff': None if record.diff is None else json.dumps(record.diff),
            'durations': json.dumps(record.stage_durations),
            'created_by': record.created_by,
        },
    )


async def _insert_clusters(
    session: AsyncSession,
    *,
    partition_id: uuid.UUID,
    project: uuid.UUID,
    target: str,
    level: str,
    clusters: Sequence[_Cluster],
    record: PartitionRecord,
) -> None:
    if not clusters:
        return
    await cluster_partitions.insert_identities(
        session,
        {
            'project': project,
            'target': target,
            'level': level,
            'partition': partition_id,
            'uids': [c.uid for c in clusters],
        },
    )
    rows = []
    for number, cluster in enumerate(clusters, start=1):
        lineage = record.lineage.get(cluster.uid, ClusterLineage())
        parent = lineage.predecessor_uids[0] if lineage.transition == 'split' else None
        rows.append(
            {
                'partition': partition_id,
                'uid': cluster.uid,
                'project': project,
                'display_no': number,
                'parent': parent,
                'transition': lineage.transition,
                'predecessors': list(lineage.predecessor_uids),
                'size': cluster.size,
                'dispersion': record.dispersion.get(cluster.uid),
                'prototypes': json.dumps(list(record.prototypes.get(cluster.uid, ()))),
            }
        )
    await cluster_partitions.insert_partition_clusters(session, rows)


async def _copy_memberships(
    session: AsyncSession,
    partition_id: uuid.UUID,
    project: uuid.UUID,
    members: Iterable[PartitionMember],
) -> None:
    rows = ((m.subject_key, m.cluster_uid, m.state, m.score, m.margin) for m in members)
    await cluster_partitions.copy_memberships(session, partition_id, project, rows)


async def mint_uids(session: AsyncSession, count: int) -> list[uuid.UUID]:
    """``count`` fresh cluster identities from the database's ``uuidv7()`` (time-ordered)."""
    if count <= 0:
        return []
    return await cluster_partitions.mint_uuids(session, count)


async def record_partition(
    session: AsyncSession,
    *,
    project: uuid.UUID,
    target: str,
    level: str,
    space: PartitionSpace | ResolvedSpace,
    method: str,
    params: Mapping[str, Any],
    members: Sequence[PartitionMember],
    record: PartitionRecord | None = None,
) -> uuid.UUID:
    """Write a partition, its clusters and memberships; return its id, status ``ready``.

    The caller's scope decides what the row-level policy lets through; a mismatch raises.
    """
    if not isinstance(space, PartitionSpace):
        space = PartitionSpace.of(space)
    record = record or PartitionRecord()
    _validate(members)
    clusters = _clusters(members)
    partition_id = await _insert_partition(
        session,
        project=project,
        target=target,
        level=level,
        space=space,
        method=method,
        params=params,
        members=members,
        clusters=clusters,
        record=record,
    )
    await _insert_clusters(
        session,
        partition_id=partition_id,
        project=project,
        target=target,
        level=level,
        clusters=clusters,
        record=record,
    )
    await _copy_memberships(session, partition_id, project, members)
    await cluster_partitions.mark_ready(session, partition_id)
    return partition_id


__all__ = [
    'ClusterLineage',
    'PartitionError',
    'PartitionMember',
    'PartitionRecord',
    'PartitionRow',
    'PartitionSpace',
    'get_partition',
    'list_partitions',
    'mint_uids',
    'record_partition',
]


@dataclass(frozen=True)
class PartitionRow:
    id: uuid.UUID
    target: str
    level: str
    embedding_field: str
    method: str
    status: str
    n_items: int | None
    n_clusters: int | None
    n_review: int | None
    n_unassigned: int | None
    metrics: Mapping[str, Any]
    diff: Mapping[str, Any] | None
    created_at: str
    parent_partition_id: uuid.UUID | None
    serving: bool
    serving_revision: int | None
    filling: bool


async def list_partitions(
    session: AsyncSession, *, target: str | None = None, limit: int = 50
) -> list[PartitionRow]:
    """The project's partitions, newest first (the session's scope limits it to one project)."""
    rows = await cluster_partitions.select_partitions(session, target=target, limit=limit)
    return [PartitionRow(*row) for row in rows]


async def get_partition(session: AsyncSession, partition_id: uuid.UUID) -> PartitionRow | None:
    row = await cluster_partitions.select_partition(session, partition_id)
    return None if row is None else PartitionRow(*row)


async def display_numbers(session: AsyncSession, cluster_uids: Sequence[str]) -> dict[str, int]:
    """The display number each serving partition gives these clusters (the session's scope limits
    it to one project); a uid no serving partition holds is absent."""
    if not cluster_uids:
        return {}
    return await cluster_partitions.display_numbers(session, cluster_uids)
