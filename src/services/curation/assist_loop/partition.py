"""The loop's pinned partition: what the roots are, who is in them, and the snapshot.

The loop's clusters are the serving partition's (research clustering plan 7.2). A root is one
cluster of the partition the run pinned: named by its stable ``cluster_uid`` and, in node paths and
on the wire, by the ``display_no`` the cluster cards show (``r<display_no>``; the number names a
cluster only within one partition, which is why the run pins the partition id). The partition
and its cluster list are read from PostgreSQL, where a partition is immutable once ready; the
members and their class state are read from the record (``cluster_memberships`` of the pinned
partition joined to ``item_state``, :mod:`src.db.repos.loop_partition_reads`). Only ``assigned``
members are in a root: a ``review`` member never propagates.

At start every root's members are snapshotted behind the storage seam with the lock-rule state
each had: the loop works on that pinned set, never on what the items say later. ``root_of`` is how it notices an item that has since moved to another cluster or been
re-projected by another partition.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

from src.db.repos import loop_partition_reads as reads
from src.db.repos.items import item_keys_by_crop_id
from src.domain.loop_tree import root_path
from src.services.clustering.assign import serving_partition_id
from src.services.curation.assist.scope import membership_digest


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from contextlib import AbstractAsyncContextManager

    from sqlalchemy.ext.asyncio import AsyncSession

MemberStateName = Literal['eligible', 'locked', 'holdout', 'excluded']
type SessionFactory = Callable[[], AbstractAsyncContextManager[AsyncSession]]
"""Opens a session scoped to the run's project (the job's ``ctx.session``, or a route's
``project_tx``)."""
ASSIGNED = reads.ASSIGNED
PINNED_KIND = 'serving_partition'


class NoServingPartitionError(RuntimeError):
    """The project serves no partition of the target: there are no clusters to work on."""


@dataclass(frozen=True)
class PartitionScope:
    cluster_uids: Sequence[str] | None
    """``None`` = every cluster of the partition."""
    min_root_size: int


@dataclass(frozen=True)
class RootSize:
    """A candidate root counted in the store, without reading its members."""

    cluster_uid: str
    display_no: int
    members: int
    eligible: int
    """Members the loop could ask about and write (the snapshot's ``eligible`` ones)."""

    @property
    def key(self) -> str:
        return root_path(self.display_no)


@dataclass(frozen=True)
class MemberState:
    crop_id: str
    state: MemberStateName
    """``eligible`` may be asked and written; the others never are (a locked member is
    ground truth for the veto)."""
    class_name: str | None
    truth: bool
    """A class a person or a validated import set: ground truth for the veto. A class
    validated by an automated writer is locked but is not evidence."""


@dataclass(frozen=True)
class RootRef:
    display_no: int
    cluster_uid: str
    version: str
    """Digest of the member ids: equal members, equal version."""
    members: list[MemberState]
    """Every member at snapshot time, sorted by id."""

    @property
    def key(self) -> str:
        return root_path(self.display_no)

    @property
    def member_ids(self) -> list[str]:
        return [m.crop_id for m in self.members]

    @property
    def eligible_ids(self) -> list[str]:
        return [m.crop_id for m in self.members if m.state == 'eligible']


class RootReader(Protocol):
    async def pin(self) -> uuid.UUID:
        """Pin the serving partition for this run; its id."""
        ...

    async def survey(self, scope: PartitionScope) -> list[RootSize]:
        """The roots of ``scope`` with their sizes (what a plan shows); reads no members."""
        ...

    async def snapshots(self, scope: PartitionScope) -> list[RootRef]: ...

    async def root_of(self, ids: Sequence[str]) -> dict[str, str]:
        """Root key each id belongs to now; an id in no root is absent."""
        ...


@dataclass(frozen=True)
class ClusterRoot:
    """One cluster of a partition, as the loop sees a root."""

    partition_id: uuid.UUID
    cluster_uid: uuid.UUID
    size: int
    display_no: int


def member_state(row: reads.MemberRow) -> MemberState:
    """The member as the lock rule sees it: the holdout and the set-aside are never touched, a class
    a person or a validated import set (or any writer validated) is locked, the rest is eligible."""
    state: MemberStateName
    if row.holdout:
        state = 'holdout'
    elif row.excluded:
        state = 'excluded'
    elif row.class_locked or row.class_validated:
        state = 'locked'
    else:
        state = 'eligible'
    return MemberState(
        crop_id=row.crop_id,
        state=state,
        class_name=row.class_name or None,
        truth=state == 'locked' and row.class_locked,
    )


class PartitionReader:
    """The loop's reader of the serving partition.

    A reader is bound to one project and target and, once :meth:`pin` has run (or a resumed
    slice built it with :meth:`for_run`), to one partition: every later read is of that
    partition, whatever the project serves by then.
    """

    def __init__(
        self,
        sessions: SessionFactory,
        *,
        project: uuid.UUID,
        target: str = 'item',
        partition_id: uuid.UUID | None = None,
    ) -> None:
        self._sessions = sessions
        self._project = project
        self._target = target
        self.partition_id = partition_id
        self._display: dict[str, int] | None = None

    @classmethod
    def for_run(
        cls,
        sessions: SessionFactory,
        *,
        project: uuid.UUID,
        pinned: Mapping[str, Any],
        target: str = 'item',
    ) -> PartitionReader:
        """The reader of a run: bound to the partition its first slice pinned, if it has run."""
        found = (pinned.get('partition') or {}).get('partition_id')
        return cls(
            sessions,
            project=project,
            target=target,
            partition_id=None if found is None else uuid.UUID(str(found)),
        )

    @staticmethod
    async def roots(
        session: AsyncSession,
        *,
        project: uuid.UUID,
        target: str,
        partition_id: uuid.UUID | None = None,
    ) -> list[ClusterRoot]:
        """The clusters of ``partition_id`` (default: the serving partition of ``target``, class
        level), in display order."""
        if partition_id is None:
            partition_id = await serving_partition_id(session, project=project, target=target)
        if partition_id is None:
            return []
        return [
            ClusterRoot(partition_id, r.cluster_uid, r.size, r.display_no)
            for r in await reads.partition_roots(session, partition_id)
        ]

    async def pin(self) -> uuid.UUID:
        async with self._sessions() as session:
            found = await serving_partition_id(session, project=self._project, target=self._target)
        if found is None:
            msg = f'the project serves no {self._target} partition: run clustering first'
            raise NoServingPartitionError(msg)
        self.partition_id = found
        self._display = None
        return found

    def _pinned(self) -> uuid.UUID:
        if self.partition_id is None:
            msg = 'the reader has no pinned partition'
            raise RuntimeError(msg)
        return self.partition_id

    async def _display_nos(self) -> dict[str, int]:
        """Display number of each cluster uid of the pinned partition (immutable once ready,
        so read once)."""
        if self._display is None:
            partition_id = self._pinned()
            async with self._sessions() as session:
                clusters = await self.roots(
                    session, project=self._project, target=self._target, partition_id=partition_id
                )
            self._display = {str(c.cluster_uid): c.display_no for c in clusters}
        return self._display

    async def survey(self, scope: PartitionScope) -> list[RootSize]:
        display = await self._display_nos()
        wanted = (
            None
            if scope.cluster_uids is None
            else [uuid.UUID(u) for u in scope.cluster_uids if str(u) in display]
        )
        if wanted is not None and not wanted:
            return []
        async with self._sessions() as session:
            counts = await reads.survey_roots(
                session, self._project, self._pinned(), cluster_uids=wanted
            )
        sizes = [
            RootSize(str(c.cluster_uid), display[str(c.cluster_uid)], c.members, c.eligible)
            for c in counts
            if str(c.cluster_uid) in display
        ]
        return sorted(
            (s for s in sizes if s.members >= scope.min_root_size), key=lambda s: s.display_no
        )

    async def _snapshot(self, size: RootSize) -> RootRef:
        async with self._sessions() as session:
            found = await reads.root_members(
                session, self._project, self._pinned(), uuid.UUID(size.cluster_uid)
            )
        members = sorted((member_state(row) for row in found), key=lambda m: m.crop_id)
        return RootRef(
            display_no=size.display_no,
            cluster_uid=size.cluster_uid,
            version=membership_digest([m.crop_id for m in members]),
            members=members,
        )

    async def snapshots(self, scope: PartitionScope) -> list[RootRef]:
        return [await self._snapshot(size) for size in await self.survey(scope)]

    async def root_of(self, ids: Sequence[str]) -> dict[str, str]:
        partition_id = self._pinned()
        display = await self._display_nos()
        async with self._sessions() as session:
            keys = await item_keys_by_crop_id(session, self._project, ids)
            placed = await reads.member_roots(session, partition_id, list(keys.values()))
        key_to_wire = {key: crop_id for crop_id, key in keys.items()}
        return {
            key_to_wire[key]: root_path(display[str(uid)])
            for key, uid in placed.items()
            if str(uid) in display
        }


__all__ = [
    'ASSIGNED',
    'PINNED_KIND',
    'ClusterRoot',
    'MemberState',
    'NoServingPartitionError',
    'PartitionReader',
    'PartitionScope',
    'RootReader',
    'RootRef',
    'RootSize',
    'SessionFactory',
    'member_state',
]
