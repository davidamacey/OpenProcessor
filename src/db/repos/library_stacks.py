"""Reads and writes of the library's stacks: the dedup groups of the current image-level run.

A stack is one ``near_dup_groups`` row of purpose ``dedup`` and its ``near_dup_members`` (a member is a
``photo_key``). Every read of a person's view takes the conjuncts ``query.build`` made over
``photo_state s`` (the filter and the exclusion view) as ``where`` with their ``params``, so no stack
shows a photo the view leaves out, and its size counts only the photos shown. Statements, with the index
each one reads:

- ``stack_page``: groups of the run in the order of ``ix_near_dup_groups_run (run_id, purpose,
  member_count DESC, lineage_id)`` that hold at least two photos shown; each count is two probes of
  ``ix_near_dup_members_group`` joined to ``photo_state`` by its primary key.
- ``shown_tops``: the groups of one page by ``near_dup_groups`` primary key, their members by
  ``ix_near_dup_members_group``.
- ``group_of_lineage``: ``ix_near_dup_groups_lineage``; ``group_members``: ``ix_near_dup_members_group``.
- ``member_facts``: ``photo_state``, ``photos`` and ``photo_signals`` by primary key, ``faces`` by
  ``ix_faces_photo_key``, and with ``traits`` ``photo_face_traits`` by primary key (one probe per member, one
  statement per page of stacks).
- ``set_auto_tops``: one ``UPDATE`` per batch by the groups' primary key.
- ``groups_holding``, ``write_manual_group`` and ``delete_groups``: the groups of the named members by
  ``near_dup_members`` primary key, deleted by ``near_dup_groups`` primary key (their members cascade).
- ``groups_snapshot`` and ``put_groups_back``: the groups an edit replaced, read by their primary key
  and ``ix_near_dup_members_group`` and written again with their lineage ids (an undo).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.repos.near_dup import GroupToWrite, new_ids, write_groups
from src.db.rowcount import rows_affected
from src.domain.stack_pick import UNRANKED_REASONS


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE_SIZE_CAP = 500


@dataclass(frozen=True)
class GroupRow:
    group_id: uuid.UUID
    lineage_id: uuid.UUID
    member_count: int
    auto_top_key: int | None
    representative_id: int
    reason: str = 'near_copy'


@dataclass(frozen=True)
class ShownTop:
    """One group of a page: the photo that stands for it among those shown, whether a person picked
    it, and how many photos of the group are shown."""

    group_id: uuid.UUID
    photo_key: int
    picked: bool
    size: int


@dataclass(frozen=True)
class MemberFacts:
    """What the tiers read of one photo, as stored."""

    photo_key: int
    pixels: int
    taken: dt.datetime | None
    sharpness: float | None
    exposure: float | None
    face_sharpness: float | None
    face_side_px: int | None
    closed_faces: int | None
    """Main faces with closed eyes (``photo_face_traits``); ``None`` with no row, or when the counts were not read."""
    smiling_faces: int | None
    shown: bool
    """In the default list: not trashed, hidden or archived."""
    pick_group: uuid.UUID | None
    """The stack this photo was picked as the top of (``photo_state.stack_pick_group``)."""


@dataclass(frozen=True)
class GroupSnapshot:
    """A dedup group as the run held it: what a stack edit records so its undo can put it back."""

    lineage_id: uuid.UUID
    representative_id: int
    members: tuple[int, ...]
    cosines: tuple[float, ...]
    """``cosine_to_rep`` of each member, in the order of ``members``."""
    min_edge_cosine: float
    min_cosine_to_rep: float
    auto_top_key: int | None
    reason: str = 'near_copy'

    def to_json(self) -> dict[str, Any]:
        return {
            'lineage_id': str(self.lineage_id),
            'representative_id': self.representative_id,
            'members': list(self.members),
            'cosines': list(self.cosines),
            'min_edge_cosine': self.min_edge_cosine,
            'min_cosine_to_rep': self.min_cosine_to_rep,
            'auto_top_key': self.auto_top_key,
            'reason': self.reason,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> GroupSnapshot:
        return cls(
            uuid.UUID(raw['lineage_id']),
            int(raw['representative_id']),
            tuple(int(m) for m in raw['members']),
            tuple(float(c) for c in raw['cosines']),
            float(raw['min_edge_cosine']),
            float(raw['min_cosine_to_rep']),
            None if raw['auto_top_key'] is None else int(raw['auto_top_key']),
            raw.get('reason', 'near_copy'),
        )

    def to_write(self) -> GroupToWrite:
        return GroupToWrite(
            lineage_id=self.lineage_id,
            representative_id=self.representative_id,
            members=list(self.members),
            cosine_to_rep=dict(zip(self.members, self.cosines, strict=True)),
            min_edge_cosine=self.min_edge_cosine,
            min_cosine_to_rep=self.min_cosine_to_rep,
            auto_top_key=self.auto_top_key,
            reason=self.reason,
        )


def _rows(found: Any) -> list[Any]:
    return list(found.mappings())


async def stack_page(
    session: AsyncSession,
    run_id: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    after: tuple[int, uuid.UUID] | None,
    limit: int,
) -> list[GroupRow]:
    """Up to ``limit`` groups of the run after ``after`` (the last row's member count and lineage
    id), largest first, that hold at least two photos ``where`` keeps."""
    keyset = ''
    bound: dict[str, Any] = {**params, 'stk_run': run_id, 'stk_lim': min(limit, PAGE_SIZE_CAP + 1)}
    if after is not None:
        keyset = 'AND (g.member_count < :stk_mc OR (g.member_count = :stk_mc AND g.lineage_id > :stk_lid)) '
        bound |= {'stk_mc': after[0], 'stk_lid': after[1]}
    sql = (
        'SELECT g.id AS group_id, g.lineage_id, g.member_count, g.auto_top_key, g.representative_id, g.reason '  # nosec B608  constant fragments; values are bound
        "FROM near_dup_groups g WHERE g.run_id = :stk_run AND g.purpose = 'dedup' "
        f'{keyset}'
        'AND (SELECT count(*) FROM (SELECT 1 FROM near_dup_members nm '
        'JOIN photo_state s ON s.photo_key = nm.member_id '
        f'WHERE nm.group_id = g.id AND {" AND ".join(where)} LIMIT 2) v) = 2 '
        'ORDER BY g.member_count DESC, g.lineage_id LIMIT :stk_lim'
    )
    found = await session.execute(text(sql), bound)
    return [
        GroupRow(
            r.group_id, r.lineage_id, r.member_count, r.auto_top_key, r.representative_id, r.reason
        )
        for r in _rows(found)
    ]


async def count_stacks(
    session: AsyncSession,
    run_id: uuid.UUID,
    where: Sequence[str],
    params: Mapping[str, Any],
    cap: int,
) -> int:
    """How many groups of the run hold two photos ``where`` keeps, counted up to ``cap``."""
    sql = (
        'SELECT count(*) FROM (SELECT 1 FROM near_dup_groups g '  # nosec B608  constant fragments; values are bound
        "WHERE g.run_id = :stk_run AND g.purpose = 'dedup' "
        'AND (SELECT count(*) FROM (SELECT 1 FROM near_dup_members nm '
        'JOIN photo_state s ON s.photo_key = nm.member_id '
        f'WHERE nm.group_id = g.id AND {" AND ".join(where)} LIMIT 2) v) = 2 LIMIT :stk_cap) c'
    )
    found = await session.execute(text(sql), {**params, 'stk_run': run_id, 'stk_cap': cap})
    return int(found.scalar_one())


async def shown_tops(
    session: AsyncSession,
    group_ids: Sequence[uuid.UUID],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> dict[uuid.UUID, ShownTop]:
    """The photo that stands for each group among the photos ``where`` keeps: the person's pick, else
    the stored automatic top, else the representative, else the lowest key shown."""
    sql = (
        'SELECT DISTINCT ON (v.group_id) v.group_id, v.photo_key, v.picked, v.size FROM ('  # nosec B608  constant fragments; values are bound
        'SELECT nm.group_id, nm.member_id AS photo_key, '
        'COALESCE(s.stack_pick_group = g.lineage_id, false) AS picked, '
        'nm.member_id = COALESCE(g.auto_top_key, g.representative_id) AS auto, '
        'count(*) OVER (PARTITION BY nm.group_id) AS size '
        'FROM near_dup_members nm JOIN near_dup_groups g ON g.id = nm.group_id '
        'JOIN photo_state s ON s.photo_key = nm.member_id '
        f'WHERE nm.group_id = ANY(:stk_groups) AND {" AND ".join(where)}) v '
        'ORDER BY v.group_id, v.picked DESC, v.auto DESC, v.photo_key'
    )
    found = await session.execute(text(sql), {**params, 'stk_groups': list(group_ids)})
    return {r.group_id: ShownTop(r.group_id, r.photo_key, r.picked, r.size) for r in _rows(found)}


async def group_of_lineage(
    session: AsyncSession, run_id: uuid.UUID, lineage_id: uuid.UUID
) -> GroupRow | None:
    """The dedup group of the run with this lineage id."""
    found = await session.execute(
        text(
            'SELECT id AS group_id, lineage_id, member_count, auto_top_key, representative_id, reason '
            "FROM near_dup_groups WHERE run_id = :run AND purpose = 'dedup' AND lineage_id = :l"
        ),
        {'run': run_id, 'l': lineage_id},
    )
    r = found.mappings().first()
    if r is None:
        return None
    return GroupRow(
        r['group_id'],
        r['lineage_id'],
        r['member_count'],
        r['auto_top_key'],
        r['representative_id'],
        r['reason'],
    )


async def group_members(session: AsyncSession, group_id: uuid.UUID) -> list[int]:
    """The photo keys of a group, ascending."""
    found = await session.execute(
        text('SELECT member_id FROM near_dup_members WHERE group_id = :g ORDER BY member_id'),
        {'g': group_id},
    )
    return [int(r[0]) for r in found]


@dataclass(frozen=True)
class GroupToRank:
    """A group the ranking reads: its members and the place in the run's order (the keyset)."""

    group_id: uuid.UUID
    member_count: int
    lineage_id: uuid.UUID
    members: list[int]


async def groups_needing_a_top(
    session: AsyncSession,
    run_id: uuid.UUID,
    after: tuple[int, uuid.UUID] | None,
    limit: int,
    *,
    redo: bool = False,
) -> list[GroupToRank]:
    """Up to ``limit`` dedup groups of the run with no stored automatic top (every group when
    ``redo``; a group of an :data:`UNRANKED_REASONS` reason never: its top is its original or its still), largest first after ``after`` (the last group's member count and lineage id), each
    with its members: what the ranking reads. The order is the one of ``ix_near_dup_groups_run``, so
    a page reads the run's own groups and no other run's."""
    keyset = ''
    bound: dict[str, Any] = {'run': run_id, 'lim': limit, 'unranked': list(UNRANKED_REASONS)}
    if after is not None:
        keyset = 'AND (member_count < :mc OR (member_count = :mc AND lineage_id > :lid)) '
        bound |= {'mc': after[0], 'lid': after[1]}
    sql = (
        'SELECT g.id, g.member_count, g.lineage_id, '  # nosec B608  constant fragments; values are bound
        'array_agg(nm.member_id ORDER BY nm.member_id) AS members '
        "FROM (SELECT id, member_count, lineage_id FROM near_dup_groups WHERE run_id = :run AND purpose = 'dedup' "
        'AND reason <> ALL(:unranked) '
        f'{"" if redo else "AND auto_top_key IS NULL "}{keyset}'
        'ORDER BY member_count DESC, lineage_id LIMIT :lim) g '
        'JOIN near_dup_members nm ON nm.group_id = g.id '
        'GROUP BY g.id, g.member_count, g.lineage_id ORDER BY g.member_count DESC, g.lineage_id'
    )
    found = await session.execute(text(sql), bound)
    return [GroupToRank(r[0], int(r[1]), r[2], [int(k) for k in r[3]]) for r in found]


async def member_facts(
    session: AsyncSession,
    photo_keys: Sequence[int],
    where: Sequence[str] = (),
    params: Mapping[str, Any] | None = None,
    *,
    traits: bool = False,
) -> dict[int, MemberFacts]:
    """The facts the tiers read for ``photo_keys`` (the ones ``where`` keeps, when given): size,
    capture time, whole-photo sharpness and exposure, mean face sharpness, largest face side. With
    ``traits`` also the counts of closed and smiling main faces of ``photo_face_traits`` (a photo with
    no row has ``None``): the caller asks for them only while the library serves expressions, so with
    faces off or covered nothing of them is read."""
    keep = ''.join(f' AND {w}' for w in where)
    counts = (
        'ft.closed_faces, ft.smiling_faces'
        if traits
        else 'NULL AS closed_faces, NULL AS smiling_faces'
    )
    joined = (
        'LEFT JOIN photo_face_traits ft ON ft.photo_key = s.photo_key AND ft.project_id = s.project_id '
        if traits
        else ''
    )
    sql = (
        'SELECT s.photo_key, p.width * p.height AS pixels, s.taken_local, sg.sharpness, '  # nosec B608  constant fragments; values are bound
        f'sg.exposure, f.face_sharpness, f.face_side_px, {counts}, '
        '(s.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived) AS shown, '
        's.stack_pick_group AS pick_group '
        'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
        'LEFT JOIN photo_signals sg ON sg.photo_key = s.photo_key '
        f'{joined}'
        'LEFT JOIN LATERAL (SELECT avg(fc.sharpness) AS face_sharpness, max(fc.side_px) AS face_side_px '
        'FROM faces fc WHERE fc.photo_key = s.photo_key) f ON true '
        f'WHERE s.photo_key = ANY(:stk_keys){keep}'
    )
    found = await session.execute(text(sql), {**(params or {}), 'stk_keys': list(photo_keys)})
    return {
        r.photo_key: MemberFacts(
            r.photo_key,
            int(r.pixels),
            r.taken_local,
            None if r.sharpness is None else float(r.sharpness),
            None if r.exposure is None else float(r.exposure),
            None if r.face_sharpness is None else float(r.face_sharpness),
            None if r.face_side_px is None else int(r.face_side_px),
            None if r.closed_faces is None else int(r.closed_faces),
            None if r.smiling_faces is None else int(r.smiling_faces),
            bool(r.shown),
            r.pick_group,
        )
        for r in _rows(found)
    }


async def members_revision(session: AsyncSession, photo_keys: Sequence[int]) -> int:
    """The sum of the members' ``photo_state.revision`` (each counts its claims and withdraws): a
    number that changes whenever any member gets a claim, the stack's revision for a person's edit."""
    found = await session.execute(
        text('SELECT COALESCE(sum(revision), 0) FROM photo_state WHERE photo_key = ANY(:keys)'),
        {'keys': list(photo_keys)},
    )
    return int(found.scalar_one())


async def set_auto_tops(session: AsyncSession, tops: Mapping[uuid.UUID, int]) -> int:
    """Store the automatic top of each group (``group id`` to ``photo key``), one statement."""
    if not tops:
        return 0
    result = await session.execute(
        text(
            'UPDATE near_dup_groups g SET auto_top_key = t.top FROM '
            'unnest(CAST(:groups AS uuid[]), CAST(:tops AS bigint[])) AS t(id, top) WHERE g.id = t.id'
        ),
        {'groups': list(tops), 'tops': list(tops.values())},
    )
    return rows_affected(result)


async def picked_photos(
    session: AsyncSession, photo_keys: Sequence[int], lineage_id: uuid.UUID
) -> list[int]:
    """The photos among ``photo_keys`` a person has picked as the top of this stack, by
    ``pk_photo_state``."""
    found = await session.execute(
        text(
            'SELECT photo_key FROM photo_state '
            'WHERE photo_key = ANY(:keys) AND stack_pick_group = :lineage ORDER BY photo_key'
        ),
        {'keys': list(photo_keys), 'lineage': lineage_id},
    )
    return [int(r[0]) for r in found]


async def groups_holding(
    session: AsyncSession, run_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[uuid.UUID, list[int]]:
    """The dedup groups of the run that hold any of ``photo_keys``, with every member of each."""
    found = await session.execute(
        text(
            'SELECT g.id, array_agg(m.member_id ORDER BY m.member_id) AS members '
            'FROM (SELECT DISTINCT group_id FROM near_dup_members WHERE run_id = :run '
            "AND purpose = 'dedup' AND member_id = ANY(:keys)) h "
            'JOIN near_dup_groups g ON g.id = h.group_id '
            'JOIN near_dup_members m ON m.group_id = g.id GROUP BY g.id'
        ),
        {'run': run_id, 'keys': list(photo_keys)},
    )
    return {r[0]: [int(k) for k in r[1]] for r in found}


async def groups_snapshot(
    session: AsyncSession, group_ids: Sequence[uuid.UUID]
) -> list[GroupSnapshot]:
    """The groups by primary key with each member's cosine, in two statements."""
    if not group_ids:
        return []
    heads = await session.execute(
        text(
            'SELECT id, lineage_id, representative_id, min_edge_cosine, min_cosine_to_rep, '
            'auto_top_key, reason FROM near_dup_groups WHERE id = ANY(:ids) ORDER BY id'
        ),
        {'ids': list(group_ids)},
    )
    members = await session.execute(
        text(
            'SELECT group_id, member_id, cosine_to_rep FROM near_dup_members '
            'WHERE group_id = ANY(:ids) ORDER BY group_id, member_id'
        ),
        {'ids': list(group_ids)},
    )
    held: dict[uuid.UUID, list[tuple[int, float]]] = {}
    for r in members:
        held.setdefault(r.group_id, []).append((int(r.member_id), float(r.cosine_to_rep)))
    return [
        GroupSnapshot(
            h.lineage_id,
            int(h.representative_id),
            tuple(m for m, _c in held[h.id]),
            tuple(c for _m, c in held[h.id]),
            float(h.min_edge_cosine),
            float(h.min_cosine_to_rep),
            None if h.auto_top_key is None else int(h.auto_top_key),
            h.reason,
        )
        for h in heads
        if h.id in held
    ]


async def put_groups_back(
    session: AsyncSession, run_id: uuid.UUID, snapshots: Sequence[GroupSnapshot]
) -> None:
    """Write the recorded groups into the run again, with their lineage ids."""
    if snapshots:
        await write_groups(session, run_id, 'dedup', [s.to_write() for s in snapshots])


async def delete_groups(session: AsyncSession, group_ids: Sequence[uuid.UUID]) -> None:
    """Delete groups; their members go with them (cascade)."""
    if group_ids:
        await session.execute(
            text('DELETE FROM near_dup_groups WHERE id = ANY(:ids)'), {'ids': list(group_ids)}
        )


async def write_manual_group(
    session: AsyncSession, run_id: uuid.UUID, members: Sequence[int]
) -> uuid.UUID:
    """A person's group in the run: every member at cosine 1.0 (a person said they are the same), the
    lowest key the representative, a new lineage id. Returns the lineage id."""
    (lineage,) = await new_ids(session, 1)
    ordered = sorted(members)
    group = GroupToWrite(
        lineage_id=lineage,
        representative_id=ordered[0],
        members=ordered,
        cosine_to_rep=dict.fromkeys(ordered, 1.0),
        min_edge_cosine=1.0,
        min_cosine_to_rep=1.0,
    )
    await write_groups(session, run_id, 'dedup', [group])
    return lineage


__all__ = [
    'GroupRow',
    'GroupSnapshot',
    'GroupToRank',
    'MemberFacts',
    'ShownTop',
    'count_stacks',
    'delete_groups',
    'group_members',
    'group_of_lineage',
    'groups_holding',
    'groups_needing_a_top',
    'groups_snapshot',
    'member_facts',
    'members_revision',
    'picked_photos',
    'put_groups_back',
    'set_auto_tops',
    'shown_tops',
    'stack_page',
    'write_manual_group',
]
