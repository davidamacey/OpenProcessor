"""The vote over the frames of one object: the groups to vote over, the readings in them, and the
``vote`` rows of ``box_texts`` it writes (research plate text plan 09h section 4.3; the rows are
INTERFACE.md section 4 of chapter 5).

A group is a dedup group of the current item-level near-duplicate run, read by keyset on the run's
own index. Every function takes a session already inside ``project_tx`` and never commits.
Statements and their indexes:

* :func:`group_page`: ``ix_near_dup_groups_run (run_id, purpose, member_count DESC, lineage_id)``
  for the page, ``ix_near_dup_members_group (group_id)`` for the members;
* :func:`member_readings`: ``uq_region_boxes_item_box``, ``uq_box_state_item_box``, the primary keys
  of ``items``, ``photo_state`` and ``box_texts`` (``box_key``, ``reader``);
* :func:`vote_members`: ``ix_box_texts_vote (project_id, vote_id) WHERE vote_id IS NOT NULL``;
* :func:`items_of_boxes` and :func:`delete_votes`: the primary keys of ``region_boxes`` and
  ``box_texts``;
* :func:`readings_mark`: ``ix_box_texts_readings`` read backward and ``ix_region_text_runs_project``;
* :func:`region_work_pending`: ``ix_item_region_results_pending``.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY, UUID as PG_UUID
from sqlalchemy.types import BigInteger

from src.db.models.boxes import BoxText
from src.db.repos.upserts import upsert_distinct


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.region_text_watermark import Mark

VOTE_READER = 'vote'
GROUP_PAGE = 200
"""Groups one page reads; a group holds at most the near-duplicate run's own size guard."""

_KEYS = ARRAY(BigInteger)
_UUIDS = ARRAY(PG_UUID(as_uuid=True))

# The current item run is read first (``uq_near_dup_runs_current`` allows one), so the groups are an
# index range of ``ix_near_dup_groups_run`` on a known run id, already in the order of the page; a join
# with the run table left the planner a scan of every group.
_CURRENT_RUN = (
    "(SELECT r.id FROM near_dup_runs r WHERE r.project_id = :project AND r.level = 'item' "
    "AND r.status = 'current')"
)
_GROUPS_OF_RUN = (
    f'SELECT g.id, g.lineage_id, g.member_count FROM near_dup_groups g WHERE g.run_id = {_CURRENT_RUN} '  # nosec B608  constant fragments; values are bound
    "AND g.purpose = 'dedup' AND g.member_count >= :min_frames"
)
_PAGE_ORDER = 'ORDER BY g.member_count DESC, g.lineage_id LIMIT :limit'
# The keyset page is two ranges of the same index (the same count after the last lineage id, then the
# smaller counts), each stopped at ``limit``; one ``OR`` filter would walk every group of the earlier
# pages.
_NEXT_PAGE = (
    f'(SELECT * FROM (({_GROUPS_OF_RUN} AND g.member_count = :after_count '  # nosec B608  constant fragments; values are bound
    f'AND g.lineage_id > :after_lineage {_PAGE_ORDER}) '
    f'UNION ALL ({_GROUPS_OF_RUN} AND g.member_count < :after_count {_PAGE_ORDER})) u '
    'ORDER BY u.member_count DESC, u.lineage_id LIMIT :limit)'
)
_GROUPS_SQL = """
WITH page AS ({page})
SELECT p.lineage_id, p.member_count, m.member_id AS item_key
FROM page p JOIN near_dup_members m ON m.group_id = p.id
ORDER BY p.member_count DESC, p.lineage_id, m.member_id
"""
GROUPS_FIRST = text(_GROUPS_SQL.format(page=f'{_GROUPS_OF_RUN} {_PAGE_ORDER}'))
GROUPS_NEXT = text(_GROUPS_SQL.format(page=_NEXT_PAGE)).bindparams(
    bindparam('after_lineage', type_=PG_UUID(as_uuid=True))
)
READINGS = text(
    """
SELECT rb.item_key, rb.box_key, i.photo_key, ps.taken_utc, bs.text_choice, bs.text AS state_text,
       bt.reader, bt.text, bt.confidence, bt.conf_char_min, bt.vote_id
FROM region_boxes rb
JOIN items i ON i.item_key = rb.item_key
JOIN box_state bs ON bs.item_key = rb.item_key AND bs.box_id = rb.box_id
LEFT JOIN photo_state ps ON ps.photo_key = i.photo_key
LEFT JOIN box_texts bt ON bt.box_key = rb.box_key
WHERE rb.project_id = :project AND rb.item_key = ANY(:items) AND bs.state <> 'rejected'
ORDER BY rb.item_key, rb.box_key, bt.reader
"""
).bindparams(bindparam('items', type_=_KEYS))
MEMBERS = text(
    'SELECT vote_id, box_key FROM box_texts '
    'WHERE project_id = :project AND vote_id = ANY(:ids) ORDER BY vote_id, box_key'
).bindparams(bindparam('ids', type_=_UUIDS))
ITEMS_OF_BOXES = text(
    'SELECT DISTINCT item_key FROM region_boxes '
    'WHERE project_id = :project AND box_key = ANY(:keys) ORDER BY item_key'
).bindparams(bindparam('keys', type_=_KEYS))
DELETE_VOTES = text(
    'DELETE FROM box_texts WHERE project_id = :project AND reader = :reader '
    'AND box_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))


WATERMARK = text(
    'SELECT coalesce((SELECT max(box_key) FROM box_texts '
    "WHERE project_id = :project AND reader <> 'vote'), 0) AS box_key, "
    'coalesce((SELECT floor(extract(epoch FROM max(started_at)) * 1000000)::bigint '
    "FROM region_text_runs WHERE project_id = :project AND trigger <> 'vote'), 0) AS run_us"
)
REGION_WORK_PENDING = text(
    'SELECT EXISTS (SELECT 1 FROM item_region_results WHERE project_id = :project '
    "AND status IN ('pending_detection', 'pending_verification'))"
)


@dataclass(frozen=True)
class GroupRow:
    """One dedup group of the current item run: its stable id and the items in it."""

    lineage_id: uuid.UUID
    member_count: int
    item_keys: tuple[int, ...]


@dataclass(frozen=True)
class ReadingRow:
    """One ``box_texts`` row of a live box, with what the vote needs to know of its box.

    ``reader`` is ``None`` for a box with no reading. ``typed`` is true when a person's reading
    decides the box (``box_state.text_choice = 'human'``); ``state_text`` is then that reading.
    """

    item_key: int
    box_key: int
    photo_key: int
    taken_utc: dt.datetime | None
    typed: bool
    state_text: str | None
    reader: str | None
    text: str | None
    confidence: float | None
    conf_char_min: float | None
    vote_id: uuid.UUID | None


async def group_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    after: tuple[int, uuid.UUID] | None,
    min_frames: int,
    limit: int = GROUP_PAGE,
) -> list[GroupRow]:
    """The next ``limit`` groups after ``after`` (``(member_count, lineage_id)`` of the last one),
    largest first, each with its items. A run with no current item run answers none."""
    params: dict[str, Any] = {'project': project_id, 'min_frames': min_frames, 'limit': limit}
    if after is not None:
        params |= {'after_count': after[0], 'after_lineage': after[1]}
    statement = GROUPS_FIRST if after is None else GROUPS_NEXT
    order: list[uuid.UUID] = []
    members: dict[uuid.UUID, list[int]] = {}
    counts: dict[uuid.UUID, int] = {}
    for r in await session.execute(statement, params):
        if r.lineage_id not in members:
            order.append(r.lineage_id)
            counts[r.lineage_id] = r.member_count
        members.setdefault(r.lineage_id, []).append(r.item_key)
    return [GroupRow(lid, counts[lid], tuple(members[lid])) for lid in order]


async def member_readings(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Sequence[int]
) -> list[ReadingRow]:
    """Every live box of ``item_keys`` with each of its readings (one row per reader, ``reader``
    ``None`` when it has none), in item, box, reader order. Read by set, never per item."""
    rows = await session.execute(READINGS, {'project': project_id, 'items': list(item_keys)})
    return [
        ReadingRow(
            r.item_key, r.box_key, r.photo_key, r.taken_utc, r.text_choice == 'human',
            r.state_text, r.reader, r.text, r.confidence, r.conf_char_min, r.vote_id,
        )
        for r in rows
    ]  # fmt: skip


async def readings_mark(session: AsyncSession, project_id: uuid.UUID) -> Mark:
    """The highest key of the stored readings: ``(box_key, run_us)`` (see
    :mod:`src.domain.region_text_watermark`), ``(0, 0)`` for a project with none. Two ``max()``
    probes: ``ix_box_texts_readings`` read backward, and ``ix_region_text_runs_project`` from its top."""
    row = (await session.execute(WATERMARK, {'project': project_id})).one()
    return row.box_key, row.run_us


async def region_work_pending(session: AsyncSession, project_id: uuid.UUID) -> bool:
    """Whether any item waits for the region stage (``ix_item_region_results_pending``)."""
    return bool((await session.execute(REGION_WORK_PENDING, {'project': project_id})).scalar_one())


async def vote_members(
    session: AsyncSession, project_id: uuid.UUID, vote_ids: Sequence[uuid.UUID]
) -> dict[uuid.UUID, list[int]]:
    """The ``box_key`` of every member of each vote (``ix_box_texts_vote``), in key order."""
    if not vote_ids:
        return {}
    rows = await session.execute(MEMBERS, {'project': project_id, 'ids': list(vote_ids)})
    found: dict[uuid.UUID, list[int]] = {}
    for r in rows:
        found.setdefault(r.vote_id, []).append(r.box_key)
    return found


async def items_of_boxes(
    session: AsyncSession, project_id: uuid.UUID, box_keys: Sequence[int]
) -> list[int]:
    """The distinct ``item_key`` of ``box_keys``, ascending."""
    if not box_keys:
        return []
    rows = await session.execute(ITEMS_OF_BOXES, {'project': project_id, 'keys': list(box_keys)})
    return [r.item_key for r in rows]


async def write_votes(
    session: AsyncSession, project_id: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> int:
    """Write the ``vote`` rows in one statement and return how many were inserted or changed.

    A row that equals the stored one is not written: ``run_id`` names the pass that saw it and does
    not decide, so a second pass over the same frames changes nothing.
    """
    stamped = [{**r, 'project_id': project_id, 'reader': VOTE_READER} for r in rows]
    return await upsert_distinct(
        session, BoxText, stamped, key=('box_key', 'reader'), no_compare=('run_id',)
    )


async def delete_votes(
    session: AsyncSession, project_id: uuid.UUID, box_keys: Sequence[int]
) -> int:
    """Remove the ``vote`` row of each box in ``box_keys``; the number removed."""
    if not box_keys:
        return 0
    result = await session.execute(
        DELETE_VOTES, {'project': project_id, 'reader': VOTE_READER, 'keys': list(box_keys)}
    )
    return int(result.rowcount)  # type: ignore[attr-defined]  # a DML result
