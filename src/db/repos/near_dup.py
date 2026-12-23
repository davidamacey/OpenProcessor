"""Near-duplicate repository: pending rows, candidate edges, runs and groups (a verdict is a
claim, :mod:`src.db.repos.duplicate_verdicts`).

Every function takes a session already inside ``project_tx`` and never commits. A pending row is
written before the write it describes: an extra row is harmless because the rescore is idempotent
per member, a missing one would be a silent stale group.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import and_, delete, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.items import Item
from src.db.models.near_dup import (
    NearDupEdge,
    NearDupGroup,
    NearDupMember,
    NearDupPending,
    NearDupRun,
)
from src.db.models.photos import Photo
from src.db.repos.upserts import any_of
from src.db.rowcount import rows_affected
from src.db.vector_names import checked_table
from src.domain.storage_keys import make_key
from src.domain.wire_ids import to_wire


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Iterable, Mapping, Sequence

    from sqlalchemy import Delete
    from sqlalchemy.ext.asyncio import AsyncSession

EDGE_CHUNK = 4000
GROUP_CHUNK = 2000
MEMBER_CHUNK = 4000


async def member_wire_ids(
    session: AsyncSession, project_id: uuid.UUID, level: str, keys: Iterable[int]
) -> dict[int, str]:
    """``member key -> wire id`` of a project level: a photo key to its image id
    (``photos_pkey``), an item key to its crop id (``items_pkey``); one read, a gone key absent."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    if level == 'image':
        rows = await session.execute(
            select(Photo.photo_key.label('key'), Photo.image_id.label('wire')).where(
                Photo.project_id == project_id, any_of(Photo.photo_key, wanted)
            )
        )
    else:
        rows = await session.execute(
            select(Item.item_key.label('key'), Item.crop_id.label('wire')).where(
                Item.project_id == project_id, any_of(Item.item_key, wanted)
            )
        )
    return {r.key: to_wire(r.wire) for r in rows}


@dataclass(frozen=True)
class PhotoFileFacts:
    """What decides which of two copies to keep, read with an image member's photo."""

    width: int
    height: int
    size_bytes: int
    source_identifier: str | None
    storage_key: str
    taken_local: dt.datetime | None
    edited: bool
    """The photo has an edited file or a recipe beside its original."""


@dataclass(frozen=True)
class MemberFacts:
    """What a group member shows beside its picture."""

    image_id: str
    class_name: str | None
    """The item's class (``None`` for no class, and at the image level)."""
    in_holdout: bool
    """The item is held out; at the image level, any item of the photo is."""
    photo: PhotoFileFacts | None = None
    """The photo's file facts at the image level; ``None`` at the item level."""


_ITEM_FACTS_SQL = text(
    'SELECT s.item_key AS key, p.image_id, pc.name AS class_name, s.holdout AS held '
    'FROM item_state s JOIN photos p ON p.photo_key = s.photo_key '
    'LEFT JOIN project_classes pc ON pc.project_id = s.project_id AND pc.class_id = s.class_id '
    'WHERE s.project_id = :project AND s.item_key = ANY(:keys)'
)
_PHOTO_FACTS_SQL = text(
    'SELECT p.photo_key AS key, p.image_id, NULL AS class_name, '
    'h.photo_key IS NOT NULL AS held, p.width, p.height, p.size_bytes, p.source_identifier, '
    'p.storage_key, ps.taken_local, COALESCE(f.edited, false) AS edited FROM photos p '
    'LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key '
    "LEFT JOIN LATERAL (SELECT bool_or(pf.role = 'edited' OR pf.recipe IS NOT NULL) AS edited "
    'FROM photo_files pf WHERE pf.photo_key = p.photo_key) f ON true '
    # a LATERAL probe cannot become a hashed subplan, which would read every item_state row once
    'LEFT JOIN LATERAL (SELECT s.photo_key FROM item_state s '
    'WHERE s.photo_key = p.photo_key AND s.holdout LIMIT 1) h ON true '
    'WHERE p.project_id = :project AND p.photo_key = ANY(:keys)'
)


async def member_photo_keys(
    session: AsyncSession, project_id: uuid.UUID, level: str, keys: Iterable[int]
) -> dict[int, int]:
    """``member key -> photo key`` of a project level: a photo is its own (``photos_pkey``), an item
    is on its photo (``items_pkey``); one read, a gone key absent."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    if level == 'image':
        rows = await session.execute(
            select(Photo.photo_key.label('key'), Photo.photo_key.label('photo')).where(
                Photo.project_id == project_id, any_of(Photo.photo_key, wanted)
            )
        )
    else:
        rows = await session.execute(
            select(Item.item_key.label('key'), Item.photo_key.label('photo')).where(
                Item.project_id == project_id, any_of(Item.item_key, wanted)
            )
        )
    return {int(r.key): int(r.photo) for r in rows}


async def lineage_members(
    session: AsyncSession, run_id: uuid.UUID, lineages: Iterable[uuid.UUID], purpose: str
) -> dict[uuid.UUID, list[int]]:
    """The members of each group of a run (by lineage), closest to the representative first: one
    read for a page of groups (``near_dup_groups`` by run and lineage, the members by group)."""
    wanted = sorted(set(lineages))
    if not wanted:
        return {}
    rows = await session.execute(
        select(NearDupGroup.lineage_id, NearDupMember.member_id)
        .join(NearDupMember, NearDupMember.group_id == NearDupGroup.id)
        .where(
            NearDupGroup.run_id == run_id,
            NearDupGroup.purpose == purpose,
            any_of(NearDupGroup.lineage_id, wanted),
        )
        .order_by(
            NearDupGroup.lineage_id, NearDupMember.cosine_to_rep.desc(), NearDupMember.member_id
        )
    )
    out: dict[uuid.UUID, list[int]] = {}
    for r in rows:
        out.setdefault(r.lineage_id, []).append(int(r.member_id))
    return out


async def group_totals_left_out(
    session: AsyncSession,
    run_id: uuid.UUID,
    purpose: str,
    min_size: int,
    left_out: str,
    view_params: Mapping[str, Any],
) -> tuple[int, int]:
    """What a view takes out of an image-level run's group totals: the groups of at least
    ``min_size`` members it leaves with fewer, and the members it takes out of the groups (all of a
    group it drops, else the hidden ones). ``left_out`` is ``ViewFilter.left_out``; each hidden photo
    probes ``pk_near_dup_members`` (``run_id, purpose, member_id``), each group it hits counts its
    members by ``ix_near_dup_members_group``, so the cost follows the hidden photos, never the run.
    The hidden photos are materialised first, so the planner starts from them (PostgreSQL 18, 7.8.3
    "Common Table Expression Materialization")."""
    statement = text(
        f'WITH left_out AS MATERIALIZED ({left_out}) '  # nosec B608  constant fragments; values are bound
        'SELECT count(*) FILTER (WHERE g.n - g.gone < :min_size) AS groups, '
        'coalesce(sum(CASE WHEN g.n - g.gone < :min_size THEN g.n ELSE g.gone END), 0)::bigint '
        'AS members FROM (SELECT h.gone, (SELECT count(*) FROM near_dup_members x '
        'WHERE x.group_id = h.group_id) AS n FROM (SELECT m.group_id, count(*) AS gone '
        'FROM left_out o JOIN near_dup_members m ON m.run_id = :run '
        'AND m.purpose = :purpose AND m.member_id = o.photo_key GROUP BY m.group_id) h) g '
        'WHERE g.n >= :min_size'
    )
    groups, members = (
        await session.execute(
            statement, {**view_params, 'run': run_id, 'purpose': purpose, 'min_size': min_size}
        )
    ).one()
    return int(groups), int(members)


async def member_facts(
    session: AsyncSession, project_id: uuid.UUID, level: str, keys: Iterable[int]
) -> dict[int, MemberFacts]:
    """``member key -> facts`` in one read: an item by ``pk_item_state`` with its photo
    (``photos_pkey``) and class (``project_classes_pkey``); a photo by ``photos_pkey`` with its
    held-out items (``ix_item_state_photo_rank``), its state (``pk_photo_state``) and its other
    files (``photo_files`` primary key). A gone key is absent."""
    wanted = sorted(set(keys))
    if not wanted:
        return {}
    statement = _PHOTO_FACTS_SQL if level == 'image' else _ITEM_FACTS_SQL
    rows = await session.execute(statement, {'project': project_id, 'keys': wanted})
    if level != 'image':
        return {r.key: MemberFacts(to_wire(r.image_id), r.class_name, bool(r.held)) for r in rows}
    return {
        r.key: MemberFacts(
            to_wire(r.image_id),
            r.class_name,
            bool(r.held),
            PhotoFileFacts(
                width=r.width,
                height=r.height,
                size_bytes=r.size_bytes,
                source_identifier=r.source_identifier,
                storage_key=make_key(*r.storage_key.split('/')),
                taken_local=r.taken_local,
                edited=bool(r.edited),
            ),
        )
        for r in rows
    }


@dataclass(frozen=True)
class PhotoGroup:
    """A photo's place in one group of the current image run."""

    lineage_id: uuid.UUID
    group_size: int
    is_representative: bool


# The current run by ``uq_near_dup_runs_current``, its members by ``pk_near_dup_members``
# (run, purpose, member: all three are index conditions), the group by ``pk_near_dup_groups``.
_PHOTO_GROUPS_SQL = text(
    'SELECT m.member_id AS key, m.purpose, g.lineage_id, g.member_count, m.is_representative '
    'FROM near_dup_runs r JOIN near_dup_members m ON m.run_id = r.id '
    'JOIN near_dup_groups g ON g.id = m.group_id '
    "WHERE r.project_id = :project AND r.level = 'image' AND r.status = 'current' "
    "AND m.purpose = ANY(ARRAY['dedup', 'leak']) AND m.member_id = ANY(:keys)"
)


async def photo_groups(
    session: AsyncSession, project_id: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, dict[str, PhotoGroup]]:
    """``photo key -> {purpose: group}`` of the current image run, in one read for the whole set
    (a page of cards asks once); a photo in no group is absent."""
    wanted = sorted(set(photo_keys))
    if not wanted:
        return {}
    rows = await session.execute(_PHOTO_GROUPS_SQL, {'project': project_id, 'keys': wanted})
    out: dict[int, dict[str, PhotoGroup]] = {}
    for r in rows:
        out.setdefault(r.key, {})[r.purpose] = PhotoGroup(
            r.lineage_id, r.member_count, bool(r.is_representative)
        )
    return out


# The same read at the item level, dedup groups only: the item wire's own group.
_ITEM_GROUPS_SQL = text(
    'SELECT m.member_id AS key, g.lineage_id, g.member_count, m.is_representative '
    'FROM near_dup_runs r JOIN near_dup_members m ON m.run_id = r.id '
    'JOIN near_dup_groups g ON g.id = m.group_id '
    "WHERE r.project_id = :project AND r.level = 'item' AND r.status = 'current' "
    "AND m.purpose = 'dedup' AND m.member_id = ANY(:keys)"
)


async def item_groups(
    session: AsyncSession, project_id: uuid.UUID, item_keys: Iterable[int]
) -> dict[int, PhotoGroup]:
    """``item key -> dedup group`` of the current item run, in one read for the whole set (a page
    of items asks once); an item in no group is absent."""
    wanted = sorted(set(item_keys))
    if not wanted:
        return {}
    rows = await session.execute(_ITEM_GROUPS_SQL, {'project': project_id, 'keys': wanted})
    return {
        r.key: PhotoGroup(r.lineage_id, r.member_count, bool(r.is_representative)) for r in rows
    }


def without_vector_sql(level: str, vector_table: str) -> str:
    """The inner statement of :func:`count_without_vector`: the project's rows that hold no vector.

    The absence is a correlated scalar subquery tested ``IS NULL``, not an anti-join predicate: the
    planner may turn the latter into a hashed anti join that reads the whole vector table, while a
    scalar subquery cannot be hashed, so each project row probes the vector table's primary key
    (same pattern as the ``embedding_state`` filter, 78b997d91).

    Photos are walked in key order: every index that leads with ``project_id`` costs the planner
    the same to within its page count, and without the order it may walk ``uq_photos_image_id``,
    whose random ids read the table's pages in random order."""
    source, subject = (
        ('photos s', 's.photo_key') if level == 'image' else ('item_state s', 's.item_key')
    )
    # a video joins no stack or burst: its poster vector is for search and meanings (fact 15)
    stills = " AND s.media_kind = 'photo'" if level == 'image' else ''
    order = ' ORDER BY s.photo_key' if level == 'image' else ''
    vec = checked_table(vector_table)
    return (
        f'SELECT 1 FROM {source} WHERE s.project_id = :project{stills} '  # nosec B608 - validated table name, bound values
        f'AND (SELECT 1 FROM {vec} v WHERE v.subject_key = {subject} LIMIT 1) IS NULL{order} LIMIT :cap'
    )


async def count_without_vector(
    session: AsyncSession, project_id: uuid.UUID, level: str, vector_table: str, *, cap: int
) -> int:
    """How many photos (image level) or items (item level) of the project hold no vector in
    ``vector_table``, counted up to ``cap``: the project's rows by an index on ``project_id``
    (``ix_photos_project_photo``, ``item_state``'s), each probed on the vector table's primary key."""
    row = await session.execute(
        text(f'SELECT count(*) FROM ({without_vector_sql(level, vector_table)}) c'),  # nosec B608 - built from validated names
        {'project': project_id, 'cap': cap},
    )
    return int(row.scalar_one())


async def replace_edges(
    session: AsyncSession,
    project_id: uuid.UUID,
    level: str,
    space: str,
    member_ids: Sequence[int],
    edges: Iterable[tuple[int, int, float]],
) -> None:
    """Drop every stored edge touching ``member_ids`` and store ``edges`` (``a < b``) instead."""
    for start in range(0, len(member_ids), EDGE_CHUNK):
        ids = member_ids[start : start + EDGE_CHUNK]
        # upsert kept as written: computed_at moves on every write, which the unchanged-row guard would skip
        await session.execute(
            delete(NearDupEdge).where(
                NearDupEdge.project_id == project_id,
                NearDupEdge.level == level,
                NearDupEdge.space == space,
                or_(NearDupEdge.a_id.in_(ids), NearDupEdge.b_id.in_(ids)),
            )
        )
    pairs = sorted(set(edges))
    for start in range(0, len(pairs), EDGE_CHUNK):
        # upsert kept as written: computed_at moves on every write, which the unchanged-row guard would skip
        insert = pg_insert(NearDupEdge).values(
            [
                {
                    'project_id': project_id,
                    'level': level,
                    'space': space,
                    'a_id': a,
                    'b_id': b,
                    'kind': 'embedding',
                    'score': score,
                }
                for a, b, score in pairs[start : start + EDGE_CHUNK]
            ]
        )
        await session.execute(
            insert.on_conflict_do_update(
                constraint='uq_near_dup_edges_pair',
                set_={'score': insert.excluded.score, 'computed_at': func.now()},
            )
        )


async def clear_edges(session: AsyncSession, project_id: uuid.UUID, level: str, space: str) -> None:
    await session.execute(
        delete(NearDupEdge).where(
            NearDupEdge.project_id == project_id,
            NearDupEdge.level == level,
            NearDupEdge.space == space,
        )
    )


async def load_edges(
    session: AsyncSession,
    project_id: uuid.UUID,
    level: str,
    space: str,
    *,
    min_score: float,
    touching: Sequence[int] | None = None,
) -> list[tuple[int, int, float]]:
    """Stored edges at or above ``min_score``; with ``touching``, only those with an endpoint in it."""
    base = and_(
        NearDupEdge.project_id == project_id,
        NearDupEdge.level == level,
        NearDupEdge.space == space,
        NearDupEdge.score >= min_score,
    )
    if touching is None:
        rows = await session.execute(
            select(NearDupEdge.a_id, NearDupEdge.b_id, NearDupEdge.score).where(base)
        )
        return [(r.a_id, r.b_id, float(r.score)) for r in rows]
    found: dict[tuple[int, int], float] = {}
    for start in range(0, len(touching), EDGE_CHUNK):
        ids = touching[start : start + EDGE_CHUNK]
        rows = await session.execute(
            select(NearDupEdge.a_id, NearDupEdge.b_id, NearDupEdge.score).where(
                base, or_(NearDupEdge.a_id.in_(ids), NearDupEdge.b_id.in_(ids))
            )
        )
        for r in rows:
            found[(r.a_id, r.b_id)] = float(r.score)
    return [(a, b, s) for (a, b), s in found.items()]


@dataclass(frozen=True)
class RunRow:
    id: uuid.UUID
    project_id: uuid.UUID
    level: str
    mode: str
    status: str
    space: str
    profile_config_id: uuid.UUID | None
    profile_revision: int | None
    params: dict[str, Any]
    members_scored: int
    dedup_groups: int
    leak_groups: int
    grouped_members: int
    largest_group: int
    oversized_split: int
    holdout_absorbed: int
    algorithm_version: str
    started_at: dt.datetime
    finished_at: dt.datetime | None


def _run_row(r: NearDupRun) -> RunRow:
    return RunRow(
        r.id, r.project_id, r.level, r.mode, r.status, r.space, r.profile_config_id,
        r.profile_revision, dict(r.params), r.members_scored, r.dedup_groups, r.leak_groups,
        r.grouped_members, r.largest_group, r.oversized_split, r.holdout_absorbed,
        r.algorithm_version, r.started_at, r.finished_at,
    )  # fmt: skip


async def current_run(session: AsyncSession, project_id: uuid.UUID, level: str) -> RunRow | None:
    row = await session.scalar(
        select(NearDupRun).where(
            NearDupRun.project_id == project_id,
            NearDupRun.level == level,
            NearDupRun.status == 'current',
        )
    )
    return None if row is None else _run_row(row)


async def get_run(session: AsyncSession, run_id: uuid.UUID) -> RunRow | None:
    row = await session.get(NearDupRun, run_id)
    return None if row is None else _run_row(row)


async def start_run(
    session: AsyncSession,
    *,
    project_id: uuid.UUID,
    level: str,
    mode: str,
    job_id: uuid.UUID | None,
    started_at: dt.datetime,
    parent_run_id: uuid.UUID | None,
    profile: tuple[uuid.UUID, int] | None,
    params: Mapping[str, Any],
    space: str,
    algorithm_version: str,
) -> uuid.UUID:
    """Insert the one ``building`` run of (project, level); a second one is a unique violation."""
    run = NearDupRun(
        project_id=project_id,
        level=level,
        mode=mode,
        status='building',
        job_id=job_id,
        started_at=started_at,
        parent_run_id=parent_run_id,
        profile_config_id=None if profile is None else profile[0],
        profile_revision=None if profile is None else profile[1],
        params=dict(params),
        space=space,
        algorithm_version=algorithm_version,
    )
    session.add(run)
    await session.flush()
    return run.id


async def discard_building(session: AsyncSession, project_id: uuid.UUID, level: str) -> int:
    """Delete the unfinished run a dead attempt left; the unique index allows one per level."""
    result = await session.execute(
        delete(NearDupRun).where(
            NearDupRun.project_id == project_id,
            NearDupRun.level == level,
            NearDupRun.status == 'building',
        )
    )
    return rows_affected(result)


async def new_ids(session: AsyncSession, count: int) -> list[uuid.UUID]:
    rows = await session.execute(text('SELECT uuidv7() FROM generate_series(1, :n)'), {'n': count})
    return [r[0] for r in rows]


@dataclass(frozen=True)
class GroupToWrite:
    lineage_id: uuid.UUID
    representative_id: int
    members: Sequence[int]
    cosine_to_rep: Mapping[int, float]
    min_edge_cosine: float
    min_cosine_to_rep: float
    auto_top_key: int | None = None
    """The stored automatic top of a group carried unchanged into a new run; ``None``: not ranked."""
    reason: str = 'near_copy'
    """Why the group is a stack (``STACK_REASONS``): carried unchanged with an untouched group."""


async def write_groups(
    session: AsyncSession,
    run_id: uuid.UUID,
    purpose: str,
    groups: Sequence[GroupToWrite],
) -> None:
    """Insert groups and their members. ``project_id`` is copied from the run by the trigger."""
    ids = await new_ids(session, len(groups))
    for start in range(0, len(groups), GROUP_CHUNK):
        chunk = list(
            zip(ids[start : start + GROUP_CHUNK], groups[start : start + GROUP_CHUNK], strict=True)
        )
        await session.execute(
            pg_insert(NearDupGroup).values(
                [
                    {
                        'id': gid,
                        'run_id': run_id,
                        'purpose': purpose,
                        'lineage_id': g.lineage_id,
                        'representative_id': g.representative_id,
                        'member_count': len(g.members),
                        'min_edge_cosine': g.min_edge_cosine,
                        'min_cosine_to_rep': g.min_cosine_to_rep,
                        'auto_top_key': g.auto_top_key,
                        'reason': g.reason,
                    }
                    for gid, g in chunk
                ]
            )
        )
    rows = [
        {
            'run_id': run_id,
            'purpose': purpose,
            'member_id': member,
            'group_id': gid,
            'is_representative': member == g.representative_id,
            'cosine_to_rep': g.cosine_to_rep[member],
        }
        for gid, g in zip(ids, groups, strict=True)
        for member in g.members
    ]
    for start in range(0, len(rows), MEMBER_CHUNK):
        await session.execute(pg_insert(NearDupMember).values(rows[start : start + MEMBER_CHUNK]))


@dataclass(frozen=True)
class StoredGroup:
    lineage_id: uuid.UUID
    representative_id: int
    members: tuple[int, ...]
    cosine_to_rep: Mapping[int, float]
    min_edge_cosine: float
    min_cosine_to_rep: float
    auto_top_key: int | None = None
    reason: str = 'near_copy'


async def load_groups(session: AsyncSession, run_id: uuid.UUID, purpose: str) -> list[StoredGroup]:
    groups = (
        await session.execute(
            select(NearDupGroup).where(
                NearDupGroup.run_id == run_id, NearDupGroup.purpose == purpose
            )
        )
    ).scalars()
    by_id = {g.id: g for g in groups}
    members: dict[uuid.UUID, dict[int, float]] = {gid: {} for gid in by_id}
    rows = await session.execute(
        select(NearDupMember.group_id, NearDupMember.member_id, NearDupMember.cosine_to_rep).where(
            NearDupMember.run_id == run_id, NearDupMember.purpose == purpose
        )
    )
    for r in rows:
        members[r.group_id][r.member_id] = float(r.cosine_to_rep)
    return [
        StoredGroup(
            g.lineage_id, g.representative_id, tuple(sorted(members[gid])), members[gid],
            float(g.min_edge_cosine), float(g.min_cosine_to_rep), g.auto_top_key, g.reason,
        )
        for gid, g in by_id.items()
    ]  # fmt: skip


async def finish_run(
    session: AsyncSession, run_id: uuid.UUID, counters: Mapping[str, int], *, status: str
) -> None:
    await session.execute(
        update(NearDupRun)
        .where(NearDupRun.id == run_id)
        .values(status=status, finished_at=func.now(), **dict(counters))
    )


async def flip_current(session: AsyncSession, run: RunRow, counters: Mapping[str, int]) -> None:
    """Make ``run`` the one ``current`` run of its (project, level).

    The partial unique index makes two current runs impossible; the old one is superseded first
    inside the same transaction. Readers join the members of the current run.
    """
    await session.execute(
        update(NearDupRun)
        .where(
            NearDupRun.project_id == run.project_id,
            NearDupRun.level == run.level,
            NearDupRun.status == 'current',
        )
        .values(status='superseded')
    )
    await finish_run(session, run.id, counters, status='current')
    await session.flush()


def prune_runs_statement(project_id: uuid.UUID, level: str, keep_superseded: int) -> Delete:
    """The delete of the superseded and failed runs of a level beyond the newest ``keep_superseded``
    (by start, the id breaking a tie): they are ranked by a window and the ones ranked past the count
    go. A function of its own so the plan test reads the statement the application runs."""
    ranked = (
        select(
            NearDupRun.id,
            func.row_number()
            .over(order_by=(NearDupRun.started_at.desc(), NearDupRun.id.desc()))
            .label('place'),
        )
        .where(
            NearDupRun.project_id == project_id,
            NearDupRun.level == level,
            NearDupRun.status.in_(('superseded', 'failed')),
        )
        .subquery()
    )
    old = select(ranked.c.id).where(ranked.c.place > keep_superseded)
    return delete(NearDupRun).where(NearDupRun.id.in_(old))


async def prune_runs(
    session: AsyncSession, project_id: uuid.UUID, level: str, keep_superseded: int
) -> int:
    """Delete superseded runs beyond the newest ``keep_superseded`` (cascade: groups, members)."""
    result = await session.execute(prune_runs_statement(project_id, level, keep_superseded))
    return rows_affected(result)


async def pending_count(session: AsyncSession, project_id: uuid.UUID, level: str) -> int:
    return int(
        await session.scalar(
            select(func.count())
            .select_from(NearDupPending)
            .where(NearDupPending.project_id == project_id, NearDupPending.level == level)
        )
        or 0
    )


async def list_runs(
    session: AsyncSession, project_id: uuid.UUID, level: str | None, limit: int
) -> list[RunRow]:
    stmt = select(NearDupRun).where(NearDupRun.project_id == project_id)
    if level is not None:
        stmt = stmt.where(NearDupRun.level == level)
    rows = await session.scalars(stmt.order_by(NearDupRun.started_at.desc()).limit(limit))
    return [_run_row(r) for r in rows]


@dataclass(frozen=True)
class GroupSummaryRow:
    lineage_id: uuid.UUID
    purpose: str
    member_count: int
    representative_id: int
    min_edge_cosine: float
    min_cosine_to_rep: float
    has_holdout: bool


def _summary(g: NearDupGroup) -> GroupSummaryRow:
    return GroupSummaryRow(
        g.lineage_id, g.purpose, g.member_count, g.representative_id,
        float(g.min_edge_cosine), float(g.min_cosine_to_rep), g.has_holdout,
    )  # fmt: skip


async def page_groups(
    session: AsyncSession,
    run_id: uuid.UUID,
    *,
    purpose: str,
    min_size: int,
    has_holdout: bool | None,
    after: tuple[int, uuid.UUID] | None,
    limit: int,
) -> list[GroupSummaryRow]:
    """Groups of one run, largest first; ``after`` is the ``(size, lineage)`` of the last row."""
    stmt = select(NearDupGroup).where(
        NearDupGroup.run_id == run_id,
        NearDupGroup.purpose == purpose,
        NearDupGroup.member_count >= min_size,
    )
    if has_holdout is not None:
        stmt = stmt.where(NearDupGroup.has_holdout == has_holdout)
    if after is not None:
        size, lineage = after
        # ``member_count <= size`` is the index bound that starts a deep page at the cursor; the OR
        # alone is not an index condition
        stmt = stmt.where(
            NearDupGroup.member_count <= size,
            or_(
                NearDupGroup.member_count < size,
                and_(NearDupGroup.member_count == size, NearDupGroup.lineage_id > lineage),
            ),
        )
    rows = await session.scalars(
        stmt.order_by(NearDupGroup.member_count.desc(), NearDupGroup.lineage_id).limit(limit)
    )
    return [_summary(g) for g in rows]


async def group_with_members(
    session: AsyncSession, run_id: uuid.UUID, lineage_id: uuid.UUID, purpose: str
) -> tuple[GroupSummaryRow, list[tuple[int, bool, float]]] | None:
    group = await session.scalar(
        select(NearDupGroup).where(
            NearDupGroup.run_id == run_id,
            NearDupGroup.lineage_id == lineage_id,
            NearDupGroup.purpose == purpose,
        )
    )
    if group is None:
        return None
    rows = await session.execute(
        select(
            NearDupMember.member_id, NearDupMember.is_representative, NearDupMember.cosine_to_rep
        )
        .where(NearDupMember.group_id == group.id)
        .order_by(NearDupMember.cosine_to_rep.desc(), NearDupMember.member_id)
    )
    return _summary(group), [
        (r.member_id, r.is_representative, float(r.cosine_to_rep)) for r in rows
    ]
