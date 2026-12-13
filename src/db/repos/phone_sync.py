"""The phone feed's statements: the device by its wire id, the horizon, the checkpoints (S5), a feed page
(S1), the rows a page reads besides the tile reader (S2, S4), the retention prune (S8), the rule-change and
stack marking (S10, S11) and the restore settle.

Every function takes a session inside the caller's transaction and never commits: ``project_tx`` for all
but :func:`settle_after_restore`, which runs in chapter 11's restore transaction over every library. A
transaction id (``xid8``) is passed and read as text (``CAST(:x AS xid8)``, ``::text``): it is a 64-bit
counter, so no driver type is needed. Each statement names the index it reads, and
``tests/db/test_phone_plans.py`` holds its plan as the application role.

The cursor is the events table's (``src/db/repos/events.py``): a page takes marks with ``sync_xid`` below
the horizon ``pg_snapshot_xmin(pg_current_snapshot())`` read once when a stream starts, so no transaction
that could still commit is passed; an ack is "ahead" when it is at or past ``pg_snapshot_xmax`` (the first
id not yet assigned, ``src/db/repos/automation_runs.py`` ``READ_CURSOR_SQL``)
(https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-PG-SNAPSHOT).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast

from sqlalchemy import text

from src.db.models.phone import MARK_ALBUM, MARK_ALBUM_MEMBER, MARK_PHOTO
from src.db.rowcount import rows_affected


if TYPE_CHECKING:
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession
    from sqlalchemy.orm import Session

    from src.domain.phone_words import HdrKind

LIBRARY: Final = 'library'
PRUNE_BATCH: Final = 10_000
"""Tombstones deleted per statement of the prune (S8)."""

_UPSERT: Final = (
    'ON CONFLICT (project_id, kind, key1, key2) DO UPDATE '
    'SET sync_xid = pg_current_xact_id(), deleted = EXCLUDED.deleted'
)
"""The marking triggers' own upsert (``src/db/phone_marks.py``): a mark moves to the writing transaction."""


@dataclass(frozen=True)
class Device:
    device_key: int
    credential_ref: uuid.UUID


@dataclass(frozen=True)
class Horizon:
    """Read once when a stream starts: marks below ``horizon`` are settled; an ack at or past ``xmax`` was
    written by another cluster's counter (a restore)."""

    horizon: int
    xmax: int


@dataclass(frozen=True)
class Checkpoint:
    kind: int
    position: tuple[int, int, int]
    chain_floor: int
    """The library's floor when the device's chain of acks for this kind began (0 before any prune). A chain
    that began at the current floor read from nothing after the prune, so it missed no pruned tombstone even when
    its rows are older than the floor."""


@dataclass(frozen=True)
class Mark:
    kind: int
    key1: int
    key2: int
    wire1: uuid.UUID
    wire2: uuid.UUID | None
    deleted: bool
    sync_xid: int

    @property
    def position(self) -> tuple[int, int, int]:
        return (self.sync_xid, self.key1, self.key2)


@dataclass(frozen=True)
class SharedMark(Mark):
    """A mark of an album another person shares, with the library that owns it."""

    project_id: uuid.UUID


@dataclass(frozen=True)
class PhotoExtras:
    """What a ``photo.v2`` row reads besides the tile reader's statement."""

    taken_utc: Any
    updated_at: Any
    stack_id: uuid.UUID | None
    content_etag: str | None
    hdr_kind: HdrKind | None


@dataclass(frozen=True)
class Member:
    album_key: int
    photo_key: int
    position: float | None


# --- the device, the horizon, the floor --------------------------------------------------------------

DEVICE_SQL: Final = (
    'SELECT device_key, credential_ref FROM phone_devices '
    'WHERE project_id = :project AND device_id = CAST(:device_id AS uuid)'
)
"""A device by its wire id (``uq_phone_devices_device_id``)."""
HORIZON_SQL: Final = (
    'SELECT pg_snapshot_xmin(pg_current_snapshot())::text AS horizon, '
    'pg_snapshot_xmax(pg_current_snapshot())::text AS xmax'
)
FLOOR_SQL: Final = 'SELECT pruned_below::text FROM phone_sync_floors WHERE project_id = :project'


async def device(session: AsyncSession, project: uuid.UUID, device_id: str) -> Device | None:
    row = (
        await session.execute(text(DEVICE_SQL), {'project': project, 'device_id': device_id})
    ).one_or_none()
    return None if row is None else Device(int(row.device_key), row.credential_ref)


async def horizon(session: AsyncSession) -> Horizon:
    """The horizon of a stream; reading it assigns no transaction id."""
    row = (await session.execute(text(HORIZON_SQL))).one()
    return Horizon(int(row.horizon), int(row.xmax))


async def floor(session: AsyncSession, project: uuid.UUID) -> int:
    """Below which transaction the library's tombstones may be gone: 0 when nothing was pruned."""
    found = (await session.execute(text(FLOOR_SQL), {'project': project})).scalar_one_or_none()
    return 0 if found is None else int(found)


# --- S5: a device's checkpoints ----------------------------------------------------------------------

S5_READ: Final = (
    'SELECT kind, ack_xid::text AS ack_xid, ack_key1, ack_key2, chain_floor::text AS chain_floor '
    'FROM phone_sync_checkpoints '
    'WHERE device_key = :device ORDER BY kind'
)
# upsert kept as written: forward-only and fenced by the chain floor: a custom WHERE and updated_at = now()
# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
S5_UPSERT: Final = (
    'INSERT INTO phone_sync_checkpoints AS c '
    '(device_key, project_id, kind, ack_xid, ack_key1, ack_key2, chain_floor) '
    'VALUES (:device, :project, :kind, CAST(:xid AS xid8), :key1, :key2, '
    "COALESCE((SELECT f.pruned_below FROM phone_sync_floors f WHERE f.project_id = :project), '0'::xid8)) "
    'ON CONFLICT (device_key, kind) DO UPDATE SET ack_xid = EXCLUDED.ack_xid, '
    'ack_key1 = EXCLUDED.ack_key1, ack_key2 = EXCLUDED.ack_key2, updated_at = now() '
    'WHERE (c.ack_xid, c.ack_key1, c.ack_key2) < (EXCLUDED.ack_xid, EXCLUDED.ack_key1, EXCLUDED.ack_key2) '
    'AND (c.ack_xid >= EXCLUDED.chain_floor OR c.chain_floor >= EXCLUDED.chain_floor)'
)
"""Forward only: a smaller or equal ack changes nothing (a replay is a no-op). A new checkpoint is stored as
given and remembers the floor it began under (``EXCLUDED.chain_floor`` is the floor this statement read). A
checkpoint below the library's floor moves only when its chain began at that floor: the device read from
nothing after the prune, and the rows it acks are older than the floor without it having missed a tombstone.
A chain that began under a lower floor is never moved, so the next stream still resets a device that may have
missed a pruned tombstone, and a stream that was already running when the batch committed cannot hide the gap."""
S5_DROP: Final = (
    'DELETE FROM phone_sync_checkpoints WHERE device_key = :device AND kind = ANY(:kinds)'
)
S5_DROP_ALL: Final = 'DELETE FROM phone_sync_checkpoints WHERE device_key = :device'


async def checkpoints(session: AsyncSession, device_key: int) -> list[Checkpoint]:
    rows = await session.execute(text(S5_READ), {'device': device_key})
    return [
        Checkpoint(
            int(r.kind),
            (int(r.ack_xid), int(r.ack_key1), int(r.ack_key2)),
            int(r.chain_floor),
        )
        for r in rows
    ]


async def store_ack(
    session: AsyncSession,
    project: uuid.UUID,
    device_key: int,
    kind: int,
    position: tuple[int, int, int],
) -> None:
    xid, key1, key2 = position
    await session.execute(
        text(S5_UPSERT),
        {
            'device': device_key,
            'project': project,
            'kind': kind,
            'xid': str(xid),
            'key1': key1,
            'key2': key2,
        },
    )


async def drop_checkpoints(
    session: AsyncSession, device_key: int, kinds: Sequence[int] | None = None
) -> None:
    """Drop the device's checkpoints of ``kinds``, or every one (a reset)."""
    if kinds is None:
        await session.execute(text(S5_DROP_ALL), {'device': device_key})
    else:
        await session.execute(text(S5_DROP), {'device': device_key, 'kinds': sorted(set(kinds))})


IS_LIBRARY_SQL: Final = f"SELECT kind = '{LIBRARY}' FROM projects WHERE id = :project"  # nosec B608  constant fragments; values are bound


async def is_library(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether the project is a library, whose photos phones sync (the projects' primary key)."""
    found = await session.execute(text(IS_LIBRARY_SQL), {'project': project})
    return bool(found.scalar_one_or_none())


# --- S1: a feed page ---------------------------------------------------------------------------------

# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
S1_PAGE: Final = (
    'SELECT kind, key1, key2, wire1, wire2, deleted, sync_xid::text AS sync_xid FROM phone_sync_marks '
    'WHERE project_id = :project AND kind = :kind '
    'AND (phone_sync_marks.sync_xid, key1, key2) > (CAST(:xid AS xid8), :key1, :key2) '
    'AND phone_sync_marks.sync_xid < CAST(:horizon AS xid8) '
    'ORDER BY phone_sync_marks.sync_xid, key1, key2 LIMIT :limit'
)
"""``ix_phone_sync_marks_feed`` (project, kind, sync_xid, key1, key2). ``sync_xid::text AS sync_xid`` makes
the bare name an output column, so every comparison and the order name the qualified ``xid8`` column (the
events page's rule)."""


async def page(
    session: AsyncSession,
    project: uuid.UUID,
    kind: int,
    after: tuple[int, int, int],
    horizon_xid: int,
    limit: int,
) -> list[Mark]:
    rows = await session.execute(
        text(S1_PAGE),
        {
            'project': project,
            'kind': kind,
            'xid': str(after[0]),
            'key1': after[1],
            'key2': after[2],
            'horizon': str(horizon_xid),
            'limit': limit,
        },
    )
    return [
        Mark(
            int(r.kind),
            int(r.key1),
            int(r.key2),
            r.wire1,
            r.wire2,
            bool(r.deleted),
            int(r.sync_xid),
        )
        for r in rows
    ]


# --- S2 and S4: what a page reads besides the tile reader and the album rows --------------------------

S2_EXTRAS: Final = (
    'SELECT s.photo_key, s.taken_utc, s.updated_at, g.lineage_id AS stack_id, '
    "left(encode(coalesce(p.content_sha256, p.imohash), 'hex'), 12) AS content_etag, c.hdr_kind "
    'FROM photo_state s JOIN photos p ON p.photo_key = s.photo_key '
    'LEFT JOIN photo_capture c ON c.photo_key = s.photo_key '
    'LEFT JOIN near_dup_members nm ON nm.run_id = CAST(:run AS uuid) '
    "AND nm.purpose = 'dedup' AND nm.member_id = s.photo_key "
    'LEFT JOIN near_dup_groups g ON g.id = nm.group_id '
    'WHERE s.photo_key = ANY(CAST(:keys AS bigint[])) AND s.project_id = :project'
)
"""``photo_state`` by its primary key, its ``photos`` row by primary key (``content_etag``: the first 12 hex
digits of ``content_sha256``, else of ``imohash``, so it changes when the bytes do), ``hdr_kind`` from
``photo_capture`` by its primary key (H5; null when the file has not been read), the member row of the library's current image run by the members'
primary key (run, purpose, member) and its group by its primary key. With no current run the joins find
nothing (``:run`` is null)."""
S4_MEMBERS: Final = (
    'SELECT m.entity_key, m.subject_key, m.position FROM membership_state m '
    'JOIN unnest(CAST(:albums AS bigint[]), CAST(:photos AS bigint[])) AS w(album, photo) '
    "ON m.entity_key = w.album AND m.subject_kind = 'photo' AND m.subject_key = w.photo"
)
"""``membership_state`` by its primary key (entity, subject kind, subject), one probe per member mark."""
S3_UPDATED: Final = 'SELECT entity_key, updated_at FROM entity_state WHERE entity_key = ANY(CAST(:keys AS bigint[]))'
"""When each album of a page last changed (``entity_state`` primary key); the rest of an album row is
``library_albums.album_rows``, the album list's own statement."""


async def photo_extras(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int], run: uuid.UUID | None
) -> dict[int, PhotoExtras]:
    if not keys:
        return {}
    rows = await session.execute(
        text(S2_EXTRAS),
        {'project': project, 'keys': sorted(set(keys)), 'run': None if run is None else str(run)},
    )
    return {
        int(r.photo_key): PhotoExtras(
            r.taken_utc,
            r.updated_at,
            r.stack_id,
            r.content_etag,
            cast('HdrKind | None', r.hdr_kind),
        )
        for r in rows
    }


async def album_updated(session: AsyncSession, keys: Sequence[int]) -> dict[int, Any]:
    if not keys:
        return {}
    rows = await session.execute(text(S3_UPDATED), {'keys': sorted(set(keys))})
    return {int(r.entity_key): r.updated_at for r in rows}


async def members(
    session: AsyncSession, pairs: Sequence[tuple[int, int]]
) -> dict[tuple[int, int], Member]:
    """The memberships among ``(album key, photo key)`` pairs that still exist."""
    if not pairs:
        return {}
    wanted = sorted(set(pairs))
    rows = await session.execute(
        text(S4_MEMBERS),
        {'albums': [a for a, _ in wanted], 'photos': [p for _, p in wanted]},
    )
    return {
        (int(r.entity_key), int(r.subject_key)): Member(
            int(r.entity_key),
            int(r.subject_key),
            None if r.position is None else float(r.position),
        )
        for r in rows
    }


# --- H6 and S6: the shared albums' marks and the file names of a page ----------------------------------

H6_SHARED_MARKS: Final = (
    'SELECT project_id, kind, key1, key2, wire1, wire2, deleted, sync_xid::text AS sync_xid '
    'FROM op_phone_shared_marks(:person, CAST(:xid AS xid8), :key1, :key2, CAST(:horizon AS xid8), :limit)'
)
"""The marks of kinds 2 and 3 of every album the person may read, across libraries, after the cursor and
below the horizon, in the order ``(sync_xid, key1, key2)``: ``SECURITY DEFINER`` function of revision 0048
(``src/db/phone_marks.py``), which answers only the system actor in deployment scope and judges each share
with ``op_share_role``. Read through :func:`src.services.sharing.credentials.shared_marks`."""
S6_FILE_NAMES: Final = (
    'SELECT photo_key, source_identifier, storage_key FROM photos '
    'WHERE photo_key = ANY(CAST(:keys AS bigint[])) AND project_id = :project'
)
"""``photos`` by its primary key: what a ``keep`` share's file name is made from."""


async def shared_marks(
    session: AsyncSession,
    person: int,
    after: tuple[int, int, int],
    horizon_xid: int,
    limit: int,
) -> list[SharedMark]:
    rows = await session.execute(
        text(H6_SHARED_MARKS),
        {
            'person': person,
            'xid': str(after[0]),
            'key1': after[1],
            'key2': after[2],
            'horizon': str(horizon_xid),
            'limit': limit,
        },
    )
    return [
        SharedMark(
            int(r.kind),
            int(r.key1),
            int(r.key2),
            r.wire1,
            r.wire2,
            bool(r.deleted),
            int(r.sync_xid),
            r.project_id,
        )
        for r in rows
    ]


async def file_name_parts(
    session: AsyncSession, project: uuid.UUID, keys: Sequence[int]
) -> dict[int, tuple[str | None, str]]:
    """``(source_identifier, storage_key)`` of each photo of ``keys``, in one read."""
    if not keys:
        return {}
    rows = await session.execute(
        text(S6_FILE_NAMES), {'keys': sorted(set(keys)), 'project': project}
    )
    return {int(r.photo_key): (r.source_identifier, r.storage_key) for r in rows}


# --- S8: the retention prune ---------------------------------------------------------------------------

S8_CUTOFF: Final = (
    'SELECT LEAST(pg_snapshot_xmin(pg_current_snapshot()), '
    'COALESCE(min(c.ack_xid), pg_snapshot_xmin(pg_current_snapshot())))::text '
    'FROM phone_sync_checkpoints c WHERE c.project_id = :project '
    'AND c.updated_at > now() - make_interval(days => :days)'
)
"""The prune's cutoff: the horizon when it runs, held back to the lowest ack of every checkpoint that
moved within the retention (the checkpoints' project index; a library has a few devices). A device seen
within the retention has acked at or above it, so it never needs a tombstone below it."""
S8_PRUNE: Final = (
    'DELETE FROM phone_sync_marks WHERE (project_id, kind, key1, key2) IN ('
    'SELECT project_id, kind, key1, key2 FROM phone_sync_marks WHERE project_id = :project '
    'AND deleted AND sync_xid < CAST(:cutoff AS xid8) ORDER BY sync_xid LIMIT :batch)'
)
"""``ix_phone_sync_marks_pruned`` (project, sync_xid) WHERE deleted."""
# upsert kept as written: the floor only rises: GREATEST of the stored and the new value
S8_FLOOR: Final = (
    'INSERT INTO phone_sync_floors AS f (project_id, pruned_below) VALUES (:project, CAST(:cutoff AS xid8)) '
    'ON CONFLICT (project_id) DO UPDATE SET pruned_below = GREATEST(f.pruned_below, EXCLUDED.pruned_below)'
)
"""The floor only rises, to the cutoff (a horizon, never a tombstone's own xid), in the transaction of the
batch that deleted below it: a checkpoint under it resets its device, and ``S5_UPSERT`` never moves such a
checkpoint, so a stream that was already running when the batch committed cannot hide the gap."""
CONNECT_CODES_EXPIRE: Final = (
    'DELETE FROM phone_connect_codes WHERE code_sha256 IN (SELECT code_sha256 FROM phone_connect_codes '
    'WHERE project_id = :project AND expires_at < now() LIMIT :batch)'
)
"""The one-time connect codes past their five minutes (the project index of ``phone_connect_codes``):
pruned by the same beat task as the tombstones (chapter 16 INTERFACE section 4)."""


async def prune_cutoff(session: AsyncSession, project: uuid.UUID, days: int) -> int:
    found = await session.execute(text(S8_CUTOFF), {'project': project, 'days': days})
    return int(found.scalar_one())


async def prune_batch(session: AsyncSession, project: uuid.UUID, cutoff: int) -> int:
    """Delete up to :data:`PRUNE_BATCH` tombstones below ``cutoff`` and, when any went, raise the floor to
    it; the count deleted."""
    found = await session.execute(
        text(S8_PRUNE), {'project': project, 'cutoff': str(cutoff), 'batch': PRUNE_BATCH}
    )
    deleted = rows_affected(found)
    if deleted:
        await session.execute(text(S8_FLOOR), {'project': project, 'cutoff': str(cutoff)})
    return deleted


async def expire_connect_codes(session: AsyncSession, project: uuid.UUID) -> int:
    found = await session.execute(
        text(CONNECT_CODES_EXPIRE), {'project': project, 'batch': PRUNE_BATCH}
    )
    return rows_affected(found)


HIDE_RULE_SQL: Final = (
    'SELECT EXISTS (SELECT 1 FROM exclusion_rules WHERE project_id = :project AND enabled '
    'AND level = ANY(:levels))'
)
"""Whether the library has an enabled hide-level rule (at most 200 rules, by the project's key)."""


async def has_hide_rule(session: AsyncSession, project: uuid.UUID, levels: Sequence[str]) -> bool:
    found = await session.execute(
        text(HIDE_RULE_SQL), {'project': project, 'levels': sorted(levels)}
    )
    return bool(found.scalar_one())


# --- S10, S11: the marking job ---------------------------------------------------------------------------

S10_COVERED: Final = (
    'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project AND s.photo_key > :after '
    'AND ({tests}) ORDER BY s.photo_key LIMIT :limit'
)
"""The photos a rule's test covers, in key order from ``:after`` (``photo_state`` primary key; each test
reads its own indexes). ``{tests}`` are the rule's tests, built by ``ExclusionSql`` with bound values."""
MARK_PHOTOS: Final = (
    'INSERT INTO phone_sync_marks AS m (project_id, kind, key1, key2, wire1, wire2, deleted) '  # nosec B608  constant fragments; values are bound
    f'SELECT p.project_id, {MARK_PHOTO}, p.photo_key, 0, p.image_id, NULL, false FROM photos p '
    f"JOIN projects pr ON pr.id = p.project_id AND pr.kind = '{LIBRARY}' "
    'WHERE p.project_id = :project AND p.photo_key = ANY(CAST(:keys AS bigint[])) '
    f'ORDER BY p.photo_key {_UPSERT}'
)
"""``photos`` by its primary key, only in a library (as the triggers); the marks in key order (the
triggers' lock order)."""
MARK_MEMBERS: Final = (
    'UPDATE phone_sync_marks m SET sync_xid = pg_current_xact_id() '  # nosec B608  constant fragments; values are bound
    f'WHERE m.project_id = :project AND m.kind = {MARK_ALBUM_MEMBER} '
    'AND m.key2 = ANY(CAST(:keys AS bigint[])) AND NOT m.deleted'
)
"""``ix_phone_sync_marks_member_photo``: the album member marks of the photos (their view is the photo's)."""
BUMP_ALBUM: Final = (
    'UPDATE phone_sync_marks SET sync_xid = pg_current_xact_id() '  # nosec B608  constant fragments; values are bound
    f'WHERE project_id = :project AND kind = {MARK_ALBUM} AND key1 = :album AND key2 = 0 AND NOT deleted'
)
"""An album a hide rule names or stops naming leaves or re-enters the phone's album list."""
STACK_CHANGES: Final = (
    'WITH now_in AS (SELECT nm.member_id, g.lineage_id FROM near_dup_members nm '
    'JOIN near_dup_groups g ON g.id = nm.group_id '
    "WHERE nm.run_id = CAST(:run AS uuid) AND nm.purpose = 'dedup'), "
    'was_in AS (SELECT nm.member_id, g.lineage_id FROM near_dup_members nm '
    'JOIN near_dup_groups g ON g.id = nm.group_id '
    "WHERE nm.run_id = CAST(:previous AS uuid) AND nm.purpose = 'dedup') "
    'SELECT member_id FROM ((SELECT * FROM now_in EXCEPT SELECT * FROM was_in) '
    'UNION (SELECT * FROM was_in EXCEPT SELECT * FROM now_in)) moved '
    'ORDER BY member_id'
)
"""The photos whose stack (``stack_id``) a run that turned current changed: in the new run and not in the
previous one with the same lineage, or the reverse. Both runs by the members' primary key (run, purpose)."""


async def covered_keys(
    session: AsyncSession,
    project: uuid.UUID,
    tests: Sequence[str],
    params: dict[str, Any],
    after: int,
    limit: int,
) -> list[int]:
    sql = S10_COVERED.format(tests=' OR '.join(f'({t})' for t in tests))
    found = await session.execute(
        text(sql), {**params, 'project': project, 'after': after, 'limit': limit}
    )
    return [int(k) for k in found.scalars()]


async def mark_photos(session: AsyncSession, project: uuid.UUID, keys: Sequence[int]) -> None:
    """Move the marks of ``keys`` and of their album members to this transaction."""
    if not keys:
        return
    wanted = sorted(set(keys))
    await session.execute(text(MARK_PHOTOS), {'project': project, 'keys': wanted})
    await session.execute(text(MARK_MEMBERS), {'project': project, 'keys': wanted})


async def mark_album(session: AsyncSession, project: uuid.UUID, album_key: int) -> None:
    await session.execute(text(BUMP_ALBUM), {'project': project, 'album': album_key})


async def stack_changes(
    session: AsyncSession, run: uuid.UUID, previous: uuid.UUID | None
) -> list[int]:
    found = await session.execute(
        text(STACK_CHANGES),
        {'run': str(run), 'previous': None if previous is None else str(previous)},
    )
    return [int(k) for k in found.scalars()]


# --- the restore settle (chapter 11 step 6) ---------------------------------------------------------------

SETTLE_MARKS: Final = (
    'UPDATE phone_sync_marks SET sync_xid = CAST(:settled AS xid8) '
    'WHERE sync_xid >= CAST(:settled AS xid8)'
)
SETTLE_CHECKPOINTS: Final = "UPDATE phone_sync_checkpoints SET ack_xid = '0'::xid8, ack_key1 = 0, ack_key2 = 0, chain_floor = '0'::xid8"
"""Every checkpoint goes below every floor, its chain too: the restored library is not the one any phone acked."""
# upsert kept as written: a restore-time bulk reset of every library's floor
SETTLE_FLOORS: Final = (
    'INSERT INTO phone_sync_floors AS f (project_id, pruned_below) '  # nosec B608  constant fragments; values are bound
    f"SELECT id, CAST(:settled AS xid8) FROM projects WHERE kind = '{LIBRARY}' "
    'ON CONFLICT (project_id) DO UPDATE SET pruned_below = EXCLUDED.pruned_below'
)


def settle_after_restore(session: Session, settled: str) -> None:
    """Synchronous: chapter 11's step 6 runs in a ``Session`` (``services/backup/post_restore.py``)."""
    for statement in (SETTLE_MARKS, SETTLE_CHECKPOINTS, SETTLE_FLOORS):
        session.execute(text(statement), {'settled': settled})


__all__ = [
    'PRUNE_BATCH',
    'Checkpoint',
    'Device',
    'Horizon',
    'Mark',
    'Member',
    'PhotoExtras',
    'album_updated',
    'checkpoints',
    'covered_keys',
    'device',
    'drop_checkpoints',
    'expire_connect_codes',
    'floor',
    'has_hide_rule',
    'horizon',
    'is_library',
    'mark_album',
    'mark_photos',
    'members',
    'page',
    'photo_extras',
    'prune_batch',
    'prune_cutoff',
    'settle_after_restore',
    'stack_changes',
    'store_ack',
]
