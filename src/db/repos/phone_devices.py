"""The statements of the phone devices: the registration, the Phones list, the forget (chapter 16 S6) and the
longest open transaction that holds the feed back.

Every function takes a session already inside ``project_tx`` and never commits; each statement is a module
constant so the plan test reads the very text the code sends.

* ``UPSERT_SQL``: a device by ``(project_id, device_id)`` (``uq_phone_devices_device_id``). The conflict arm
  updates only a row whose ``credential_ref`` is the caller's, so a device of another credential is never
  written and the statement returns no row for it, in one round trip with no read-then-write gap
  (PostgreSQL 18, INSERT, "ON CONFLICT Clause", https://www.postgresql.org/docs/18/sql-insert.html).
* ``PAGE_SQL`` (S6): the Phones list keyset on ``(last_seen_at, device_key)``, newest first, on
  ``ix_phone_devices_seen``; the first page binds an infinite time and the largest key, so one statement
  serves every page.
* ``COUNT_SQL``: the devices of the library, counted up to a cap.
* ``PRESENT_SQL`` (S7): which of up to 1,000 content ids the library holds, by ``uq_photos_image_id``.
* ``VERIFY_SQL`` (S9): the same ids with the SHA-256 and the storage key the verify answer compares and asks
  the front about, and whether the photo is in the server's trash (up to 500 ids; ``photo_state`` by its
  primary key).
* ``VERIFY_MEMBERS_SQL`` (S9b): the Live clips, edits and edit recipes of the same ids, each with its own SHA-256
  and storage key, the answer to a file the phone verifies under its photo's image id (the same ids,
  ``uq_photos_image_id``, then the primary key of ``photo_files``).
* ``LAG_SQL``: how long the transaction that holds the feed's horizon has been open.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import JSONB


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

_COLUMNS: Final = (
    'device_key, device_id, credential_ref, name, platform, os_version, app_version, created_at, '
    'last_seen_at, last_backup_at, backed_up, waiting, failed, last_error, settings, in_flight, pass_total, '
    'pass_state, pass_started_at'
)
FIRST_SEEN: Final = dt.datetime.max.replace(tzinfo=dt.UTC)
"""The keyset of the first page: after "the end of time", so every device is before it."""
LAST_KEY: Final = 2**63 - 1

# upsert kept as written: last_seen_at moves on every write and last_backup_at keeps the old value when none is given
UPSERT_SQL = text(
    f"""INSERT INTO phone_devices
  (project_id, device_id, credential_ref, name, platform, os_version, app_version, last_backup_at,
   backed_up, waiting, failed, last_error, settings, in_flight, pass_total, pass_state, pass_started_at)
VALUES (:project, :device, :credential, :name, :platform, :os, :app, :last_backup, :backed_up, :waiting,
        :failed, :last_error, :settings, :in_flight, :pass_total, :pass_state, :pass_started)
ON CONFLICT (project_id, device_id) DO UPDATE SET
  name = EXCLUDED.name, platform = EXCLUDED.platform, os_version = EXCLUDED.os_version,
  app_version = EXCLUDED.app_version, last_seen_at = now(),
  last_backup_at = COALESCE(EXCLUDED.last_backup_at, phone_devices.last_backup_at),
  backed_up = EXCLUDED.backed_up, waiting = EXCLUDED.waiting, failed = EXCLUDED.failed,
  last_error = EXCLUDED.last_error, settings = EXCLUDED.settings, in_flight = EXCLUDED.in_flight,
  pass_total = EXCLUDED.pass_total, pass_state = EXCLUDED.pass_state,
  pass_started_at = EXCLUDED.pass_started_at
WHERE phone_devices.credential_ref = EXCLUDED.credential_ref
RETURNING {_COLUMNS}"""  # nosec B608
).bindparams(bindparam('settings', type_=JSONB))

BY_ID_SQL = text(
    f'SELECT {_COLUMNS} FROM phone_devices WHERE project_id = :project AND device_id = :device'  # nosec B608
)

DELETE_SQL = text(
    'DELETE FROM phone_devices WHERE project_id = :project AND device_id = :device RETURNING device_key'
)

# row-comparison keyset kept: baselined in rls_leakproof.txt with its plan test; the range form (queries.keyset.range_after) changes the plan and needs a plan test against PostgreSQL first
PAGE_SQL = text(
    f"""SELECT {_COLUMNS} FROM phone_devices
WHERE project_id = :project AND (last_seen_at, device_key) < (:seen, :after)
ORDER BY last_seen_at DESC, device_key DESC
LIMIT :n"""  # nosec B608
)

COUNT_SQL = text(
    'SELECT count(*) FROM (SELECT 1 FROM phone_devices WHERE project_id = :project LIMIT :cap) c'
)

PRESENT_SQL = text(
    'SELECT image_id FROM photos WHERE project_id = :project AND image_id = ANY(:ids)'  # nosec B608
)

VERIFY_SQL = text(
    'SELECT p.image_id, p.content_sha256, p.storage_key, (s.trashed_at IS NOT NULL) AS trashed '  # nosec B608
    'FROM photos p LEFT JOIN photo_state s ON s.photo_key = p.photo_key '
    'WHERE p.project_id = :project AND p.image_id = ANY(:ids)'
)

VERIFY_MEMBERS_SQL = text(
    'SELECT p.image_id, f.content_sha256, f.storage_key '  # nosec B608
    'FROM photos p JOIN photo_files f ON f.photo_key = p.photo_key AND f.project_id = p.project_id '
    "WHERE p.project_id = :project AND p.image_id = ANY(:ids) AND f.role IN ('motion', 'edited', 'recipe') "
    "AND f.source_state = 'present' AND f.content_sha256 IS NOT NULL"
)

# The horizon of the feed is the oldest transaction id still running (``pg_snapshot_xmin``): the backend that
# holds that id has been open since its ``xact_start``. A backend the role may not see has no ``xact_start``
# and counts as no lag, never as a made-up one.
LAG_SQL = text(
    """SELECT COALESCE(EXTRACT(EPOCH FROM now() - min(xact_start))::bigint, 0) AS lag_s
FROM pg_stat_activity
WHERE backend_xid IS NOT NULL
  AND backend_xid::text::bigint = pg_snapshot_xmin(pg_current_snapshot())::text::bigint % 4294967296"""
)


@dataclass(frozen=True)
class DeviceRow:
    device_key: int
    device_id: uuid.UUID
    credential_ref: uuid.UUID
    name: str
    platform: str
    os_version: str
    app_version: str
    created_at: dt.datetime
    last_seen_at: dt.datetime
    last_backup_at: dt.datetime | None
    backed_up: int
    waiting: int
    failed: int
    last_error: str | None
    settings: Mapping[str, Any]
    in_flight: int = 0
    pass_total: int = 0
    pass_state: str = 'idle'
    pass_started_at: dt.datetime | None = None


@dataclass(frozen=True)
class VerifyFile:
    """One kept file of a photo beside its original: what that file is verified against (its own bytes)."""

    content_sha256: bytes
    storage_key: str


@dataclass(frozen=True)
class VerifyRow:
    """What verify compares: the photo's SHA-256 (``None`` before it is hashed) and its kept original's key."""

    content_sha256: bytes | None
    storage_key: str
    trashed: bool = False
    """In the server's trash: the trash expires, so the phone must not delete its copy on this photo's word."""
    members: tuple[VerifyFile, ...] = ()
    """The photo's kept Live clips, edits and edit recipes: a phone sends each under the photo's image id, so it is
    matched here by its own SHA-256."""


def _row(r: Any) -> DeviceRow:
    return DeviceRow(
        device_key=r.device_key,
        device_id=r.device_id,
        credential_ref=r.credential_ref,
        name=r.name,
        platform=r.platform,
        os_version=r.os_version,
        app_version=r.app_version,
        created_at=r.created_at,
        last_seen_at=r.last_seen_at,
        last_backup_at=r.last_backup_at,
        backed_up=r.backed_up,
        waiting=r.waiting,
        failed=r.failed,
        last_error=r.last_error,
        settings=r.settings,
        in_flight=r.in_flight,
        pass_total=r.pass_total,
        pass_state=r.pass_state,
        pass_started_at=r.pass_started_at,
    )


async def upsert_device(
    session: AsyncSession,
    project: uuid.UUID,
    device_id: uuid.UUID,
    credential: uuid.UUID,
    *,
    name: str,
    platform: str,
    os_version: str,
    app_version: str,
    last_backup_at: dt.datetime | None,
    backed_up: int,
    waiting: int,
    failed: int,
    last_error: str | None,
    settings: Mapping[str, Any],
    in_flight: int = 0,
    pass_total: int = 0,
    pass_state: str = 'idle',
    pass_started_at: dt.datetime | None = None,
) -> DeviceRow | None:
    """Register the device or update the one this credential owns; ``None`` when another credential
    owns the row (nothing is written)."""
    found = (
        await session.execute(
            UPSERT_SQL,
            {
                'project': project,
                'device': device_id,
                'credential': credential,
                'name': name,
                'platform': platform,
                'os': os_version,
                'app': app_version,
                'last_backup': last_backup_at,
                'backed_up': backed_up,
                'waiting': waiting,
                'failed': failed,
                'last_error': last_error,
                'settings': dict(settings),
                'in_flight': in_flight,
                'pass_total': pass_total,
                'pass_state': pass_state,
                'pass_started': pass_started_at,
            },
        )
    ).first()
    return None if found is None else _row(found)


async def device_by_id(
    session: AsyncSession, project: uuid.UUID, device_id: uuid.UUID
) -> DeviceRow | None:
    found = (await session.execute(BY_ID_SQL, {'project': project, 'device': device_id})).first()
    return None if found is None else _row(found)


async def delete_device(session: AsyncSession, project: uuid.UUID, device_id: uuid.UUID) -> bool:
    """Delete the device row; its checkpoints go with it (``ON DELETE CASCADE``)."""
    found = await session.execute(DELETE_SQL, {'project': project, 'device': device_id})
    return found.first() is not None


async def device_page(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    after: tuple[dt.datetime, int] | None,
    limit: int,
) -> list[DeviceRow]:
    """``limit`` devices, most recently seen first, after the keyset ``after``."""
    seen, key = after if after is not None else (FIRST_SEEN, LAST_KEY)
    rows = await session.execute(
        PAGE_SQL, {'project': project, 'seen': seen, 'after': key, 'n': limit}
    )
    return [_row(r) for r in rows]


async def device_count(session: AsyncSession, project: uuid.UUID, cap: int) -> int:
    return int((await session.execute(COUNT_SQL, {'project': project, 'cap': cap})).scalar_one())


async def feed_lag_seconds(session: AsyncSession) -> int:
    """Seconds the oldest running transaction has been open (0 when none is visible to this role)."""
    return int((await session.execute(LAG_SQL)).scalar_one())


async def present_image_ids(
    session: AsyncSession, project: uuid.UUID, image_ids: list[uuid.UUID]
) -> set[uuid.UUID]:
    """The ids among ``image_ids`` the library holds (S7)."""
    if not image_ids:
        return set()
    found = await session.execute(PRESENT_SQL, {'project': project, 'ids': image_ids})
    return {r.image_id for r in found}


async def verify_rows(
    session: AsyncSession, project: uuid.UUID, image_ids: list[uuid.UUID]
) -> dict[uuid.UUID, VerifyRow]:
    """The SHA-256 and storage key of each id the library holds, with its kept members (S9, S9b)."""
    if not image_ids:
        return {}
    found = await session.execute(VERIFY_SQL, {'project': project, 'ids': image_ids})
    rows = list(found)
    members: dict[uuid.UUID, list[VerifyFile]] = {}
    for r in await session.execute(VERIFY_MEMBERS_SQL, {'project': project, 'ids': image_ids}):
        members.setdefault(r.image_id, []).append(
            VerifyFile(bytes(r.content_sha256), r.storage_key)
        )
    return {
        r.image_id: VerifyRow(
            None if r.content_sha256 is None else bytes(r.content_sha256),
            r.storage_key,
            trashed=bool(r.trashed),
            members=tuple(members.get(r.image_id, ())),
        )
        for r in rows
    }
