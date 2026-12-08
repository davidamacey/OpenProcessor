"""The five tables of revision 0039 (chapter 16 INTERFACE section 4), each listed after the tables it references.

Every table has ``project_id`` and the forced row-level-security policy of ``schema_0010``. Closed lists and
bounds are read from the model constants (``src/db/models/phone.py``), so a check and its model cannot differ.
``phone_sync_marks`` has no foreign key to its subject: a mark outlives its photo, album or membership as a
tombstone. ``phone_connect_codes.user_key`` gains its foreign key to ``users`` when chapter 13 joins this line.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.models.phone import (
    CHALLENGE_CHARS,
    CODE_HASH_BYTES,
    MARK_ALBUM_MEMBER,
    MARK_KINDS,
    PLATFORMS,
)
from src.schemas.curation.phone import MAX_DEVICE_NAME, MAX_LAST_ERROR


_KINDS = ck('kind', f'kind IN ({", ".join(str(k) for k in MARK_KINDS)})')
_PLATFORM = ck('platform', closed_set('platform', PLATFORMS))

PHONE_DEVICES = Table(
    'phone_devices',
    (
        f'device_key bigint {IDENTITY}',
        PROJECT,
        'device_id uuid NOT NULL',
        'credential_ref uuid NOT NULL',
        'name text NOT NULL',
        'platform text NOT NULL',
        'os_version text NOT NULL',
        'app_version text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'last_seen_at timestamptz NOT NULL DEFAULT now()',
        'last_backup_at timestamptz NULL',
        'backed_up integer NOT NULL DEFAULT 0',
        'waiting integer NOT NULL DEFAULT 0',
        'failed integer NOT NULL DEFAULT 0',
        'last_error text NULL',
        "settings jsonb NOT NULL DEFAULT '{}'",
    ),
    (
        pk('device_key'),
        uq('uq_phone_devices_device_id', 'project_id', 'device_id'),
        _PLATFORM,
        ck('last_error', f'last_error IS NULL OR char_length(last_error) <= {MAX_LAST_ERROR}'),
    ),
)

PHONE_SYNC_CHECKPOINTS = Table(
    'phone_sync_checkpoints',
    (
        'device_key bigint NOT NULL -> phone_devices(device_key) CASCADE',
        PROJECT,
        'kind smallint NOT NULL',
        'ack_xid xid8 NOT NULL',
        'ack_key1 bigint NOT NULL',
        'ack_key2 bigint NOT NULL',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('device_key', 'kind'), _KINDS),
)

PHONE_SYNC_MARKS = Table(
    'phone_sync_marks',
    (
        PROJECT,
        'kind smallint NOT NULL',
        'key1 bigint NOT NULL',
        'key2 bigint NOT NULL DEFAULT 0',
        'wire1 uuid NOT NULL',
        'wire2 uuid NULL',
        'deleted boolean NOT NULL',
        'sync_xid xid8 NOT NULL DEFAULT pg_current_xact_id()',
    ),
    (
        pk('project_id', 'kind', 'key1', 'key2'),
        _KINDS,
        ck('member', f'(kind = {MARK_ALBUM_MEMBER}) = (wire2 IS NOT NULL)'),
    ),
)

PHONE_CONNECT_CODES = Table(
    'phone_connect_codes',
    (
        'code_sha256 bytea NOT NULL',
        'user_key bigint NOT NULL',
        PROJECT,
        'device_name text NOT NULL',
        'platform text NOT NULL',
        'challenge text NOT NULL',
        'state text NOT NULL',
        'expires_at timestamptz NOT NULL',
        'used_at timestamptz NULL',
    ),
    (
        pk('code_sha256'),
        ck('code_sha256', f'octet_length(code_sha256) = {CODE_HASH_BYTES}'),
        ck('device_name', f'char_length(device_name) BETWEEN 1 AND {MAX_DEVICE_NAME}'),
        _PLATFORM,
        ck('challenge', f'char_length(challenge) = {CHALLENGE_CHARS}'),
    ),
)

PHONE_SYNC_FLOORS = Table(
    'phone_sync_floors',
    (PROJECT, 'pruned_below xid8 NOT NULL'),
    (pk('project_id'),),
)

TABLES: tuple[Table, ...] = (
    PHONE_DEVICES,
    PHONE_SYNC_CHECKPOINTS,
    PHONE_SYNC_MARKS,
    PHONE_CONNECT_CODES,
    PHONE_SYNC_FLOORS,
)

# foreign keys that no key leads with (15a section 1, "Indexes"): the cascade of a deleted project
FOREIGN_KEY_INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_phone_sync_checkpoints_project_id ON phone_sync_checkpoints (project_id)',
    'CREATE INDEX ix_phone_connect_codes_project_id ON phone_connect_codes (project_id)',
)
