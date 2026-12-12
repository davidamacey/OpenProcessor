"""The table of revision 0084 (``phone_uploads``; plan ``docs/design/phone_async_ingest_plan.md`` section 5.1).

One row per upload the server has kept and not finished. It carries ``project_id`` and the forced row-level security
of ``schema_0010``. The names, closed lists and bounds are written out here, never imported from the live code, whose
values may change again; ``tests/db/_phone_uploads_plan.py`` lists the same facts and the models are held to them.

``image_id``, ``of_image_id`` and ``job_id`` are plain columns: the photo does not exist until the job stores it, and
the reaper deletes old finished jobs. ``device_key`` is ``ON DELETE SET NULL`` so a forgotten phone's live rows still
finish. Each index is named for the statement it serves (``src/db/repos/phone_uploads.py``).
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq


ROLES: Final = ('original', 'edited', 'recipe', 'motion')
STATES: Final = ('queued', 'waiting', 'processing', 'failed')
MAX_CRASHES: Final = 3
MAX_CLIENT_NAME_BYTES: Final = 255
MAX_MESSAGE_CHARS: Final = 500

PHONE_UPLOADS: Final = Table(
    'phone_uploads',
    (
        f'upload_key bigint {IDENTITY}',
        PROJECT,
        'device_key bigint NULL -> phone_devices(device_key) SET NULL',
        'role text NOT NULL',
        'content_sha256 bytea NOT NULL',
        'imohash text NOT NULL',
        'size_bytes bigint NOT NULL',
        'kept_key text NOT NULL',
        "extension text NOT NULL DEFAULT ''",
        'image_id uuid NULL',
        'of_image_id uuid NULL',
        'local_ref text NULL',
        'client_name text NULL',
        'state text NOT NULL',
        'due_at timestamptz NOT NULL DEFAULT now()',
        'job_id uuid NULL',
        'crashes smallint NOT NULL DEFAULT 0',
        'last_error_code text NULL',
        'last_error_message text NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('upload_key'),
        uq('uq_phone_uploads_content', 'project_id', 'content_sha256', 'role'),
        ck('role', closed_set('role', ROLES)),
        ck('content_sha256', 'octet_length(content_sha256) = 32'),
        ck('imohash', "imohash ~ '^[0-9a-f]{32}$'"),
        ck('size_bytes', 'size_bytes > 0'),
        ck('state', closed_set('state', STATES)),
        ck('original_id', "(role = 'original') = (image_id IS NOT NULL)"),
        ck('member_of', "(role <> 'original') = (of_image_id IS NOT NULL)"),
        ck('waiting_member', "state <> 'waiting' OR role <> 'original'"),
        ck('failed_code', "state <> 'failed' OR last_error_code IS NOT NULL"),
        ck('crashes', f'crashes >= 0 AND crashes <= {MAX_CRASHES}'),
        ck(
            'client_name',
            f'client_name IS NULL OR octet_length(client_name) <= {MAX_CLIENT_NAME_BYTES}',
        ),
        ck(
            'last_error_message',
            f'last_error_message IS NULL OR char_length(last_error_message) <= {MAX_MESSAGE_CHARS}',
        ),
    ),
)

INDEXES: Final = (
    # Q2: a live original by its answered id (member admission, the presence check, the id of a new upload)
    (
        'CREATE UNIQUE INDEX IF NOT EXISTS uq_phone_uploads_original_id ON phone_uploads (project_id, image_id) '
        "WHERE role = 'original'"
    ),
    # Q3: the drain's claim and the tick's "has due rows"
    (
        'CREATE INDEX IF NOT EXISTS ix_phone_uploads_due ON phone_uploads (project_id, due_at, upload_key) '
        "WHERE state = 'queued'"
    ),
    # Q4: release or fail the members of an original
    (
        'CREATE INDEX IF NOT EXISTS ix_phone_uploads_waiting ON phone_uploads (project_id, of_image_id) '
        "WHERE state = 'waiting'"
    ),
    # Q5: the counts and notes of a page of devices; Q6: the library's live count
    (
        'CREATE INDEX IF NOT EXISTS ix_phone_uploads_device ON phone_uploads '
        '(project_id, device_key, state, updated_at DESC)'
    ),
    # Q8: the rows of a drain that died
    (
        'CREATE INDEX IF NOT EXISTS ix_phone_uploads_processing ON phone_uploads (project_id, job_id) '
        "WHERE state = 'processing'"
    ),
    # the SET NULL of a forgotten phone finds the rows that name it
    (
        'CREATE INDEX IF NOT EXISTS ix_phone_uploads_device_key ON phone_uploads (device_key) '
        'WHERE device_key IS NOT NULL'
    ),
)
