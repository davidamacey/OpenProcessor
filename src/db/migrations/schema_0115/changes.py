"""The frozen literals of revision 0115 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (``docs/design/share_upload_reservations_plan.md``):

* ``share_upload_reservations``: one row per upload in progress through a share link, the files and bytes it holds
  on the link while its photos are stored. A row counts only while it is young, so a server that dies in between
  leaves nothing that lasts.

The two indexes are the sum of a link's live rows ``(link_key, created_at)``, which also serves the cascade of a
deleted link, and the sweep's ``(created_at)``; ``project_id`` has its own for the cascade of a deleted library.
An empty table and its indexes are built with ``CREATE TABLE`` and ``CREATE INDEX`` (nothing to lock but the two
referenced tables, for the foreign keys).
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, pk


LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""

SHARE_UPLOAD_RESERVATIONS: Final = Table(
    'share_upload_reservations',
    (
        f'reservation_key bigint {IDENTITY}',
        PROJECT,
        'link_key bigint NOT NULL -> share_links(link_key) CASCADE',
        'files integer NOT NULL',
        'bytes bigint NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('reservation_key'),
        ck('files', 'files > 0'),
        ck('bytes', 'bytes >= 0'),
    ),
)
TABLES: Final = (SHARE_UPLOAD_RESERVATIONS,)

INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_share_upload_reservations_link '
        'ON share_upload_reservations (link_key, created_at)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_share_upload_reservations_created_at '
        'ON share_upload_reservations (created_at)'
    ),
    (
        'CREATE INDEX IF NOT EXISTS ix_share_upload_reservations_project_id '
        'ON share_upload_reservations (project_id)'
    ),
)
