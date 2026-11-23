"""The trash of videos and GPS tracks, and the tombstones of erased originals.

Revision ID: 0019f_media_trash
Revises: 0019e_operations_kind_index

Chapter 4 stage 3, lane L-V4 (owner rulings M12 to M14). A video and a GPX track get the photo's safety
net: ``trashed_at`` marks the row as in the trash (the person can restore it for 30 days), one partial
index each serves the trash list, the counts and the expiry probe without touching a live row.

``media_tracks.source_sha256`` is the SHA-256 of the GPX file a track was read from (read by the scan,
which holds the bytes anyway); it is what an erase of a source-folder track records as a tombstone.

``erased_originals`` is the tombstone table (ruling M13): the SHA-256 of an original that was erased
from a read-only source folder, with its size (none for a GPX file, which a scan reads whole anyway) so a scan fingerprints only the videos of that size, per
project, and nothing else about the item. Ingest and the source scan skip a tombstoned hash; an
explicit re-add clears it.

Built without blocking writes (``src/db/migrations/concurrent.py``). Official documentation read:
PostgreSQL 18 CREATE INDEX (partial indexes, building concurrently) and ALTER TABLE ADD COLUMN
(a nullable column without a default is a catalogue change; no table rewrite).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index, drop_index
from src.db.migrations.schema_0010 import security
from src.db.migrations.schema_0010.ddl import PROJECT, Table, pk


revision = '0019f_media_trash'
down_revision = '0019e_operations_kind_index'
branch_labels = None
depends_on = None

ERASED_ORIGINALS = Table(
    'erased_originals',
    (
        PROJECT,
        'content_sha256 bytea NOT NULL',
        'size_bytes bigint NULL',
        'erased_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('project_id', 'content_sha256'),),
)

_INDEXES = {
    'ix_library_videos_trashed': (
        'CREATE INDEX CONCURRENTLY ix_library_videos_trashed ON library_videos '
        '(project_id, trashed_at DESC, video_key DESC) WHERE trashed_at IS NOT NULL'
    ),
    'ix_media_tracks_trashed': (
        'CREATE INDEX CONCURRENTLY ix_media_tracks_trashed ON media_tracks '
        '(project_id, trashed_at DESC, track_key DESC) WHERE trashed_at IS NOT NULL'
    ),
}


def upgrade() -> None:
    op.execute('ALTER TABLE library_videos ADD COLUMN trashed_at timestamptz NULL')
    op.execute('ALTER TABLE media_tracks ADD COLUMN trashed_at timestamptz NULL')
    op.execute('ALTER TABLE media_tracks ADD COLUMN source_sha256 bytea NULL')
    op.execute(ERASED_ORIGINALS.create_sql())
    security.create_policies((ERASED_ORIGINALS,))
    for name, statement in _INDEXES.items():
        build_index(name, statement)


def downgrade() -> None:
    for name in reversed(_INDEXES):
        drop_index(name)
    op.execute('DROP TABLE erased_originals')
    op.execute('ALTER TABLE media_tracks DROP COLUMN source_sha256')
    op.execute('ALTER TABLE media_tracks DROP COLUMN trashed_at')
    op.execute('ALTER TABLE library_videos DROP COLUMN trashed_at')
