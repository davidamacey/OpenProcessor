"""The index that finds the track covering a moment.

Revision ID: 0019c_media_track_span
Revises: 0019a_entity_machine_name

Chapter 4, lane L-A2. A photo's detail names the track whose time range holds the photo's time
(``covering_track`` in ``src/db/repos/library_photo_reads.py``). "Start at or before, end at or after" is
two bounds on two columns, which a B-tree on ``(project_id, start_utc)`` cannot serve exactly: it reads every
earlier track and filters. The built-in GiST operator class for range types answers ``range @> point``
directly, so the index is a GiST index on ``tstzrange(start_utc, end_utc, '[]')`` and the read tests the same
expression. ``project_id`` is not in the index (equality on a uuid in GiST needs the ``btree_gist``
extension, which the deployment does not install); the read's ``project_id`` test filters the few rows the
range already named.

Built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 range types and their GiST support
(https://www.postgresql.org/docs/18/rangetypes.html#RANGETYPES-INDEXING), GiST built-in operator classes
(https://www.postgresql.org/docs/18/gist.html#GIST-BUILTIN-OPCLASSES) and CREATE INDEX CONCURRENTLY
(https://www.postgresql.org/docs/18/sql-createindex.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0019c_media_track_span'
down_revision = '0019a_entity_machine_name'
branch_labels = None
depends_on = None

_INDEX = 'ix_media_tracks_span'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON media_tracks USING gist '
        "(tstzrange(start_utc, end_utc, '[]'))",
    )


def downgrade() -> None:
    drop_index(_INDEX)
