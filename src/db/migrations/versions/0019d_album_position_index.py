"""The index that pages an album's photos in the person's own order.

Revision ID: 0019d_album_position_index
Revises: 0019c_media_track_span

Chapter 4, lane L-A5. An album page in the order ``position`` is a keyset over the album's
``membership_state`` rows: ``entity_key = :album`` then ``(position, subject_key)`` after the cursor, read
off the index in its own order with no sort. The primary key ``(entity_key, subject_kind, subject_key)``
finds a member but cannot give the order, and an album can hold tens of thousands of photos, so sorting
them per request is not an option. A new member and a move each write one ``position``; the partial
predicate keeps the keyword and person rows (``subject_kind`` other than ``photo`` never an album's
member) out of it.

Built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html) and indexes and ORDER BY
(https://www.postgresql.org/docs/18/indexes-ordering.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0019d_album_position_index'
down_revision = '0019c_media_track_span'
branch_labels = None
depends_on = None

_INDEX = 'ix_membership_state_position'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON membership_state '
        "(entity_key, position, subject_key) WHERE subject_kind = 'photo'",
    )


def downgrade() -> None:
    drop_index(_INDEX)
