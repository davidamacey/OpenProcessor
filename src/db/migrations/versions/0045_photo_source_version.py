"""``photos.source_version``: the version of the file a photo's current content came from.

Revision ID: 0045_photo_source_version
Revises: 0044_place_aliases

A photo edited in place stays one photo (``docs/design/changed_file_same_photo_plan.md``). A folder file's version is
``"<mtime_ns>:<size>"`` of the bytes the Rust front hashed; the photo records the version its current content came
from, so a later ingest of the same key tells an edit (a newer version) from bit rot (the same mtime and size) and from
a touch (a new mtime over the same bytes). ``NULL`` means unknown: a photo stored before this revision, or one with no
folder file (an upload, a store original, an object source). The ``source_backfill`` job's ``source_version`` step
fills the folder photos from the ingest queue's rows; ingest fills it for every new folder photo from here on.

One nullable column and nothing else. ``ADD COLUMN`` without a default changes only the catalogue, so it rewrites no
row and needs no ``CONCURRENTLY`` build, and there is no data step. No index: the column is read with the photo's
other columns by the storage-key probe (``ix_photos_storage_key``) and by primary key, never searched by value. No
unique index on ``(project_id, storage_key)`` either: a repoint onto a key a ``missing`` photo still holds and a
combine of two versions of one shared key must stay possible, so ingest keeps one present photo per folder key under
a transaction advisory lock (plan section 8). ``ix_photos_storage_key`` and ``ix_photos_storage_key_c`` stay.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``: a column with no default is added without a
table rewrite; ``DROP COLUMN``; https://www.postgresql.org/docs/18/sql-altertable.html); SQLAlchemy 2.0 Core
``Column`` and ``Index`` (https://docs.sqlalchemy.org/en/20/core/metadata.html); Alembic ``op.execute``
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op


revision = '0045_photo_source_version'
down_revision = '0044_place_aliases'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('photos', sa.Column('source_version', sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column('photos', 'source_version')
