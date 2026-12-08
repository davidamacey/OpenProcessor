"""An import's image is a photo key; the import names no items.

Revision ID: 0017_import_cutover
Revises: 0016b_cluster_runs

15a section 2.1 and 15c lane S7a: ``dataset_import_images.image_id`` (a text wire id) becomes
``photo_key bigint NULL REFERENCES photos ON DELETE SET NULL``, and ``item_ids`` goes. What an import
created is found by its operation (``label_operations.dataset_import_id``, the ``op_id`` of its claims)
and by the ``import_id`` columns of the rows it wrote, so a list of item ids kept on the ledger row
would be a second copy that can disagree with them. The data is re-imported (the owner's rule: a wipe
beats a conversion), so the old ``image_id`` values are not converted.

``ix_dataset_import_images_photo_key`` is the foreign key's index: an erased photo sets the column to
NULL and, without the index, finds its ledger rows by reading the whole table. It is partial because
a skipped or failed image has no photo. ``dataset_imports.dataset_name`` and the provenance table
(``photo_provenance``, kinds ``import`` and ``combine``) exist since ``0010``.

Official documentation read: PostgreSQL 18 ALTER TABLE (DROP COLUMN, ADD CONSTRAINT)
(https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl


revision = '0017_import_cutover'
down_revision = '0016b_cluster_runs'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER TABLE dataset_import_images DROP COLUMN image_id, DROP COLUMN item_ids')
    op.execute('ALTER TABLE dataset_import_images ADD COLUMN photo_key bigint NULL')
    op.execute(
        'ALTER TABLE dataset_import_images ADD CONSTRAINT fk_dataset_import_images_photo_key_photos '
        'FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE SET NULL'
    )
    op.execute(ddl.foreign_key_index_sql('dataset_import_images', 'photo_key', partial=True))
    # undo walks an import's photos by keyset (import_provenance_statement: WHERE import_id = :id
    # AND provenance_key > :after ORDER BY provenance_key LIMIT :n); the foreign key's index on
    # import_id alone cannot give that order, so the planner scanned the primary key and filtered
    op.execute(
        'CREATE INDEX ix_photo_provenance_import_walk ON photo_provenance '
        '(import_id, provenance_key) WHERE import_id IS NOT NULL'
    )


def downgrade() -> None:
    op.execute('DROP INDEX ix_photo_provenance_import_walk')
    op.execute('ALTER TABLE dataset_import_images DROP COLUMN photo_key')
    op.execute(
        'ALTER TABLE dataset_import_images ADD COLUMN image_id text NULL, '
        "ADD COLUMN item_ids text[] NOT NULL DEFAULT '{}'"
    )
