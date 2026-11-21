"""The photos each export holds, and the indexes of the read that walks from a photo to a model.

Revision ID: 0017a_export_members
Revises: 0017_import_cutover

15c lane S7b-i. ``dataset_export_photos`` lists the photos of one ``dataset_exports`` row (a model
sees them, so a photo of a trained model is never deleted: owner, 17 November). It is deleted with
its export (``ON DELETE CASCADE``) and with the photo (the erasure catalogue lists it). Its primary key
serves the insert and the cascade from an export; ``ix_dataset_export_photos_photo_key`` serves the
read "which exports hold this photo" and the cascade from a photo; ``ix_dataset_export_photos_project_id``
serves the cascade of a project delete (15a section 1: every foreign key that can be deleted is indexed).

The read of lane S8c walks photo, export, run, model. Its two joins from an export to its runs and
from a run to its models use the two partial indexes below, which hold only the linked rows.

Official documentation read: PostgreSQL 18 CREATE INDEX and partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), CREATE TABLE (foreign keys, ON DELETE).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0010.ddl import PROJECT, Table, pk


# coordinator sets at merge
revision = '0017a_export_members'
down_revision = '0016_gate_skip'
branch_labels = None
depends_on = None

_MEMBERS = Table(
    'dataset_export_photos',
    (
        'export_id uuid NOT NULL -> dataset_exports(id) CASCADE',
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
    ),
    (pk('export_id', 'photo_key'),),
)

_INDEXES = (
    ddl.foreign_key_index_sql('dataset_export_photos', 'project_id', partial=False),
    ddl.foreign_key_index_sql('dataset_export_photos', 'photo_key', partial=False),
    ddl.foreign_key_index_sql('training_runs', 'dataset_export_id', partial=True),
    ddl.foreign_key_index_sql('models', 'training_run_id', partial=True),
)


def upgrade() -> None:
    ddl.create((_MEMBERS,))
    security.create_policies((_MEMBERS,))
    for statement in _INDEXES:
        op.execute(statement)


def downgrade() -> None:
    op.execute('DROP INDEX ix_models_training_run_id')
    op.execute('DROP INDEX ix_training_runs_dataset_export_id')
    op.execute('DROP TABLE dataset_export_photos')
