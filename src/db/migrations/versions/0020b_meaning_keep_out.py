"""``meaning_keep_out``: the photos a utility meaning keeps out of created outputs without listing them.

Revision ID: 0020b_meaning_keep_out
Revises: 0020a_utility_by_metadata

A utility meaning (a screenshot, a document, a receipt) has two limits per image model. Its photo
threshold is fitted for precision: a photo at or above it is listed under the meaning
(``entity_edges`` and ``membership_state``). Its keep-out limit is fitted for recall (the chapter 5
memories bar is zero utility photos in a created output): a photo between the two is not listed but
must still stay out of every memory, featured day and slideshow. This table holds those pairs, written
by the meanings build as a difference, read by the created-output clause
(``src/db/queries/library_filter/meanings.py``) as a probe of its primary key, which leads with the photo.

``project_id`` and the forced row-level-security policy of ``schema_0010``; the foreign keys cascade
from the photo and from the meaning entity (erasure and a meaning's removal take the rows with them);
``ix_meaning_keep_out_entity_key`` serves the cascade from ``entities``. Official documentation read:
PostgreSQL 18 CREATE TABLE and Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic ``op.execute``
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0010.ddl import PROJECT, Table, pk


revision = '0020b_meaning_keep_out'
down_revision = '0020a_utility_by_metadata'
branch_labels = None
depends_on = None

MEANING_KEEP_OUT = Table(
    'meaning_keep_out',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'entity_key bigint NOT NULL -> entities(entity_key) CASCADE',
        PROJECT,
        'score real NOT NULL',
    ),
    (pk('photo_key', 'entity_key'),),
)
INDEXES = (
    'CREATE INDEX ix_meaning_keep_out_entity_key ON meaning_keep_out (entity_key)',
    'CREATE INDEX ix_meaning_keep_out_project_id ON meaning_keep_out (project_id)',
)


def upgrade() -> None:
    ddl.create((MEANING_KEEP_OUT,))
    security.create_policies((MEANING_KEEP_OUT,))
    for statement in INDEXES:
        op.execute(statement)


def downgrade() -> None:
    op.execute('DROP TABLE meaning_keep_out')
