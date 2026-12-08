"""A space names its vector table, not a search index: the three search columns of ``embedding_spaces`` go.

Revision ID: 0018a_embedding_space_columns
Revises: 0018_reads_cutover

15c lane S9f: with the search clauses, readers and plumbing gone, nothing reads
``embedding_spaces.index_role`` (which search index held the space), ``state_field`` (the search
field of the embedding state) or ``nested_path`` (the nested path of a box space's vectors).
``vector_field`` stays: it is the space's identity in the cluster tables (``embedding_field``).
Its unique key loses ``index_role`` and becomes ``(project_id, vector_field)``, so the one row
that could collide, a frame space holding the legacy item field next to the item space (they
differed only by ``index_role``), is renamed to its vector table first, the name a frame space
takes since this revision. ``ck_embedding_spaces_index_role`` goes with its column.

The downgrade restores the columns on a database that holds rows: each is added nullable, filled
with what the code derived before this revision (``index_role`` from the target, ``nested_path`` of
a box space from its field or the ``boxvec_`` form, ``state_field`` of the legacy item space), then
constrained as ``0002`` and ``0014`` left them (the two checks ``0014`` dropped come back in its own
downgrade, ``NOT VALID``, and hold for what is filled here).

Official documentation read: PostgreSQL 18 ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html: ``DROP COLUMN`` also drops the table
constraints that involve the column, ``ADD COLUMN`` without a default adds a nullable column
without a rewrite, ``SET NOT NULL`` validates it afterwards, ``ADD CONSTRAINT UNIQUE`` builds the
index and fails when two rows are equal).
"""

from __future__ import annotations

from alembic import op


revision = '0018a_embedding_space_columns'
down_revision = '0018_reads_cutover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute('ALTER TABLE embedding_spaces DROP CONSTRAINT uq_embedding_spaces_vector_field')
    op.execute(
        'UPDATE embedding_spaces e SET vector_field = e.vector_table '
        "WHERE e.target = 'frame' AND EXISTS (SELECT 1 FROM embedding_spaces o "
        'WHERE o.project_id = e.project_id AND o.vector_field = e.vector_field AND o.id <> e.id)'
    )
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN index_role')
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN state_field')
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN nested_path')
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT uq_embedding_spaces_vector_field '
        'UNIQUE (project_id, vector_field)'
    )


def downgrade() -> None:
    op.execute('ALTER TABLE embedding_spaces DROP CONSTRAINT uq_embedding_spaces_vector_field')
    op.execute('ALTER TABLE embedding_spaces ADD COLUMN index_role text')
    op.execute('ALTER TABLE embedding_spaces ADD COLUMN state_field text')
    op.execute('ALTER TABLE embedding_spaces ADD COLUMN nested_path text')
    op.execute(
        "UPDATE embedding_spaces SET index_role = CASE WHEN target = 'frame' "
        "THEN 'images' ELSE 'items' END"
    )
    op.execute(
        "UPDATE embedding_spaces SET state_field = 'embedding_state' "
        "WHERE target = 'item' AND vector_field = 'pe_embedding'"
    )
    # a box space the 0.6.0 way: the nested list is the field without its ``.embedding`` leaf; a
    # box space named by its table has the ``boxvec_<space key>`` list
    op.execute(
        "UPDATE embedding_spaces SET nested_path = CASE WHEN vector_field LIKE '%.embedding' "
        "THEN left(vector_field, -length('.embedding')) ELSE 'boxvec_' || space_key END "
        "WHERE target = 'box'"
    )
    op.execute('ALTER TABLE embedding_spaces ALTER COLUMN index_role SET NOT NULL')
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT ck_embedding_spaces_index_role '
        "CHECK (index_role IN ('images', 'items'))"
    )
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT uq_embedding_spaces_vector_field '
        'UNIQUE (project_id, index_role, vector_field)'
    )
