"""The embedding space names its vector table and its index; the search-engine field settings go.

Revision ID: 0014_vector_cutover
Revises: 0013_claims_cutover

15a section 6.3: ``embedding_spaces`` gains ``vector_table`` (the qualified name of the space's table
in schema ``vec``, unique) and ``vector_index`` (the ``VectorIndexSpec`` body: method, operator class,
parameters). ``knn_method`` (an OpenSearch k-NN body) and the two checks that tied a box space to a
nested path and a frame space to the images index go.

``index_role``, ``vector_field``, ``state_field`` and ``nested_path`` stay for now: about twenty
readers of other lanes still pass them to search-engine clauses. A new space stores its table name
in ``vector_field`` (the unique key ``uq_embedding_spaces_vector_field`` keeps holding) and nothing
in the other two; the last reader's lane (S9a) drops the four columns and the constraint.

``ix_item_state_detector_confidence`` (``item_state (project_id, detector_confidence DESC, item_key)``,
plain) serves the to_label queue's default sort. ``ix_item_state_audit_report``
(``item_state (project_id, item_key)`` where the item was sampled for audit, is validated and has an
outcome and a detector class name) serves the audit report's verdict scan (``VERDICTS_SQL`` of
``src/db/repos/audit_reads.py``).

The table name is ``vec.v<projects.lock_key>_<target code>_<space_key>`` as
``src.db.vector_ddl.table_name`` builds it. The migration repeats the four target codes in SQL
because it must not import application code that may change; a test compares both.

Official documentation read: PostgreSQL 18 ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html), pgvector 0.8 README "Indexing", "HNSW".
"""

from __future__ import annotations

from alembic import op


revision = '0014_vector_cutover'
down_revision = '0013_claims_cutover'
branch_labels = None
depends_on = None

# Gate B's settings (results of the vector-store sweep): HNSW, m 16, ef_construction 128, cosine on
# half-precision vectors.
DEFAULT_INDEX = (
    '{"method": "hnsw", "operator_class": "halfvec_cosine_ops", "m": 16, "ef_construction": 128}'
)


def upgrade() -> None:
    op.execute('ALTER TABLE embedding_spaces ADD COLUMN vector_table text')
    op.execute(
        f"ALTER TABLE embedding_spaces ADD COLUMN vector_index jsonb NOT NULL DEFAULT '{DEFAULT_INDEX}'"
    )
    op.execute('ALTER TABLE embedding_spaces ALTER COLUMN vector_index DROP DEFAULT')
    op.execute(
        "UPDATE embedding_spaces s SET vector_table = 'vec.v' || p.lock_key || '_' || "
        "CASE s.target WHEN 'item' THEN 'i' WHEN 'box' THEN 'b' WHEN 'frame' THEN 'f' ELSE 't' END "
        "|| '_' || s.space_key FROM projects p WHERE p.id = s.project_id"
    )
    op.execute('ALTER TABLE embedding_spaces ALTER COLUMN vector_table SET NOT NULL')
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT uq_embedding_spaces_vector_table '
        'UNIQUE (vector_table)'
    )
    # the to_label queue's default sort (lane S2b): one keyset walk per project in confidence order
    op.execute(
        'CREATE INDEX ix_item_state_detector_confidence ON item_state '
        '(project_id, detector_confidence DESC, item_key)'
    )
    # the audit report's verdict scan (lane S2b): only the sampled, validated, judged items
    op.execute(
        'CREATE INDEX ix_item_state_audit_report ON item_state (project_id, item_key) '
        'WHERE audit_sample AND class_validated AND audit_outcome IS NOT NULL '
        'AND detector_class_name IS NOT NULL'
    )
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN knn_method')
    op.execute(
        'ALTER TABLE embedding_spaces DROP CONSTRAINT ck_embedding_spaces_box_has_nested_path'
    )
    op.execute('ALTER TABLE embedding_spaces DROP CONSTRAINT ck_embedding_spaces_frame_in_images')


def downgrade() -> None:
    op.execute('DROP INDEX ix_item_state_audit_report')
    op.execute('DROP INDEX ix_item_state_detector_confidence')
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT ck_embedding_spaces_frame_in_images '
        "CHECK ((target = 'frame') = (index_role = 'images')) NOT VALID"
    )
    op.execute(
        'ALTER TABLE embedding_spaces ADD CONSTRAINT ck_embedding_spaces_box_has_nested_path '
        "CHECK ((target = 'box') = (nested_path IS NOT NULL)) NOT VALID"
    )
    op.execute("ALTER TABLE embedding_spaces ADD COLUMN knn_method jsonb NOT NULL DEFAULT '{}'")
    op.execute('ALTER TABLE embedding_spaces ALTER COLUMN knn_method DROP DEFAULT')
    op.execute('ALTER TABLE embedding_spaces DROP CONSTRAINT uq_embedding_spaces_vector_table')
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN vector_index')
    op.execute('ALTER TABLE embedding_spaces DROP COLUMN vector_table')
