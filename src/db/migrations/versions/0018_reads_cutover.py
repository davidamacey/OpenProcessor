"""No project owns a search index: the index registry, the projection outbox and the prefix go.

Revision ID: 0018_reads_cutover
Revises: 0017f_held_back_index

15c lane S9a: every curation read and write goes through the Postgres record, so a project has no
search index. ``project_indexes`` (the index name of each project role), ``search_projection_tasks``
(the outbox that carried a class rename, merge or cluster partition to the search documents) and the
column ``projects.index_prefix`` (the prefix the index names were built from) have no reader or
writer left. The owner's rule is that a wipe and re-ingest beats a conversion, so nothing is
migrated; an install's old per-project indexes stay in OpenSearch until the operator deletes them
by hand (the upgrade documentation says how).

The downgrade recreates the three as ``0001`` and ``0015`` left them, empty, so the chain goes to
base and back: the column comes back ``NOT NULL`` (added nullable, every stored project given the
prefix the code derived before this revision, then constrained), the two
tables with their key, foreign keys, checks, the partial index of the pending tasks and the
row-level-security policy ``0001`` gave every table with a ``project_id``.

Official documentation read: PostgreSQL 18 DROP TABLE
(https://www.postgresql.org/docs/18/sql-droptable.html: a table's indexes, rules, triggers and
constraints go with it; foreign keys *to* it need ``CASCADE``, and nothing references these two) and
ALTER TABLE (https://www.postgresql.org/docs/18/sql-altertable.html: ``DROP COLUMN`` removes the
column's indexes and table constraints; ``ADD COLUMN`` without a default adds a nullable column
without a rewrite, and ``SET NOT NULL`` validates it afterwards).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0001 import security


revision = '0018_reads_cutover'
down_revision = '0017f_held_back_index'
branch_labels = None
depends_on = None

_DEFAULT_INDEX_PREFIX = 'op_prj_'
_TASK_KINDS = "'class_rename', 'class_merge', 'cluster_partition'"


def upgrade() -> None:
    op.execute('DROP TABLE search_projection_tasks')
    op.execute('DROP TABLE project_indexes')
    op.execute('ALTER TABLE projects DROP COLUMN index_prefix')


def downgrade() -> None:
    # nullable first, so the stored projects are backfilled with what the code derived before 0018
    # (the default prefix ``op_prj_``), then NOT NULL as ``0001`` left it
    op.execute('ALTER TABLE projects ADD COLUMN index_prefix text')
    op.get_bind().execute(
        sa.text('UPDATE projects SET index_prefix = :prefix'), {'prefix': _DEFAULT_INDEX_PREFIX}
    )
    op.execute('ALTER TABLE projects ALTER COLUMN index_prefix SET NOT NULL')
    op.execute(
        'CREATE TABLE project_indexes ('
        'project_id uuid NOT NULL, role text NOT NULL, index_name text NOT NULL, '
        'created_at timestamptz NOT NULL DEFAULT now(), '
        'CONSTRAINT pk_project_indexes PRIMARY KEY (project_id, role), '
        'CONSTRAINT uq_project_indexes_index_name UNIQUE (index_name), '
        "CONSTRAINT ck_project_indexes_role CHECK (role IN ('images', 'items')), "
        'CONSTRAINT fk_project_indexes_project_id_projects '
        'FOREIGN KEY (project_id) REFERENCES projects (id) ON DELETE CASCADE)'
    )
    op.execute(
        'CREATE TABLE search_projection_tasks ('
        'id uuid NOT NULL DEFAULT uuidv7(), project_id uuid NOT NULL, kind text NOT NULL, '
        'payload jsonb NOT NULL, job_id uuid, '
        'created_at timestamptz NOT NULL DEFAULT now(), done_at timestamptz, '
        'CONSTRAINT pk_search_projection_tasks PRIMARY KEY (id), '
        f'CONSTRAINT ck_search_projection_tasks_kind CHECK (kind IN ({_TASK_KINDS})), '
        'CONSTRAINT fk_search_projection_tasks_job_id_jobs '
        'FOREIGN KEY (job_id) REFERENCES jobs (id) ON DELETE SET NULL, '
        'CONSTRAINT fk_search_projection_tasks_project_id_projects '
        'FOREIGN KEY (project_id) REFERENCES projects (id) ON DELETE CASCADE)'
    )
    op.execute(
        'CREATE INDEX ix_search_projection_tasks_pending ON search_projection_tasks (created_at) '
        'WHERE done_at IS NULL'
    )
    for table in ('project_indexes', 'search_projection_tasks'):
        security._enable(table)
        security._policy(
            table,
            f'p_{table}_project',
            security._project_expr(security.DIRECT_POLICY_TABLES[table]),
        )
