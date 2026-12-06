"""Every vector table's primary key carries the row's project, so a key probe under row security is index-only.

Revision ID: 0057_vector_key_cover
Revises: 0056_playable_attempts

Lane c-w34db. The pool count of the cluster refresh (every two minutes per project) and the search coverage count
test each candidate's vector by a probe of the vector table's key (``vector_search.count_filtered``). The table is
read under forced row-level security whose policy tests ``project_id``, which the key (``subject_key``) did not
hold: every probe read a heap row of about 2 kB (the vector is inline) to answer the policy. The key becomes
``PRIMARY KEY (subject_key) INCLUDE (project_id)``, the form ``src/db/vector_ddl.py`` gives a new space's table,
and the probe is an index-only scan.

Each table's key is rebuilt concurrently under a staging name and swapped in by one ``ALTER TABLE ... DROP
CONSTRAINT, ADD CONSTRAINT ... PRIMARY KEY USING INDEX`` (``schema_0057``), as ``op_vector``, the tables' owner,
outside a transaction; writes go on during the build. The downgrade swaps a key without the carried column back.

Official documentation read: PostgreSQL 18 CREATE INDEX (``INCLUDE``, building indexes concurrently,
https://www.postgresql.org/docs/18/sql-createindex.html), ALTER TABLE (``ADD table_constraint_using_index``,
https://www.postgresql.org/docs/18/sql-altertable.html), Index-Only Scans and Covering Indexes
(https://www.postgresql.org/docs/18/indexes-index-only-scans.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0057 import apply


revision = '0057_vector_key_cover'
down_revision = '0056_playable_attempts'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
