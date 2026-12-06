"""Every embedding space's vector index becomes a VectorChord ``vchordrq`` index.

Revision ID: 0054_vchord_indexes
Revises: 0053_autovacuum_tuning

Lane c-vchord (owner decision 27 Nov 2026, docs/research/vector_index_vectorchord.md). pgvector's HNSW graph
must sit in memory to be fast and builds slowly (1,914 CPU-s at 957k vectors against 206 for vchordrq); VectorChord's
``vchordrq`` (IVF lists with RaBitQ codes, reranked from the table) builds 9 times faster and, with
``rerank_in_table``, is a tenth of the HNSW index's size at the same recall. The image (docker/postgres) ships
the maintained fork pgsty/vchord 1.5.0 and the bootstrap creates the extension (``src/db/roles.py``).

The spec of every space (``embedding_spaces.vector_index``) is rewritten to the vchordrq body, its lists sized from
the table's row estimate, and each table's HNSW index is swapped for a vchordrq index built concurrently
(``src/db/migrations/schema_0054/apply.py``: as ``op_vector``, the tables' owner, outside a transaction). Nothing
blocks reads or writes. Time on a live library: the build is CPU-bound, about 206 CPU-s per million 1,024-dimension
vectors with 8 build threads (under a minute of wall time per million on an idle 8-core share), one space after
the other; a library of a few million vectors over its spaces upgrades in a few minutes, during which ``db-migrate``
holds the API start (the old API keeps serving on the HNSW index until the swap). The way down rebuilds HNSW
(pgvector's parallel build; about 1,900 CPU-s per million vectors).

Official documentation read: VectorChord indexing and installation
(https://vchord.pgsty.com/docs/vchord/usage/indexing/, .../getting-started/installation/), PostgreSQL 18 CREATE
INDEX "Building Indexes Concurrently" (https://www.postgresql.org/docs/18/sql-createindex.html), ALTER INDEX
(https://www.postgresql.org/docs/18/sql-alterindex.html), Alembic ``MigrationContext.autocommit_block``.
"""

from __future__ import annotations

from src.db.migrations.schema_0054 import apply


revision = '0054_vchord_indexes'
down_revision = '0053_autovacuum_tuning'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
