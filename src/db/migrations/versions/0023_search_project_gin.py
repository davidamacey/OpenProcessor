"""``ix_photo_search_doc`` leads with the project: ``gin (project_id, doc)``.

Revision ID: 0023_search_project_gin
Revises: 0022_search_unaccent

Every word search names its project (``ps.project_id = :project`` in ``core_reads._ocr_hits_sql`` and the
library filter's ``EXISTS``/join on ``photo_search``) and matches ``ps.doc @@ <tsquery>``. With a plain
``gin (doc)`` the index returns every project's photos for a common word and the row policy and the
project predicate then discard the other projects' rows; ``gin (project_id, doc)`` (``btree_gin`` supplies
the ``uuid`` operator class, installed by the bootstrap) answers both conditions in the one index scan, the
same shape as ``ix_item_box_text_trgm``. The statements are unchanged. Query plans:
``tests/db/test_library_index_plans.py`` (the ``Index Cond`` holds both columns).

``photo_search`` is filled while ``db-migrate`` runs with the previous ``api`` still serving, so the new
index is built ``CONCURRENTLY`` under a temporary name (``src/db/migrations/concurrent.py``), the old one
is dropped and the new one takes the name, so no moment is left without a usable index. The downgrade
swaps the other way.

Official documentation read: PostgreSQL 18 GIN built-in operator classes and extensibility
(https://www.postgresql.org/docs/18/gin.html: a multicolumn GIN index can answer a condition on any subset
of its columns; the scan cost does not depend on which column leads), btree_gin
(https://www.postgresql.org/docs/18/btree-gin.html: B-tree-comparable types, ``uuid`` included, in a GIN
index next to a ``tsvector`` column), CREATE INDEX "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html) and ALTER INDEX ... RENAME
(https://www.postgresql.org/docs/18/sql-alterindex.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index, drop_index


revision = '0023_search_project_gin'
down_revision = '0022_search_unaccent'
branch_labels = None
depends_on = None

_NAME = 'ix_photo_search_doc'
_TEMP = 'ix_photo_search_doc_swap'


def _swap(columns: str) -> None:
    build_index(_TEMP, f'CREATE INDEX CONCURRENTLY {_TEMP} ON photo_search USING gin ({columns})')
    drop_index(_NAME)
    op.execute(f'ALTER INDEX {_TEMP} RENAME TO {_NAME}')


def upgrade() -> None:
    _swap('project_id, doc')


def downgrade() -> None:
    _swap('doc')
