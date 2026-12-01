"""Prints and books: the three tables of chapter 12.

Revision ID: 0035_prints_books
Revises: 0032_understanding_indexes

Chapter 12, lane B12. Everything chapter 12 stores, in one revision so no later lane writes a migration.

New tables (``schema_0035/tables.py``, each with ``project_id`` and the forced row-level-security policy of
``schema_0010``): ``print_documents`` (a book, calendar, set of prints, collage or contact sheet: its source,
profile and stored layout), ``print_members`` (the photos a document holds; an erased photo cascades its row
away, so a document with fewer member rows than ``n_photos`` is stale, as for ``render_members``) and
``print_outputs`` (one file made from one revision of a document). A deleted memory or album, or a deleted
job, sets ``print_documents.source_entity_key`` or ``job_id`` to NULL; a deleted photo removes only its member
rows; a deleted document removes its members and outputs.

The indexes (``schema_0035/indexes.py``) and the statement of the chapter's interface that needs each:
``ix_print_documents_recent`` (P1 the list of documents, newest first), ``uq_print_documents_print_id`` (P2 one
document by wire id), the primary key of ``print_members`` (P3 the members of a document),
``ix_print_members_photo`` (P4 the documents that hold any of a set of photos), ``ix_print_outputs_document``
(P5 the newest output of a document) and the partial ``ix_print_outputs_file`` (P6 the sweep of stored files).
Three more are foreign-key indexes no statement reads (``ix_print_documents_source_entity_key``,
``ix_print_documents_job_id``, ``ix_print_members_project_id``). Every index is built in the revision's
transaction, not concurrently: the tables are new and empty (PostgreSQL 18 CREATE INDEX).

The chain: this revision follows ``0032_understanding_indexes``, the head of ``int/ch12`` when it was written.
Chapter S's ``0033`` and chapter 11's ``0034_library_backup`` live on other integration branches, and the
coordinator re-points ``down_revision`` (and regenerates ``native/op_db/schema/head.sql``) when the lines merge.

The downgrade drops the three tables, children first.

Official documentation read: PostgreSQL 18 CREATE TABLE and CREATE INDEX
(https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html: ``FORCE ROW LEVEL SECURITY``, ``CREATE POLICY``);
Alembic operations (https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0035 import apply


revision = '0035_prints_books'
down_revision = '0032_understanding_indexes'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
