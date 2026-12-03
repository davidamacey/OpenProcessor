"""Phone sync: devices, their checkpoints, the sync marks and their triggers, connect codes, floors.

Revision ID: 0039_phone_sync
Revises: 0037b_library_video_cutover

Chapter 16, lane B16. The only migration of the chapter (INTERFACE section 4). Written on the head the lane
read on ``int/ch16`` (``0032_understanding_indexes``); at the line join it follows chapter 14's
``0037b_library_video_cutover``, and it moves after chapter 15's ``0038_sharing`` once that revision exists.

New tables (``schema_0039/tables.py``), each with ``project_id`` and the forced row-level-security policy
of ``schema_0010``: ``phone_devices``, ``phone_sync_checkpoints``, ``phone_sync_marks``,
``phone_connect_codes`` and ``phone_sync_floors``. ``library_import_items.source_kind`` gains ``phone``
(``schema_0039/changes.py``); the downgrade restores the old list ``NOT VALID``.

The marks (``src/db/phone_marks.py``, triggers T1 to T10): one ``SECURITY DEFINER`` function per watched table
and one statement-level ``AFTER`` trigger per table and event, with transition tables; then, in the same
transaction, the marks of every existing photo, album and album member of a library (``CREATE TRIGGER``
holds off each table's writers until the commit, so nothing is missed or marked twice: the rule of
``0019g_project_data_sizes``). The downgrade drops the triggers and functions before the tables.

Assumed until chapter 13 joins this line (its ``users``, ``audit_events`` and own-row policy are not on
``int/ch16``): ``phone_connect_codes.user_key`` gains its foreign key to ``users(user_key)`` and its index,
the table's policy becomes chapter 13's own-row policy
(``(SELECT op_scope_is_deployment()) OR user_key = (SELECT op_scope_user())``), and the check of
``audit_events.kind`` gains ``device_forgotten`` (it is in ``access.AUDIT_KINDS``, from which ``0036_accounts`` builds the check).

Official documentation read: PostgreSQL 18 CREATE TABLE, ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``,
https://www.postgresql.org/docs/18/sql-altertable.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE POLICY
(https://www.postgresql.org/docs/18/sql-createpolicy.html), ``xid8`` and ``pg_current_xact_id``
(https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-PG-SNAPSHOT), CREATE TRIGGER
(https://www.postgresql.org/docs/18/sql-createtrigger.html), trigger functions in PL/pgSQL
(https://www.postgresql.org/docs/18/plpgsql-trigger.html), CREATE FUNCTION
(https://www.postgresql.org/docs/18/sql-createfunction.html), INSERT ... ON CONFLICT
(https://www.postgresql.org/docs/18/sql-insert.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0039 import apply


revision = '0039_phone_sync'
down_revision = '0037b_library_video_cutover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
