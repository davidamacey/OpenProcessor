"""Sharing: album shares and grants, links and their visitors, activity, partners, groups, the mail outbox.

Revision ID: 0038_sharing
Revises: 0037b_library_video_cutover

Chapter 15, lane B15. The only migration of the chapter (INTERFACE section 4). It follows chapter 14's
``0037b_library_video_cutover`` and chapter 16's ``0039_phone_sync`` follows it (the number was held for this
revision).

New tables (``schema_0038/tables.py``): the library tables ``album_shares``, ``share_grants``,
``share_grant_exits``, ``share_links``, ``share_link_photos``, ``share_link_sessions``, ``share_activity``,
``share_contributions``, ``partner_shares``, ``person_links`` and ``person_share_optouts`` carry ``project_id`` and
the forced policy of ``schema_0010``; the user tables ``user_groups``, ``user_group_members``,
``notification_outbox`` and ``notification_prefs`` carry the own-row policies of ``schema_0038/security.py``.

``op_bind_scope`` gains a fifth argument and the actor ``share`` (``schema_0038/functions.py``), with
``op_share_role`` (the one rule for roles) and ``op_library_owner_active``; two triggers hold the limits a CHECK
cannot count, and one removes what a person held when their row becomes a tombstone. ``audit_events.kind`` gains
the thirteen sharing kinds of ``access.SHARING_AUDIT_KINDS``; the downgrade restores the old list ``NOT VALID``.

Official documentation read: PostgreSQL 18 CREATE TABLE, CREATE INDEX
(https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html), CREATE POLICY, CREATE FUNCTION and "Writing SECURITY
DEFINER Functions Safely" (https://www.postgresql.org/docs/18/sql-createfunction.html), CREATE TRIGGER
(https://www.postgresql.org/docs/18/sql-createtrigger.html), ALTER TABLE ``NOT VALID``
(https://www.postgresql.org/docs/18/sql-altertable.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0038 import apply


revision = '0038_sharing'
down_revision = '0037b_library_video_cutover'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
