"""Accounts: people, sessions, keys, passkeys, sign-in flows, membership, the audit log and the actor binding.

Revision ID: 0036_accounts
Revises: 0035_prints_books

Chapter 13, lane B13. Everything chapter 13 stores, in one revision so no later lane writes a migration.

The chain: chapter order is S 0033, 11 0034, 12 0035, 13 0036. This revision follows chapter 12's ``0035`` (re-chained
at the join of every chapter line).

Eight tables (``schema_0036/tables.py``): ``users``, ``user_sessions``, ``api_keys``, ``passkeys``,
``auth_flows``, ``project_members``, ``user_source_roots`` and ``audit_events``, each with forced row-level
security (``schema_0036/security.py``): a person sees only their own rows; the deployment-wide branch needs the
system actor as well, so a person's request that opens a deployment transaction never reads another
person's credentials. ``op_bind_scope`` (``schema_0036/functions.py``) sets the four transaction-local
settings (``op.scope``, ``op.project_id``, ``op.actor_kind``, ``op.user_key``) after checking, once per
transaction, that the actor is an active person and a member of the project (or the system); no policy of an
existing table changes. The install owner is one ``users`` row, ``pending`` with no credential, and a
member of every project that exists (``schema_0036/owner.py``).

The indexes of the new tables are built in the revision's transaction: the tables are new (PostgreSQL 18
CREATE INDEX; the pattern of ``schema_0031``).

The downgrade drops the tables and the functions.

Official documentation read: PostgreSQL 18 Row Security Policies (https://www.postgresql.org/docs/18/ddl-rowsecurity.html),
CREATE POLICY (https://www.postgresql.org/docs/18/sql-createpolicy.html), CREATE FUNCTION and writing SECURITY
DEFINER functions safely (https://www.postgresql.org/docs/18/sql-createfunction.html#SQL-CREATEFUNCTION-SECURITY),
set_config (https://www.postgresql.org/docs/18/functions-admin.html#FUNCTIONS-ADMIN-SET), CREATE INDEX
(https://www.postgresql.org/docs/18/sql-createindex.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0036 import apply


revision = '0036_accounts'
down_revision = '0035_prints_books'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
