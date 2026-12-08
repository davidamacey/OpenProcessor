"""A function that counts the plate-text readings of the text-search copy, for the purge.

Revision ID: 0059_identity_text_count
Revises: 0058_identity_text_library

Lane c-purgeoff. The purge of plate text counts every store a reading sits in before and after each chunk
(``src/db/repos/identity_text_purge.py``), but the fragment copy ``txt.item_box_text`` is reachable by the
application role only through definer functions and none of them counted. ``txt.box_text_count(item_keys, cap)``
counts the bound project's copy rows of the given items (every row of the project when ``item_keys`` is null), at
most ``cap``. It is read only and checks the bound project itself, as the other functions of the schema do. The
downgrade drops it.

Official documentation read: PostgreSQL 18 CREATE FUNCTION (``SECURITY DEFINER``, "Writing SECURITY DEFINER
Functions Safely", https://www.postgresql.org/docs/18/sql-createfunction.html), PL/pgSQL (``#variable_conflict``,
https://www.postgresql.org/docs/18/plpgsql-implementation.html), GRANT
(https://www.postgresql.org/docs/18/sql-grant.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0059 import apply


revision = '0059_identity_text_count'
down_revision = '0058_identity_text_library'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
