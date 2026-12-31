"""The places an upload holds on a share link while its photos are stored.

Revision ID: 0115_share_upload_reservations
Revises: 0114_obb_stage_and_column

``share_upload_reservations`` holds one row per upload in progress through a link
(``docs/design/share_upload_reservations_plan.md``). ``share_links.uploaded_files`` and ``uploaded_bytes`` count
finished uploads only; a row counts while it is young, so an upload that a killed server never finished frees its
places by itself. Expand only: nothing stored changes.

Downgrade: the table goes. An upload running at that moment holds no place.

Official documentation read: PostgreSQL 18 CREATE TABLE
(https://www.postgresql.org/docs/18/sql-createtable.html), CREATE INDEX
(https://www.postgresql.org/docs/18/sql-createindex.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0115 import apply


revision = '0115_share_upload_reservations'
down_revision = '0114_obb_stage_and_column'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
