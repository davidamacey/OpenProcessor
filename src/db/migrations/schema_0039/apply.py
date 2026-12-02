"""The statements of revision 0039 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db import phone_marks
from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0039 import changes, indexes, tables


def upgrade_all() -> None:
    """The wider import list, the tables with their policies, their foreign-key indexes, then the marking
    functions and triggers and, in the same transaction, the marks of every existing photo, album and album
    member (``CREATE TRIGGER`` blocks the writers of each table until the commit, the rule of ``0019g``),
    then the indexes of the statements, sorted once over the filled table."""
    for statement in changes.widen_statements():
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (
        *tables.FOREIGN_KEY_INDEXES,
        *phone_marks.FUNCTIONS,
        *phone_marks.TRIGGER_STATEMENTS,
        *phone_marks.BACKFILL,
        *indexes.INDEXES,
    ):
        op.execute(statement)


def downgrade_all() -> None:
    """The triggers and their functions, the tables (their indexes and policies go with them), then the
    old import list ``NOT VALID``."""
    for statement in (*phone_marks.DROP_TRIGGERS, *phone_marks.DROP_FUNCTIONS):
        op.execute(statement)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.narrow_statements():
        op.execute(statement)
