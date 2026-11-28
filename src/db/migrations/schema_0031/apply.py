"""The statements of revision 0031 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0031 import changes, indexes, tables


def upgrade_all() -> None:
    """Columns, the faces' detection, the wider lists, the tables with their policies, the indexes, the claim
    kind row. The indexes come after the columns they read."""
    for statements in (
        changes.COLUMN_STATEMENTS,
        changes.FACE_STATEMENTS,
        changes.widen_statements(),
    ):
        for statement in statements:
            op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in indexes.INDEXES:
        op.execute(statement)
    security.seed_claim_kinds()


def downgrade_all() -> None:
    """The claim kind row first (a claim of that kind makes the foreign key refuse), the tables, the
    columns and indexes, the faces (refused while one has no detection), then the old lists ``NOT VALID``."""
    kinds = ', '.join(f"'{k}'" for k in changes.NEW_CLAIM_KINDS)
    op.execute(f'DELETE FROM claim_kinds WHERE kind IN ({kinds})')  # nosec B608  the closed list above
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statements in (
        changes.DOWN_COLUMN_STATEMENTS,
        changes.DOWN_FACE_STATEMENTS,
        changes.narrow_statements(),
    ):
        for statement in statements:
            op.execute(statement)
