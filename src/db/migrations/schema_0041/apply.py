"""The statements of revision 0041 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0041 import changes, tables


def upgrade_all() -> None:
    """The table with its policy, the copies re-keyed by photo, then the foreign-key indexes."""
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (*changes.PLAYABLE_REKEY, *changes.FOREIGN_KEY_INDEXES):
        op.execute(statement)


def downgrade_all() -> None:
    """The table, then the copies keyed by their video again; the copies of a Live clip are deleted."""
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.DOWN_PLAYABLE_REKEY:
        op.execute(statement)
