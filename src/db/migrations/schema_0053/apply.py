"""The statements of revision 0053 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0053 import changes


def upgrade_all() -> None:
    for statement in changes.set_statements():
        op.execute(statement)


def downgrade_all() -> None:
    for statement in changes.reset_statements():
        op.execute(statement)
