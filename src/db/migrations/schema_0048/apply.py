"""The statements of revision 0048 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0039 import phone_marks
from src.db.migrations.schema_0048 import changes, tables


def _or_replace(function: str) -> str:
    return function.replace('CREATE FUNCTION', 'CREATE OR REPLACE FUNCTION', 1)


def upgrade_all() -> None:
    """The column and the wider checkpoint list, the tables with their policies and foreign-key indexes, T8's
    function with ``hdr_kind`` (the trigger on ``photo_capture`` stays; PostgreSQL 18 allows no column list on a
    trigger with transition tables, so the compared columns are in the function), then the shared marks
    function, which loses ``EXECUTE`` for ``PUBLIC`` (the application role gets it from ``roles.apply_grants``)."""
    for statement in changes.UP:
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (
        *tables.FOREIGN_KEY_INDEXES,
        _or_replace(phone_marks.capture_function()),
        phone_marks.SHARED_MARKS_FUNCTION,
        f'REVOKE EXECUTE ON FUNCTION public.{phone_marks.SHARED_MARKS_SIGNATURE} FROM PUBLIC',
    ):
        op.execute(statement)


def downgrade_all() -> None:
    """The shared marks function, T8's function as revision 0039 made it (before the column goes), the tables
    (their indexes and policies go with them), then the column and the old checkpoint list."""
    op.execute(f'DROP FUNCTION public.{phone_marks.SHARED_MARKS_SIGNATURE}')
    op.execute(_or_replace(phone_marks.capture_function(with_hdr=False)))
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.DOWN:
        op.execute(statement)
