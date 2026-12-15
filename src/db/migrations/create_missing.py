"""Create the project tables of a revision that do not exist yet, each with its row-level-security policy.

The ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl` has no ``IF NOT EXISTS`` form, and the installed-database
catch-up may replay a revision, so a step asks the catalogue first (``to_regclass``,
https://www.postgresql.org/docs/18/functions-info.html). In offline SQL mode (``as_sql``) there is no catalogue to ask, so
every table is rendered.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security


def _missing(table: ddl.Table) -> bool:
    if op.get_context().as_sql:
        return True
    row = op.get_bind().execute(sa.text('SELECT to_regclass(:name)'), {'name': table.name}).scalar()
    return row is None


def create_missing(tables: tuple[ddl.Table, ...]) -> None:
    """``CREATE TABLE`` and its policies for each of ``tables`` that is missing, in order."""
    for table in tables:
        if _missing(table):
            ddl.create((table,))
            security.create_policies((table,))
