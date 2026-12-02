"""The seven attribution columns turned into person keys, and the trigger that stamps who updated a row.

Seven ``*_user_id uuid`` columns have existed since revision 0001, all NULL, with no foreign key and written by
no code. Each is dropped and a ``*_user_key bigint`` added in its place, referencing ``users(user_key)`` and
defaulting to ``op_scope_user()``, the person ``op_bind_scope`` bound to the transaction (NULL under the system
actor or when nothing is bound). Nothing is moved: every old value was NULL. Claims written before the upgrade
keep a NULL actor; the owner is not retro-fitted onto history.

``ADD COLUMN ... DEFAULT op_scope_user()`` has a STABLE default, which PostgreSQL evaluates once and stores
in the catalogue, so no table (``claims`` above all) is rewritten (PostgreSQL 18 ALTER TABLE, "Notes":
https://www.postgresql.org/docs/18/sql-altertable.html#SQL-ALTERTABLE-NOTES). The foreign key on ``claims``
is added ``NOT VALID`` and validated next, which takes a lock that lets writers continue
(https://www.postgresql.org/docs/18/sql-altertable.html, ``ADD table_constraint ... NOT VALID``,
``VALIDATE CONSTRAINT``). A column that moves to the end of its table is the price of the drop and add.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import foreign_key_index_sql


SEAMS: Final[tuple[tuple[str, str, str], ...]] = (
    ('projects', 'created_by_user_id', 'created_by_user_key'),
    ('jobs', 'requested_by_user_id', 'requested_by_user_key'),
    ('claims', 'actor_user_id', 'actor_user_key'),
    ('config_documents', 'updated_by_user_id', 'updated_by_user_key'),
    ('assist_loop_runs', 'created_by_user_id', 'created_by_user_key'),
    ('assist_loop_reviews', 'reviewer_user_id', 'reviewer_user_key'),
    ('identity_text_policies', 'updated_by_user_id', 'updated_by_user_key'),
)
"""``(table, the uuid column dropped, the key column added)``."""

NOT_VALID_TABLES: Final = ('claims',)
"""The only large table: its foreign key is added ``NOT VALID`` and validated in a second statement."""

UPDATED_BY_TABLES: Final = ('config_documents', 'identity_text_policies')
"""The two tables whose key column says who last changed the row: a ``BEFORE UPDATE`` trigger stamps it."""

UPDATED_BY_SQL: Final = """
CREATE FUNCTION op_updated_by() RETURNS trigger
  LANGUAGE plpgsql SET search_path = public, pg_temp AS $$
BEGIN
  NEW.updated_by_user_key := op_scope_user();
  RETURN NEW;
END $$
"""


def index_statements() -> list[str]:
    """One partial index per key column (``WHERE col IS NOT NULL``: a system-actor row holds NULL).

    The query is the referential check of a ``DELETE`` on ``users``: it looks for referencing rows by the
    column, and without an index it scans the whole referencing table, ``claims`` above all (PostgreSQL 18
    ddl-constraints, Foreign Keys: https://www.postgresql.org/docs/18/ddl-constraints.html#DDL-CONSTRAINTS-FK).
    """
    return [foreign_key_index_sql(table, new, partial=True) for table, _old, new in SEAMS]


def _constraint(table: str, new: str) -> str:
    return f'fk_{table}_{new}_users'


def upgrade_statements() -> list[str]:
    statements: list[str] = []
    for table, old, new in SEAMS:
        statements.append(f'ALTER TABLE {table} DROP COLUMN {old}')
        statements.append(
            f'ALTER TABLE {table} ADD COLUMN {new} bigint NULL DEFAULT op_scope_user()'
        )
        not_valid = ' NOT VALID' if table in NOT_VALID_TABLES else ''
        statements.append(
            f'ALTER TABLE {table} ADD CONSTRAINT {_constraint(table, new)} '
            f'FOREIGN KEY ({new}) REFERENCES users(user_key){not_valid}'
        )
        if table in NOT_VALID_TABLES:
            statements.append(f'ALTER TABLE {table} VALIDATE CONSTRAINT {_constraint(table, new)}')
    statements.append(UPDATED_BY_SQL)
    statements.extend(
        f'CREATE TRIGGER {table}_updated_by BEFORE UPDATE ON {table} '
        'FOR EACH ROW EXECUTE FUNCTION op_updated_by()'
        for table in UPDATED_BY_TABLES
    )
    return statements


def downgrade_statements() -> list[str]:
    """The key columns go (with their foreign keys), the uuid columns come back empty."""
    statements = [f'DROP TRIGGER {table}_updated_by ON {table}' for table in UPDATED_BY_TABLES]
    statements.append('DROP FUNCTION op_updated_by()')
    for table, old, new in SEAMS:
        statements.append(f'ALTER TABLE {table} DROP COLUMN {new}')
        statements.append(f'ALTER TABLE {table} ADD COLUMN {old} uuid NULL')
    return statements
