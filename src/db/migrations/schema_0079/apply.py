"""The steps of revision 0079 in the order they run, up and down (the revision file only calls them).

Up, in the revision's one transaction: the function (the file's statement, as the owner of the copies) and the
migration role's right to call it. Then outside any transaction: the expression index of the key, built without
blocking writes (PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"), and the chunked refresh of the copies
as the owner of the copies. Every step is idempotent, so a re-run after a failure is safe.

Down: the copies rebuilt from the strict folds, the index and the function dropped.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations import concurrent
from src.db.migrations.schema_0011 import txt_search
from src.db.migrations.schema_0079 import changes
from src.db.roles import TEXT_SCHEMA


def _function_statements() -> list[str]:
    """The role switches, the function and its revoke of the file's ``functions`` part, in file order."""
    return [
        s
        for s in txt_search.statements('functions')
        if s.startswith(('SET ROLE', 'RESET ROLE'))
        or s.split('\n', 1)[0].startswith(
            (
                f'CREATE OR REPLACE FUNCTION {TEXT_SCHEMA}.{changes.FUNCTION}(',
                f'REVOKE ALL ON FUNCTION {TEXT_SCHEMA}.{changes.FUNCTION}(',
            )
        )
    ]


def _as_owner(*statements: str) -> None:
    for statement in (changes.AS_OWNER, *statements, changes.BACK):
        op.execute(statement)


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    function = _function_statements()
    for statement in function[:-1]:  # up to the revoke; the role is reset after the grants
        op.execute(statement)
    op.execute(changes.GRANT_TO_MIGRATION_ROLE)
    op.execute(function[-1])
    concurrent.build_index(changes.KEY_INDEX, changes.KEY_INDEX_SQL)
    with op.get_context().autocommit_block():
        op.execute('SET jit = off')  # the key function runs once per row
        try:
            _as_owner(changes.refresh_sql(changes.REFRESH_CHUNK))
        finally:
            op.execute('RESET jit')


def downgrade_all() -> None:
    """The copies hold strict folds again, then the index and the function go."""
    with op.get_context().autocommit_block():
        op.execute('SET jit = off')
        try:
            _as_owner(changes.GRANT_COPY_UPDATE)
            op.execute(changes.rebuild_sql(changes.REFRESH_CHUNK))
            _as_owner(changes.REVOKE_COPY_UPDATE)
        finally:
            op.execute('RESET jit')
    concurrent.drop_index(changes.KEY_INDEX)
    _as_owner(changes.REVOKE_FROM_MIGRATION_ROLE, changes.DROP_FUNCTION_SQL)
