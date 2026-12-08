"""The steps of revision 0058 in the order they run, up and down (the revision file only calls them).

Up, in the revision's one transaction (every statement idempotent, so a re-run after a failure later is safe):
the extension check, the wider closed lists, the share columns, the key column and the new bodies of the
``txt`` functions. Then outside any transaction, as the text-search role that owns the copies: the chunked
backfill of the keys, and the GIN index built concurrently (no lock that blocks writes; PostgreSQL 18 CREATE
INDEX, "Building Indexes Concurrently"). The index follows the backfill so it is built once, over filled rows.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0011 import txt_search
from src.db.migrations.schema_0058 import changes
from src.db.migrations.schema_0058.put_box_text_0057 import PUT_BOX_TEXT_0057


def _key_index_sql() -> str:
    create = next(s for s in txt_search.statements('indexes') if changes.KEY_INDEX in s)
    return create.replace('CREATE INDEX IF NOT EXISTS', 'CREATE INDEX CONCURRENTLY', 1)


def _changed_functions() -> list[str]:
    """The statements of the file's ``functions`` part that 0058 changes: the role switches, the two new
    functions, the writer and their revokes (one statement a function, so a function a later revision adds is not
    named before it exists). The other bodies are not made again: ``fuzzy_items`` sets a ``pg_trgm``
    parameter, which only a session that has loaded the extension may do without the superuser's right."""
    named = tuple(f'FUNCTION txt.{name}(' for name in changes.CHANGED_FUNCTIONS)
    return [
        s
        for s in txt_search.statements('functions')
        if s.startswith(('SET ROLE', 'RESET ROLE', 'ALTER DEFAULT PRIVILEGES'))
        or any(
            f'{verb} {n}' in s.split('\n', 1)[0]
            for n in named
            for verb in ('CREATE OR REPLACE', 'REVOKE ALL ON')
        )
    ]


def _as_owner(*statements: str) -> None:
    for statement in (changes.AS_OWNER, *statements, changes.BACK):
        op.execute(statement)


def upgrade_all() -> None:
    op.execute(changes.EXTENSION_CHECK_SQL)
    for statement in (*changes.widen_statements(), *changes.share_column_statements()):
        op.execute(statement)
    _as_owner(changes.ADD_KEY_COLUMN_SQL)
    for statement in _changed_functions():
        op.execute(statement)
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{changes.LOCK_TIMEOUT}'")
        op.execute(
            'SET jit = off'
        )  # the key function runs once per row: JIT costs tens of ms a call
        try:
            _as_owner(
                changes.backfill_sql(changes.BACKFILL_CHUNK),
                f'DROP INDEX CONCURRENTLY IF EXISTS {changes.TEXT_SCHEMA}.{changes.KEY_INDEX}',
                _key_index_sql(),
            )
        finally:
            op.execute('RESET jit')
            op.execute('RESET lock_timeout')


def downgrade_all() -> None:
    """The two new functions and the key column go (the index with the column), the writer returns to its first
    body, the share columns go and the old lists come back ``NOT VALID``."""
    _as_owner(PUT_BOX_TEXT_0057, *changes.DROP_FUNCTIONS_SQL, changes.DROP_KEY_COLUMN_SQL)
    for statement in (*changes.drop_share_column_statements(), *changes.narrow_statements()):
        op.execute(statement)
