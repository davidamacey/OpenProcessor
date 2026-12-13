"""The steps of revision 0059 (the revision file only calls them): the function ``txt.box_text_count``.

The body is the one code copy in ``schema_0011/txt_search_v070.sql``; this revision runs that one statement and the file's
revoke as the owner of the copies, the way 0058 ran its changed functions. The grant to the application role is
``roles.apply_grants``'s (``roles.TEXT_FUNCTIONS`` lists the function).
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0011 import txt_search
from src.db.migrations.schema_0011.values import TEXT_OWNER, TEXT_SCHEMA


FUNCTION: Final = 'box_text_count'
SIGNATURE: Final = f'{TEXT_SCHEMA}.{FUNCTION}(bigint[], integer)'


def _statements() -> list[str]:
    """The role switches, the function and its revoke of the file's ``functions`` part, in file order."""
    return [
        s
        for s in txt_search.statements('functions')
        if s.startswith(('SET ROLE', 'RESET ROLE'))
        or s.split('\n', 1)[0].startswith(
            (
                f'CREATE OR REPLACE FUNCTION {TEXT_SCHEMA}.{FUNCTION}(',
                f'REVOKE ALL ON FUNCTION {TEXT_SCHEMA}.{FUNCTION}(',
            )
        )
    ]


def upgrade_all() -> None:
    for statement in _statements():
        op.execute(statement)


def downgrade_all() -> None:
    op.execute(f'SET ROLE {TEXT_OWNER}')
    op.execute(f'DROP FUNCTION IF EXISTS {SIGNATURE}')
    op.execute('RESET ROLE')
