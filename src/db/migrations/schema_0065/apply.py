"""The steps of revision 0065 (the revision file only calls them): the new body of ``txt.near_folds``.

The body is the one code copy in ``schema_0011/txt_search_v070.sql``; this revision runs that one statement as the owner
of the copies, the way 0059 ran its function. The signature is unchanged, so the grant to the application role and
the revoke from ``PUBLIC`` stay as they are. The downgrade puts the body of 0058 back.
"""

from __future__ import annotations

from typing import Final

from alembic import op

from src.db.migrations.schema_0011 import txt_search
from src.db.migrations.schema_0011.values import TEXT_OWNER, TEXT_SCHEMA
from src.db.migrations.schema_0065.near_folds_0058 import NEAR_FOLDS_0058


FUNCTION: Final = 'near_folds'


def _statement() -> str:
    head = f'CREATE OR REPLACE FUNCTION {TEXT_SCHEMA}.{FUNCTION}('
    (found,) = [
        s for s in txt_search.statements('functions') if s.split('\n', 1)[0].startswith(head)
    ]
    return found


def _as_owner(statement: str) -> None:
    op.execute(f'SET ROLE {TEXT_OWNER}')
    op.execute(statement)
    op.execute('RESET ROLE')


def install_current_body() -> None:
    """Install the body in ``txt_search_v070.sql`` as it is (revision 0069 installs it again)."""
    _as_owner(_statement())


def upgrade_all() -> None:
    install_current_body()


def downgrade_all() -> None:
    _as_owner(NEAR_FOLDS_0058)
