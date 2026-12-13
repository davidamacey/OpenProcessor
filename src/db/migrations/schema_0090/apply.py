"""The steps of revision 0090 in the order they run, up and down (the revision file only calls them).

Each step is idempotent, so the installed-database catch-up may replay it: the check is dropped and made again with
the wider list (``ALTER TABLE ... DROP CONSTRAINT`` then ``ADD CONSTRAINT ... NOT VALID`` and ``VALIDATE``, PostgreSQL
18 ALTER TABLE; the validation takes a lock that does not block writes). ``lock_timeout`` bounds every wait for a
table lock, as in revision 0079.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0090 import changes


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in swap_check('config_documents', 'kind', 'kind', changes.CONFIG_KINDS_0090):
        op.execute(statement)


def downgrade_all() -> None:
    """The old list returns ``NOT VALID``: an export template a person saved is not deleted by a downgrade, and the
    check holds for every row written since (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``)."""
    op.execute(f"SET LOCAL lock_timeout = '{changes.LOCK_TIMEOUT}'")
    for statement in swap_check(
        'config_documents', 'kind', 'kind', changes.CONFIG_KINDS_0089, validate=False
    ):
        op.execute(statement)
