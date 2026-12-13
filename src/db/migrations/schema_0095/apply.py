"""The steps of revision 0095 in the order they run, up and down (the revision file only calls them).

The three functions are made or replaced and their default ``EXECUTE`` right for ``PUBLIC`` revoked; nothing is rebuilt
(the indexes they read exist since revisions 0011, 0081 and 0082). The grants to the application role are
``roles.apply_grants``'s, which ``db-migrate`` runs after the upgrade.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0095 import definer_reads


def upgrade_all() -> None:
    for statement in definer_reads.CREATE_STATEMENTS:
        op.execute(statement)
    op.execute(definer_reads.REVOKE_STATEMENT)


def downgrade_all() -> None:
    op.execute(definer_reads.DROP_STATEMENT)
