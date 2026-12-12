"""The steps of revision 0080 in the order they run, up and down (the revision file only calls them).

Every step is idempotent, so the installed-database catch-up may replay it: a table is created only when it is
missing (the ``CREATE TABLE`` of :mod:`~src.db.migrations.schema_0010.ddl` has no ``IF NOT EXISTS`` form, so each
step asks the catalogue first), a column or index with ``IF NOT EXISTS``, a constraint dropped and added again, a
rename only when the old name is there. ``lock_timeout`` bounds every wait for a table lock, as in revision 0077.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0051.changes import swap_check
from src.db.migrations.schema_0080 import following, outbound, privacy, video


LOCK_TIMEOUT = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""


def _missing(table: ddl.Table) -> bool:
    if op.get_context().as_sql:
        return True
    row = op.get_bind().execute(sa.text('SELECT to_regclass(:name)'), {'name': table.name}).scalar()
    return row is None


def _create(*tables: ddl.Table) -> None:
    for table in tables:
        if _missing(table):
            ddl.create((table,))
            security.create_policies((table,))


def upgrade_all() -> None:
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    # the policy row of a project becomes the privacy row
    op.execute(privacy.rename_table_block(up=True))
    op.execute(privacy.rename_column_block(up=True))
    for statement in (privacy.ADD_ACTION_COLUMNS, *privacy.ADD_ACTION_CHECKS):
        op.execute(statement)
    # the boxes of a kept still: the region source, the link to the object's box, the folded reading and its keys
    for statement in (
        *swap_check(video.BOXES, 'source', 'source', video.STILL_BOX_SOURCES_0080),
        video.ADD_BOX_COLUMNS,
        video.ADD_PARENT_FK,
        *video.ADD_BOX_CHECKS,
        *video.BOX_INDEXES,
    ):
        op.execute(statement)
    _create(video.STILL_BOX_TEXTS)
    for statement in video.TEXT_INDEXES:
        op.execute(statement)
    # where and when a track was seen
    for statement in (
        video.ADD_TRACK_COLUMNS,
        video.ADD_BEST_FK,
        *video.ADD_TRACK_CHECKS,
        *video.TRACK_INDEXES,
    ):
        op.execute(statement)
    # the two ledger kinds and the sweep's work list
    for statement in swap_check('analysers', 'kind', 'kind', video.ANALYSER_KINDS_0080):
        op.execute(statement)
    op.execute(video.LEDGER_INDEX)
    _create(*following.TABLES)
    for statement in following.INDEXES:
        op.execute(statement)
    _create(outbound.OUTBOUND_COPIES)
    for statement in outbound.INDEXES:
        op.execute(statement)


def downgrade_all() -> None:
    """Every object of the upgrade goes, children first. The ledger kinds are an analyser row's, which is immutable
    and may be named by other rows, so the old list returns ``NOT VALID`` (it holds for every row written since). The
    region rows are derived data, deleted with their readings before the source list narrows."""
    op.execute(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'")
    for table in (outbound.OUTBOUND_COPIES.name, *(t.name for t in reversed(following.TABLES))):
        op.execute(f'DROP TABLE IF EXISTS {table}')
    op.execute(video.DROP_LEDGER_INDEX)
    for statement in swap_check(
        'analysers', 'kind', 'kind', video.ANALYSER_KINDS_0079, validate=False
    ):
        op.execute(statement)
    op.execute(video.DROP_TRACK_COLUMNS)
    op.execute('DROP TABLE IF EXISTS still_box_texts')
    op.execute(video.DELETE_REGION_ROWS)
    op.execute(video.DROP_BOX_COLUMNS)
    for statement in swap_check(video.BOXES, 'source', 'source', video.STILL_BOX_SOURCES_0077):
        op.execute(statement)
    op.execute(privacy.DROP_ACTION_COLUMNS)
    op.execute(privacy.rename_column_block(up=False))
    op.execute(privacy.rename_table_block(up=False))
