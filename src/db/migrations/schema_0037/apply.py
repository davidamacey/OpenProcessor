"""The statements of revision 0037 in the order they run, up and down (the revision file only calls them)."""

from __future__ import annotations

import logging

from alembic import op
from sqlalchemy import text

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0037 import changes, indexes, moment_search, tables


logger = logging.getLogger('alembic.runtime.migration')


def _data_step() -> None:
    """The preflight, the log line of what is deleted, then the delete (INTERFACE section 4, owner question 1).

    The line names the rows and those with ``trashed_at`` set, so a person can see what the first scan will
    register again; a script rendered to SQL (no connection) has nothing to count."""
    op.execute(changes.PREFLIGHT)
    if not op.get_context().as_sql:
        rows, trashed = op.get_bind().execute(text(changes.COUNT_VIDEOS)).one()
        logger.warning(
            '0037 deletes %d library_videos rows (%d of them in the trash); the next scan registers '
            'every video again as a library item',
            rows,
            trashed,
        )
    op.execute(changes.DELETE_VIDEOS)


def upgrade_all() -> None:
    """The data step first (the new ``NOT NULL`` column needs an empty table), the columns, the wider lists,
    the tables with their policies, the columns that reference them, the indexes, the moment search's word indexes
    and key readers, the claim kind row. The prepared copies are re-keyed by photo right after the data step,
    while ``video_playables`` is empty."""
    _data_step()
    for statement in changes.PLAYABLE_REKEY:
        op.execute(statement)
    for statements in (changes.COLUMN_STATEMENTS, changes.widen_statements()):
        for statement in statements:
            op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in (
        *changes.FRAME_COLUMN_STATEMENTS,
        *indexes.INDEXES,
        *changes.LIVE_CLIP_INDEXES,
        *moment_search.INDEXES,
        *moment_search.CREATE_STATEMENTS,
    ):
        op.execute(statement)
    op.execute(moment_search.REVOKE_STATEMENT)
    security.seed_claim_kinds()


def downgrade_all() -> None:
    """The claim kind row first (a claim of that kind makes the foreign key refuse), the columns that
    reference the tables, the tables, the other columns and indexes, then the old lists ``NOT VALID``.

    The ``library_videos`` rows the upgrade deleted are not restored: the next scan registers the videos
    again."""
    op.execute(moment_search.DROP_STATEMENT)
    kinds = ', '.join(f"'{k}'" for k in changes.NEW_CLAIM_KINDS)
    op.execute(f'DELETE FROM claim_kinds WHERE kind IN ({kinds})')  # nosec B608  the closed list above
    for statement in changes.DOWN_FRAME_COLUMN_STATEMENTS:
        op.execute(statement)
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.DOWN_PLAYABLE_REKEY:
        op.execute(statement)
    for statements in (changes.DOWN_COLUMN_STATEMENTS, changes.narrow_statements()):
        for statement in statements:
            op.execute(statement)
