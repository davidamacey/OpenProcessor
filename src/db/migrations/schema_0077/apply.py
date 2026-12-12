"""The steps of revision 0077 (the revision file only calls them): the video choice's columns, the re-open
index, the key of the nightly pass's cursor, the stored stages of the videos analysed so far and the one reason of a video's skipped faces row.

Every step is idempotent, so the installed-database catch-up may replay it. The ledger is one row per stored photo
and kind, so its move runs in key ranges of :data:`BATCH` photos, each its own statement, as the owner role (the
precedent of ``0074_processing_from_policy``); ``library_videos`` is one row per video and moves the same way by
``video_key``. A nullable column and a ``NOT NULL`` column with a constant default are catalog-only changes in
PostgreSQL 18 (https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"): no table is rewritten.
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0077 import changes


BATCH: Final = 50_000


def _in_ranges(bounds: str, move: str, params: dict[str, str]) -> None:
    conn = op.get_bind()
    low, high = conn.execute(sa.text(bounds), params).one()
    if low is None:
        return
    for start in range(int(low), int(high) + 1, BATCH):
        conn.execute(sa.text(move), {**params, 'lo': start, 'hi': start + BATCH - 1})


def _faces_reason(before: str, after: str) -> None:
    _in_ranges(changes.LEDGER_BOUNDS, changes.LEDGER_MOVE, {'before': before, 'after': after})


def upgrade_all() -> None:
    for statement in changes.ADD_COLUMNS:
        op.execute(statement)
    op.execute(changes.CREATE_REOPEN_INDEX)
    for statement in changes.WIDEN_STATE_KEYS:
        op.execute(statement)
    _in_ranges(changes.STAGES_BOUNDS, changes.STAGES_MOVE, {})
    _faces_reason(changes.FACES_OFF_BEFORE, changes.FACES_OFF_AFTER)


def downgrade_all() -> None:
    """The video rows back to ``faces_disabled``, then the index and the columns go. The stages the first step
    wrote leave with their column."""
    _faces_reason(changes.FACES_OFF_AFTER, changes.FACES_OFF_BEFORE)
    for statement in changes.NARROW_STATE_KEYS:
        op.execute(statement)
    op.execute(changes.DROP_REOPEN_INDEX)
    for statement in changes.DROP_COLUMNS:
        op.execute(statement)
