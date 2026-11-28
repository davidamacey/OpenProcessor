"""``pinned``: a photo a calendar album holds because matching pinned it, not because a person added it.

Revision ID: 0027_override_pinned
Revises: 0026_memories_calendar

An ``add_only`` calendar album records the photos its window holds so they never leave it. That is a machine
decision, so it gets its own ``smart_album_overrides.decision`` value and stays under the utility test of
everything the library creates; only ``added``, the person's own add, skips it. The closed list of
``ck_smart_album_overrides_decision`` is dropped and made again with the model's list (PostgreSQL 18, ALTER TABLE:
https://www.postgresql.org/docs/18/sql-altertable.html); a table of overrides is small and each row is checked
once. The downgrade restores the old list ``NOT VALID``, so a ``pinned`` row written since stays.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0026.tables import OVERRIDE_DECISIONS_0026
from src.db.models.library_memories import OVERRIDE_DECISIONS


revision = '0027_override_pinned'
down_revision = '0026_memories_calendar'
branch_labels = None
depends_on = None

_TABLE = 'smart_album_overrides'


def upgrade() -> None:
    for statement in swap_check(_TABLE, 'decision', 'decision', OVERRIDE_DECISIONS):
        op.execute(statement)


def downgrade() -> None:
    for statement in swap_check(
        _TABLE, 'decision', 'decision', OVERRIDE_DECISIONS_0026, ' NOT VALID'
    ):
        op.execute(statement)
