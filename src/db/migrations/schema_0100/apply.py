"""The steps of revision 0100 (the revision file only calls them): one index built without blocking writes
(:mod:`src.db.migrations.concurrent`), idempotent, so a re-run after a failure is safe."""

from __future__ import annotations

from src.db.migrations import concurrent
from src.db.migrations.schema_0100 import changes


def upgrade_all() -> None:
    concurrent.build_index(changes.INDEX, changes.SQL)


def downgrade_all() -> None:
    concurrent.drop_index(changes.INDEX)
