"""The steps of revision 0097 (the revision file only calls them): two indexes built without blocking writes
(:mod:`src.db.migrations.concurrent`), idempotent, so a re-run after a failure is safe."""

from __future__ import annotations

from src.db.migrations import concurrent
from src.db.migrations.schema_0097 import changes


def upgrade_all() -> None:
    concurrent.build_index(changes.KEYS_INDEX, changes.KEYS_SQL)
    concurrent.build_index(changes.JOBS_INDEX, changes.JOBS_SQL)


def downgrade_all() -> None:
    concurrent.drop_index(changes.JOBS_INDEX)
    concurrent.drop_index(changes.KEYS_INDEX)
