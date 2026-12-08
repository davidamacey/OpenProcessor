"""``op.periodic.reaper``: stuck-job recovery and retention, every 30 s from beat (02b section 4)."""

from __future__ import annotations

from src.services.jobs.reaper import reap
from src.tasks.app import app
from src.utils.maintenance_state import tick_held


@app.task(
    name='op.periodic.reaper', shared=False, soft_time_limit=120, time_limit=150, ignore_result=True
)
def reaper() -> None:
    """One tick; idempotent, safe to overlap (advisory lock and ``SKIP LOCKED``).

    It does not go through ``run_periodic``, so it asks the maintenance file itself: while a restore
    holds the install the reaper must not touch rows of a database that is being replaced."""
    if tick_held('reaper'):
        return
    reap()
