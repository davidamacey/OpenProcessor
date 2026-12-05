"""``op.periodic.library_statistics``: the nightly statistics job, started from an hourly beat once the
library's local hour has reached 04:00 (the library's time zone; none means UTC).

Each library project gets one ``library_statistics`` job a local day. The idempotency key carries the library's
date, so the later hourly ticks of the same day, or a message delivered twice, start nothing more, and a library
with a run in flight waits for the next night.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.advisory_locks import LIBRARY_STATISTICS_NIGHTLY
from src.services.library.statistics import JOB_KIND
from src.services.periodic.nightly import tick_nightly


if TYPE_CHECKING:
    import datetime as dt

    from src.services.periodic.runner import TickReport

TASK = 'op.periodic.library_statistics'
HOUR = 4
"""The local hour from which the day's job may start (after the meanings 1, the graph and the exclusion check 2, memories 3)."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    return await tick_nightly(
        lock=LIBRARY_STATISTICS_NIGHTLY,
        task=TASK,
        job_kind=JOB_KIND,
        key_prefix=JOB_KIND,
        hour=HOUR,
        now=now,
    )
