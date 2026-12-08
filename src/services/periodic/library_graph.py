"""``op.periodic.library_graph``: the nightly graph build, started from an hourly beat once the library's local
hour has reached 02:00 (the library's time zone; none means UTC): after the meanings (local hour 1) and before the
memories build (local hour 3), which reads whatever graph is committed.

Every library project gets one ``library_graph_build`` job a local day, whether or not its memories are on: the
people screens read the graph too (the shape of every nightly tick is :mod:`~src.services.periodic.nightly`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.advisory_locks import LIBRARY_GRAPH_NIGHTLY
from src.services.library.graph.job import JOB_KIND
from src.services.periodic.nightly import tick_nightly


if TYPE_CHECKING:
    import datetime as dt

    from src.services.periodic.runner import TickReport

TASK = 'op.periodic.library_graph'
HOUR = 2
"""The local hour from which the day's build may start."""


async def tick(now: dt.datetime | None = None) -> TickReport:
    return await tick_nightly(
        lock=LIBRARY_GRAPH_NIGHTLY,
        task=TASK,
        job_kind=JOB_KIND,
        key_prefix='library_graph',
        hour=HOUR,
        now=now,
    )
