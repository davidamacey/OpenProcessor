"""A project that was never clustered waits one tick for its ingest to settle, not two.

The settle window is how far back a stored photo still counts as "ingest is running". It was twice
the tick for every project, so a new project's first clustering started 4 to 6 minutes after its
last photo, and the person pressed "Cluster items" first. A project with no partition has nothing
serving that a mid-ingest run could disturb; later runs keep the longer window.
"""

from __future__ import annotations

from src.services.clustering.refresh_schedule import settle_window_s


TICK = 120


def test_a_never_clustered_project_settles_in_one_tick() -> None:
    assert settle_window_s(TICK, built=0) == TICK


def test_a_clustered_project_keeps_the_two_tick_window() -> None:
    assert settle_window_s(TICK, built=500) == 2 * TICK
