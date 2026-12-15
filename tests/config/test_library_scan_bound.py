"""The bound on one library's scans: three worker slots, one job per exclusive group and project.

Planner decision (plan 24 item LD1.3): no per-library cap is added. The `library-scan-worker` has `-c 3` slots
(docker-compose.yml) and the three scan groups already keep one library to one job of each group, so one library
holds at most three of the slots, never more. This pins both halves so a change to either is a decision.
"""

from __future__ import annotations

import re

from compose._helpers import _services

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues


SCAN_GROUPS = ('library_metadata_scan', 'library_source_scan', 'bulk_ingest')


def test_the_scan_worker_has_three_slots() -> None:
    command = _services()['library-scan-worker']['command']
    assert re.search(r'-Q library_scan -c 3\b', command), command


def test_a_library_holds_one_job_per_scan_group() -> None:
    """Every kind of the groups is exclusive per project (project scope, no narrowing value), so a second start of
    a group in the same library is refused while one is active."""
    in_groups = {k.name: k for k in KINDS.values() if k.exclusive_group in SCAN_GROUPS}
    assert {k.exclusive_group for k in in_groups.values()} == set(SCAN_GROUPS)
    for kind in in_groups.values():
        assert kind.project_scope == 'project', kind.name
        assert kind.exclusive_scope == '', kind.name


def test_the_scan_queue_kinds_fall_into_at_most_the_three_groups() -> None:
    """The kinds routed to `library_scan` use only the three groups (or none), so one library cannot fill more
    slots than there are groups."""
    groups = {
        k.exclusive_group
        for k in KINDS.values()
        if k.queue == TaskQueues.LIBRARY_SCAN and k.exclusive_group is not None
    }
    assert groups <= set(SCAN_GROUPS), groups
    assert len(SCAN_GROUPS) == 3
