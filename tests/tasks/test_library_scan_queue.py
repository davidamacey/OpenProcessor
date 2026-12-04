"""The whole-library scans have their own queue, so a big library's long scan never holds the slot of the short
library jobs of the others (Celery, optimizing: "If you have a combination of long- and short-running tasks, the
best option is to use two worker nodes that are configured separately",
https://docs.celeryq.dev/en/stable/userguide/optimizing.html).
"""

from __future__ import annotations

import pytest

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES
from src.domain import queue_words


SCAN_KINDS = (
    'library_source_scan',
    'library_metadata_scan',
    'library_health',
    'library_path_repair',
)


@pytest.mark.parametrize('name', SCAN_KINDS)
def test_a_whole_library_scan_runs_on_the_scan_queue(name: str) -> None:
    kind = KINDS[name]
    assert kind.queue == TaskQueues.LIBRARY_SCAN
    assert ROUTES[kind.task_name] == TaskQueues.LIBRARY_SCAN


def test_only_the_scans_are_on_the_scan_queue_and_no_unsliced_hour_long_scan_is_left_on_library() -> (
    None
):
    on_scan_queue = {k.name for k in KINDS.values() if k.queue == TaskQueues.LIBRARY_SCAN}
    assert on_scan_queue == set(SCAN_KINDS)
    left = {
        k.name
        for k in KINDS.values()
        if k.queue == TaskQueues.LIBRARY and k.name.endswith('scan') and k.slice_s is None
    }
    assert left == set()


def test_the_scan_queue_can_be_held_and_has_its_own_words() -> None:
    assert TaskQueues.LIBRARY_SCAN in queue_words.PAUSABLE_QUEUES
    assert queue_words.QUEUE_LABELS[TaskQueues.LIBRARY_SCAN] == 'Library scans'
