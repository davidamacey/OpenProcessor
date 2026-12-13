"""The job ``phone_upload_process`` is wired like every job: a kind, a queue with a profile, a route, a task, a worker.

The kinds and routes have tests of their own that run over every entry (``tests/tasks``, ``tests/compose``); these
are the facts of this one that a change to it must not drop silently: one drain per library, on its own queue so a
backup never waits behind the day-long runs of ``jobs``, resumable, sliced so two libraries share a worker, and
reading the store without writing it.
"""

from __future__ import annotations

from src.config.job_kinds import KINDS
from src.config.queue import QUEUE_PROFILE, TaskQueues
from src.config.task_routes import ROUTES
from src.db.migrations.schema_0084 import changes


KIND = KINDS['phone_upload_process']


def test_one_drain_per_library_on_its_own_queue() -> None:
    assert KIND.queue == TaskQueues.PHONE_INGEST == 'phone_ingest'
    assert KIND.project_scope == 'project'
    assert KIND.exclusive_group == 'phone_upload_process'
    assert KIND.exclusive_scope == ''
    assert KIND.queue != KINDS['reprocess'].queue, 'a backup never waits behind a reprocess'


def test_the_drain_resumes_after_a_crash_and_yields_its_slice_so_libraries_share_a_worker() -> None:
    assert KIND.auto_resume
    assert KIND.pausable
    assert KIND.slice_s == 300
    assert KIND.slice_s + 300 < KIND.soft_limit_s < KIND.hard_limit_s


def test_the_drain_reads_the_store_and_writes_none_of_it() -> None:
    assert not KIND.writes_store


def test_the_route_names_the_kinds_task_and_its_queue() -> None:
    assert ROUTES[KIND.task_name] == KIND.queue


def test_the_queue_runs_with_the_core_services_and_the_database_list_names_it() -> None:
    assert QUEUE_PROFILE[TaskQueues.PHONE_INGEST] == 'core'
    assert TaskQueues.ALL[-1] == 'phone_ingest'
    assert changes.QUEUE_NAMES_0084 == TaskQueues.ALL
