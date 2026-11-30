"""The job kinds of the understanding lanes are the ones a person waits on: they run on the interactive queue
and give up after 60 s in it, and their task routes name the same queue."""

from __future__ import annotations

from src.config.job_kinds import KINDS, library_understand
from src.config.queue import TaskQueues
from src.config.task_routes import ROUTES, library_understand as routes


QUEUE_WAIT_S = 60


def test_every_kind_of_the_file_is_on_the_interactive_queue_with_a_short_wait() -> None:
    assert library_understand.KINDS, 'the file declares no kind'
    for kind in library_understand.KINDS:
        assert KINDS[kind.name] is kind
        assert kind.queue == TaskQueues.INTERACTIVE, kind.name
        assert kind.max_queue_wait_s == QUEUE_WAIT_S, kind.name
        assert ROUTES[kind.task_name] == TaskQueues.INTERACTIVE, kind.name


def test_the_task_routes_of_the_file_are_the_kinds_of_the_file() -> None:
    assert set(routes.ROUTES) == {k.task_name for k in library_understand.KINDS}


def test_the_lookup_runs_two_minutes_at_most_and_one_per_photo() -> None:
    kind = KINDS['library_lookup']
    assert (kind.soft_limit_s, kind.hard_limit_s) == (120, 150)
    assert (kind.exclusive_group, kind.exclusive_scope) == ('library_lookup', 'image_id')
