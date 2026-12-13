"""``register_job(..., after_end=...)``: a hook the task wrapper calls once the job's terminal state is written.

The two passes of the exclusive group ``region_text_write`` use it to start each other: from inside a run the group is
held, so the start must come after the row is final. The wrapper's own claim and terminal write are tested against a
database (``tests/tasks/test_job_task_wrapper.py``); here ``run_job`` is a stand-in that answers what it ended as."""

from __future__ import annotations

import dataclasses
import uuid
from typing import Any

import pytest

from src.config.job_kinds import KINDS
from src.domain import job_states as js
from src.tasks.runtime import register
from src.tasks.runtime.job_task import Ended


JOB = uuid.uuid4()
ENDED = Ended(JOB, uuid.uuid4(), 'lib', 'noop', js.COMPLETED)


@pytest.fixture
def worker_app(queue_env: None) -> Any:
    """The worker's app; the tasks a test registers are removed again, so no other test sees them."""
    from src.tasks.app import app

    app.loader.import_default_modules()
    before = set(app.tasks)
    yield app
    for name in set(app.tasks) - before:
        app.tasks.unregister(name)


async def _handler(_ctx: Any) -> None:
    return None


def _task(monkeypatch: pytest.MonkeyPatch, answer: Any, **kw: Any) -> Any:
    """A task of a kind of this test's own (a name registered once is never registered again), whose wrapper answers
    ``answer``."""
    name = f'after_end_{uuid.uuid4().hex[:8]}'
    kind = dataclasses.replace(KINDS['noop'], name=name, task_name=f'op.test.{name}')
    monkeypatch.setitem(register.KINDS, name, kind)

    def run_job(*_a: Any) -> Any:
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(register, 'run_job', run_job)
    return register.register_job(name, _handler, **kw)


def test_the_hook_gets_what_the_job_ended_as(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Ended] = []
    task = _task(monkeypatch, ENDED, after_end=seen.append)
    task.run(str(JOB))
    assert seen == [ENDED]


def test_a_delivery_that_ended_nothing_calls_no_hook(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Ended] = []
    task = _task(monkeypatch, None, after_end=seen.append)
    task.run(str(JOB))
    assert seen == []


def test_a_wrapper_that_raises_calls_no_hook_and_the_error_stands(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Ended] = []
    task = _task(monkeypatch, SystemExit(1), after_end=seen.append)
    with pytest.raises(SystemExit):
        task.run(str(JOB))
    assert seen == []


def test_a_kind_without_a_hook_runs_as_before(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = _task(monkeypatch, ENDED)
    assert task.run(str(JOB)) is None
