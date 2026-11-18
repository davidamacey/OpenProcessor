"""Python starts no ExifTool process for reading capture: the front reads it (lane D9)."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING, Any

from src.config.queue import TaskQueues
from src.tasks import app as tasks_app


if TYPE_CHECKING:
    import pytest


def test_the_worker_signals_and_the_lifespan_start_no_exiftool_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[Any] = []

    def refuse(*args: Any, **_kw: Any) -> None:
        started.append(args)
        raise AssertionError('a process was started')

    monkeypatch.setattr(subprocess, 'Popen', refuse)
    queues = tasks_app.app.amqp.queues
    monkeypatch.setattr(queues, '_consume_from', {TaskQueues.JOBS: queues[TaskQueues.JOBS]})

    from celery.signals import worker_process_init

    worker_process_init.send(sender=None)
    tasks_app._on_worker_process_shutdown(pid=1)

    from src.app import lifespan

    assert not hasattr(lifespan, 'start_capture_pool')
    assert not hasattr(lifespan, 'shutdown_capture_pool')
    assert started == []
