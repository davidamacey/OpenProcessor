"""Which requests a running job's flags keep: a cancel stays, a pause asked from outside goes when the row no
longer asks for it, the handler's own pause stays."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.tasks.runtime import job_task
from src.tasks.runtime.context import Paused
from src.tasks.runtime.heartbeat import JobHeartbeat


def _beat() -> JobHeartbeat:
    return JobHeartbeat(uuid.uuid4(), None, 1)


def test_a_pause_asked_from_outside_goes_when_the_row_no_longer_asks() -> None:
    beat = _beat()
    beat.note_control(False, True)
    assert beat.pause_requested.is_set()
    beat.note_control(False, False)
    assert not beat.pause_requested.is_set()


def test_the_handlers_own_pause_stays() -> None:
    beat = _beat()
    beat.own_pause()
    beat.note_control(False, False)  # a read made before the handler's write
    assert beat.pause_requested.is_set()


def test_a_cancel_stays() -> None:
    beat = _beat()
    beat.note_control(True, False)
    beat.note_control(False, False)
    assert beat.cancel_requested.is_set()


@pytest.mark.parametrize(
    ('reason', 'paused_row', 'expected'),
    [
        (None, None, ('queued', True)),  # taken back after the handler saw it
        (None, 'paused', ('paused', False)),
        ('audit', 'paused', ('paused', False)),
    ],
    ids=['taken back', 'still asked', 'its own reason'],
)
def test_a_handler_that_stopped_for_a_pause_since_taken_back_runs_again(
    monkeypatch: pytest.MonkeyPatch, reason: str | None, paused_row: Any, expected: Any
) -> None:
    monkeypatch.setattr(job_task.repo, 'pause_running', lambda *_args: paused_row)
    monkeypatch.setattr(job_task.repo, 'queue_yield', lambda *_args: 'queued')
    claim: Any = SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4(), fencing_token=1))
    kind: Any = SimpleNamespace(pausable=True)
    session: Any = None

    assert job_task._write_returned(session, kind, claim, _beat(), Paused(reason)) == expected
