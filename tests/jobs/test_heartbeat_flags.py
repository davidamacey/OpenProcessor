"""Which requests a running job's flags keep: a cancel stays, a pause asked from outside goes when the row no
longer asks for it, the handler's own pause stays."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy.exc import OperationalError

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


DB_DOWN = OperationalError('UPDATE jobs', {}, Exception('the database system is starting up'))


def _ended_as(monkeypatch: pytest.MonkeyPatch, beat: JobHeartbeat, ran: job_task._Ran) -> Any:
    """The status ``_write_terminal`` asks the repository for, with the row still this holder's."""
    monkeypatch.setattr(job_task.repo, 'interrupt', lambda *_args: 'interrupted')
    monkeypatch.setattr(job_task.repo, 'finish', lambda *_args, status, **_kwargs: status)
    claim: Any = SimpleNamespace(job=SimpleNamespace(id=uuid.uuid4(), fencing_token=1))
    kind: Any = SimpleNamespace(name='t_plain', pausable=False, slice_s=None)
    session: Any = None
    moved, dispatch = job_task._write_terminal(session, kind, claim, beat, ran)
    assert dispatch is False
    return moved


@pytest.mark.parametrize(
    'ran',
    [
        job_task._Ran('return', value={'slept': 28, 'cancelled': True}),
        job_task._Ran('error', error=DB_DOWN),
        job_task._Ran('error', error=RuntimeError('lease lost')),
    ],
    ids=['returned early', 'its write failed', 'raised for the lost lease'],
)
def test_a_holder_that_gave_its_lease_up_ends_interrupted_not_completed(
    monkeypatch: pytest.MonkeyPatch, ran: job_task._Ran
) -> None:
    beat = _beat()
    beat.lost.set()
    assert _ended_as(monkeypatch, beat, ran) == 'interrupted'


def test_a_write_that_outlasted_the_outage_budget_interrupts_before_the_next_beat_says_lost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    beat = JobHeartbeat(uuid.uuid4(), None, 1, ttl_s=0.0, fence_margin_s=0.0)
    assert not beat.lost.is_set()
    assert _ended_as(monkeypatch, beat, job_task._Ran('error', error=DB_DOWN)) == 'interrupted'


@pytest.mark.parametrize(
    ('ran', 'status'),
    [
        (job_task._Ran('return', value={'slept': 45}), 'completed'),
        (job_task._Ran('error', error=DB_DOWN), 'failed'),
        (job_task._Ran('time_limit'), 'failed'),
    ],
    ids=['returned', 'database error', 'time limit'],
)
def test_a_holder_with_a_young_lease_ends_as_its_handler_did(
    monkeypatch: pytest.MonkeyPatch, ran: job_task._Ran, status: str
) -> None:
    assert _ended_as(monkeypatch, _beat(), ran) == status
