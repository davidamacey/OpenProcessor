"""A worker or beat whose database is unreachable or at another head exits instead of running.

Celery's signal dispatch logs an ``Exception`` raised by a receiver and carries on, so the
handlers raise ``SystemExit`` (a ``BaseException``): https://docs.celeryq.dev/en/stable/userguide/signals.html
"""

from __future__ import annotations

import importlib
import inspect
from typing import TYPE_CHECKING

import pytest

from src.config.queue import TaskQueues
from src.db import schema_check
from src.db.schema_check import DependencyUnavailableError, SchemaNotCurrentError
from src.domain.maintenance import MaintenanceFile, MaintenanceMode, RestoreJournal
from src.tasks import app as tasks_app
from src.utils import maintenance_state


if TYPE_CHECKING:
    from pathlib import Path


def _gpu_handlers() -> list:
    # tests/tasks/conftest.py disarms the GPU inventory the app build arms
    from scripts.curation.bakeoff import bakeoff_tasks

    # export/ is on mypy_path under its bare module names, so a static `from export import` would be a second name for the same file
    export_tasks = importlib.import_module('export.export_tasks')
    return [export_tasks._on_worker_init, bakeoff_tasks._on_worker_init]


HANDLERS = [tasks_app._on_worker_init, tasks_app._on_beat_init, *_gpu_handlers()]


@pytest.fixture(autouse=True)
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty maintenance folder: maintenance is off and no swap journal is open."""
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


@pytest.fixture(autouse=True)
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls: list[str] = []
    for module in (tasks_app, *(inspect.getmodule(h) for h in HANDLERS[2:])):
        monkeypatch.setattr(module, 'reject_retired_env', lambda: None)

    def wait(probes, **_: object) -> None:
        calls.extend(f'wait:{p.__name__}' for p in probes.values())

    monkeypatch.setattr(schema_check, 'wait_for_dependencies', wait)
    monkeypatch.setattr(schema_check, 'check_control_plane', lambda: calls.append('check'))
    return calls


@pytest.mark.parametrize('handler', HANDLERS)
def test_a_current_head_starts(handler, calls: list[str]) -> None:
    handler()
    assert calls == ['wait:database_probe', 'check']


@pytest.mark.parametrize('handler', HANDLERS)
def test_a_stale_head_exits(handler, monkeypatch: pytest.MonkeyPatch) -> None:
    def stale() -> None:
        raise SchemaNotCurrentError('0001', '0002')

    monkeypatch.setattr(schema_check, 'check_control_plane', stale)
    with pytest.raises(SystemExit) as exit_info:
        handler()
    assert exit_info.value.code != 0
    assert 'schema_not_current' in str(exit_info.value.code)


@pytest.mark.parametrize('handler', HANDLERS)
def test_an_unreachable_database_exits(handler, monkeypatch: pytest.MonkeyPatch) -> None:
    def unreachable(probes, **_: object) -> None:
        raise DependencyUnavailableError(['database'], 'database: OperationalError')

    monkeypatch.setattr(schema_check, 'wait_for_dependencies', unreachable)
    with pytest.raises(SystemExit) as exit_info:
        handler()
    assert 'dependency_unavailable: database' in str(exit_info.value.code)


@pytest.mark.parametrize('handler', HANDLERS)
def test_every_entry_point_uses_the_one_shared_check(
    handler, calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """One helper holds the wait-then-check-then-exit sequence; no entry point carries a copy."""
    monkeypatch.setattr(schema_check, 'require_current_schema', lambda **_: calls.append('shared'))
    handler()
    assert calls == ['shared']


def _open_journal(path: Path, step: int) -> None:
    journal = RestoreJournal(
        run_id='5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35',
        target_id='9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394',
        stamp='20261201030000',
        step=step,
        restore_db='openprocessor_restore_20261201030000',
        before_db='openprocessor_before_20261201030000',
        updated_at='2026-12-01T03:00:00+00:00',
    )
    held = MaintenanceFile(
        state=MaintenanceMode(level='offline', reason='restore', step=step, steps_total=11),
        journal=journal,
    )
    path.write_text(held.model_dump_json())


SWAP_STARTS = [
    pytest.param(lambda: tasks_app._on_worker_init(), {TaskQueues.BACKUP}, id='backup-worker'),
    pytest.param(lambda: tasks_app._on_worker_init(), {TaskQueues.PERIODIC}, id='periodic-worker'),
    pytest.param(lambda: tasks_app._on_beat_init(), set(), id='beat'),
]


@pytest.mark.parametrize(('start', 'queues'), SWAP_STARTS)
@pytest.mark.parametrize('step', range(11))
def test_with_a_swap_journal_open_the_swap_s_processes_start_on_the_cluster_alone(
    start, queues: set[str], step: int, calls: list[str], state_file: Path, monkeypatch
) -> None:
    """The live database may be closed or renamed away (C11-9): the backup worker that runs the executor and the
    periodic worker and beat that send it again wait for the server through ``postgres`` and check no revision."""
    _open_journal(state_file, step)
    monkeypatch.setattr(tasks_app, '_consumed_queues', lambda: queues)
    start()
    assert calls == ['wait:cluster_probe']


def test_with_a_swap_journal_open_any_other_worker_keeps_the_full_check(
    calls: list[str], state_file: Path, monkeypatch
) -> None:
    _open_journal(state_file, 3)
    monkeypatch.setattr(tasks_app, '_consumed_queues', lambda: {TaskQueues.JOBS})
    monkeypatch.setattr(tasks_app, '_require_front_settings', lambda: None)
    tasks_app._on_worker_init()
    assert calls == ['wait:database_probe', 'check']


def test_an_unreadable_maintenance_file_refuses_the_swap_s_processes(
    state_file: Path, monkeypatch
) -> None:
    state_file.write_text('{not json')
    monkeypatch.setattr(tasks_app, '_consumed_queues', lambda: {TaskQueues.BACKUP})
    with pytest.raises(SystemExit, match='not a valid maintenance file'):
        tasks_app._on_worker_init()
