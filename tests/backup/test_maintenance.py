"""Maintenance mode: the rules, the writer, the reader, the middleware, the route and readiness.

The request and file tables are ``maintenance_cases.json``, read by the Rust front's test
(``engine/crates/op_api/tests/maintenance.rs``) too, so the two implementations answer the same cases.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain import maintenance as domain
from src.domain.maintenance import RestoreJournal
from src.services.backup import maintenance_writer as writer
from src.utils import maintenance_state


CASES = json.loads(Path(__file__).with_name('maintenance_cases.json').read_text(encoding='utf-8'))


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


def _journal(step: int = 1) -> RestoreJournal:
    return RestoreJournal(
        run_id='run-1',
        target_id='target-1',
        stamp='20261130T031200Z',
        step=step,
        restore_db='openprocessor_restore_20261130T031200Z',
        before_db='openprocessor_before_20261130T031200Z',
        updated_at='2026-11-30T03:12:00+00:00',
    )


# --- the rules ---------------------------------------------------------------------------------


def test_a_state_a_process_invents_when_it_cannot_read_the_file_is_offline_with_words() -> None:
    state = domain.unreadable_state()
    assert (state.level, state.reason) == ('offline', 'maintenance_unreadable')
    assert state.label
    assert state.message


def test_words_for_an_unknown_reason_are_an_error_not_a_blank() -> None:
    with pytest.raises(ValueError, match='no words'):
        domain.words('read_only', 'mystery')


@pytest.mark.parametrize(
    ('step', 'swapping'), [(0, False), (3, False), (4, True), (5, True), (6, True), (7, False)]
)
def test_the_swap_cannot_be_taken_back_from_steps_4_to_6(step: int, swapping: bool) -> None:
    assert domain.mid_swap(_journal(step)) is swapping
    assert domain.mid_swap(None) is False


# --- the writer ---------------------------------------------------------------------------------


def test_enter_writes_the_file_a_reader_sees(state_file: Path) -> None:
    written = writer.enter('read_only', 'restore', 'run-1', 11)
    assert maintenance_state.load(state_file) == written
    assert written.state.level == 'read_only'
    assert written.state.step == 0
    assert written.state.steps_total == 11
    assert written.state.run_id == 'run-1'
    assert written.state.since
    assert written.state.label
    assert written.state.message


def test_the_file_is_readable_by_another_user_and_leaves_no_temporary_file(
    state_file: Path,
) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    assert stat.S_IMODE(state_file.stat().st_mode) == 0o644
    assert [p.name for p in state_file.parent.iterdir()] == ['state.json']


def test_a_write_that_fails_leaves_the_old_file_whole_and_no_temporary_file(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    before = state_file.read_bytes()

    def broken(self: Path, target: Any) -> None:
        raise OSError('disk full')

    monkeypatch.setattr(Path, 'replace', broken)
    with pytest.raises(OSError, match='disk full'):
        writer.advance(2, 'offline')
    monkeypatch.undo()
    assert state_file.read_bytes() == before
    assert [p.name for p in state_file.parent.iterdir()] == ['state.json']


def test_the_file_and_its_folder_are_both_synced_to_disk(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[bool] = []
    real = os.fsync

    def spy(fd: int) -> None:
        synced.append(stat.S_ISDIR(os.fstat(fd).st_mode))
        real(fd)

    monkeypatch.setattr(os, 'fsync', spy)
    writer.enter('read_only', 'restore', 'run-1')
    assert synced == [False, True]


def test_advance_moves_the_step_and_level_keeps_since_and_stamps_the_journal(
    state_file: Path,
) -> None:
    first = writer.enter('read_only', 'restore', 'run-1', 11)
    moved = writer.advance(4, 'offline', _journal(4))
    assert (moved.state.level, moved.state.step) == ('offline', 4)
    assert moved.state.since == first.state.since
    assert moved.state.run_id == 'run-1'
    assert moved.state.label != first.state.label
    assert moved.journal is not None
    assert moved.journal.updated_at != '2026-11-30T03:12:00+00:00'
    assert maintenance_state.load(state_file) == moved


def test_advance_without_maintenance_is_refused(state_file: Path) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='not on'):
        writer.advance(1, 'offline')


def test_advance_past_the_last_step_is_refused(state_file: Path) -> None:
    writer.enter('read_only', 'restore', 'run-1', 11)
    with pytest.raises(writer.MaintenanceWriteError, match='outside'):
        writer.advance(12, 'offline')


@pytest.mark.parametrize('level', ['off', 'sideways'])
def test_enter_refuses_a_level_that_is_not_read_only_or_offline(
    state_file: Path, level: str
) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='level'):
        writer.enter(level, 'restore', 'run-1')
    assert not state_file.exists()


def test_enter_refuses_a_reason_it_has_no_words_for(state_file: Path) -> None:
    with pytest.raises(writer.MaintenanceWriteError, match='no words'):
        writer.enter('read_only', 'mystery', 'run-1')
    assert not state_file.exists()


def test_a_second_run_cannot_take_the_mode_but_the_same_run_may_enter_again(
    state_file: Path,
) -> None:
    first = writer.enter('read_only', 'restore', 'run-1')
    with pytest.raises(writer.MaintenanceWriteError, match='already on'):
        writer.enter('read_only', 'restore', 'run-2')
    again = writer.enter('offline', 'restore', 'run-1')
    assert again.state.since == first.state.since


def test_enter_creates_the_folder_when_the_writer_starts_on_an_empty_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / 'fresh' / 'maintenance' / 'state.json'
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    writer.enter('read_only', 'restore', 'run-1')
    assert path.is_file()


def test_leave_removes_the_file_and_is_a_no_op_when_there_is_none(state_file: Path) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.leave()
    assert not state_file.exists()
    writer.leave()


@pytest.mark.parametrize('step', [4, 5, 6])
def test_leave_is_refused_in_the_middle_of_the_swap(state_file: Path, step: int) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.advance(step, 'offline', _journal(step))
    with pytest.raises(writer.MaintenanceWriteError, match='middle'):
        writer.leave()
    assert state_file.is_file()


@pytest.mark.parametrize('step', [0, 3, 7, 11])
def test_leave_is_allowed_outside_the_swap(state_file: Path, step: int) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    writer.advance(step, 'offline', _journal(step))
    writer.leave()
    assert not state_file.exists()


def test_leave_with_an_unreadable_file_is_refused_because_the_journal_cannot_be_checked(
    state_file: Path,
) -> None:
    state_file.write_text('{"state": ', encoding='utf-8')
    with pytest.raises(writer.MaintenanceWriteError, match='cannot be read'):
        writer.leave()
    assert state_file.is_file()


# --- the rules: the case table ------------------------------------------------------------------


def _id(case: dict[str, Any]) -> str:
    flag = ' preflight' if case.get('preflight') else ''
    return f'{case["level"]} {case["method"]} {case["path"]}{flag}'


@pytest.mark.parametrize('case', CASES['requests'], ids=_id)
def test_a_request_is_refused_or_served_as_the_case_table_says(case: dict[str, Any]) -> None:
    refused = domain.refuses(
        case['level'], case['method'], case['path'], preflight=case.get('preflight', False)
    )
    assert refused is case['refused']


def test_every_level_a_case_names_exists() -> None:
    assert {c['level'] for c in CASES['requests']} == {'off', 'read_only', 'offline'}


def test_the_refusal_body_carries_the_message_the_code_and_the_state() -> None:
    state = domain.unreadable_state()
    body = domain.refusal_body(state)
    assert body['detail'] == state.message
    assert body['error'] == 'maintenance'
    assert body['maintenance'] == state.model_dump(mode='json')


# --- the reader ---------------------------------------------------------------------------------


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def reader(
    state_file: Path, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> maintenance_state.StateReader:
    """The process's reader, replaced by one on the test's file and clock."""
    fresh = maintenance_state.StateReader(lambda: state_file, clock)
    monkeypatch.setattr(maintenance_state, '_reader', fresh)
    return fresh


@pytest.mark.parametrize('case', CASES['files'], ids=lambda c: c['name'])
def test_a_file_is_read_as_the_file_table_says(
    case: dict[str, Any], state_file: Path, reader: maintenance_state.StateReader
) -> None:
    state_file.write_text(case['content'], encoding='utf-8')
    got = reader.read()
    assert got.state.level == case['level']
    assert (got.state.reason == 'maintenance_unreadable') is case['unreadable']
    if case['unreadable']:
        assert got.state == domain.unreadable_state()


def test_a_missing_file_in_a_present_folder_is_off(
    state_file: Path, reader: maintenance_state.StateReader
) -> None:
    assert reader.read().state.level == 'off'


def test_a_missing_folder_is_offline_because_the_mount_is_broken(
    tmp_path: Path, clock: _Clock
) -> None:
    reader = maintenance_state.StateReader(lambda: tmp_path / 'gone' / 'state.json', clock)
    got = reader.read()
    assert got.state.level == 'offline'
    assert got.state.reason == 'maintenance_unreadable'


def test_a_file_that_cannot_be_read_is_offline(
    state_file: Path, reader: maintenance_state.StateReader
) -> None:
    state_file.mkdir()  # a folder where the file should be: reading it fails with an OSError
    assert reader.read().state.level == 'offline'


def test_a_changed_file_is_seen_within_a_second_and_a_little_and_not_before(
    state_file: Path, reader: maintenance_state.StateReader, clock: _Clock
) -> None:
    writer.enter('read_only', 'restore', 'run-1')
    assert reader.read().state.level == 'read_only'
    writer.advance(2, 'offline')
    clock.now += 0.5
    assert reader.read().state.level == 'read_only'
    clock.now += 0.6
    assert reader.read().state.level == 'offline'


def test_an_unchanged_file_is_not_read_again(
    state_file: Path, reader: maintenance_state.StateReader, clock: _Clock
) -> None:
    state_file.write_text('{"state": {"level": "read_only"}}', encoding='utf-8')
    before = state_file.stat()
    assert reader.read().state.level == 'read_only'
    # Same size, inode and modification time, other content: only a read would see it.
    state_file.write_text('{"state": {"level": "offline"  }}', encoding='utf-8')
    os.utime(state_file, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert state_file.stat().st_size == before.st_size
    clock.now += 5
    assert reader.read().state.level == 'read_only'


def test_a_file_that_goes_bad_closes_the_install_and_a_good_one_opens_it_again(
    state_file: Path, reader: maintenance_state.StateReader, clock: _Clock
) -> None:
    assert reader.read().state.level == 'off'
    state_file.write_text('{"state": ', encoding='utf-8')
    clock.now += 1.1
    assert reader.read().state.reason == 'maintenance_unreadable'
    state_file.unlink()
    clock.now += 1.1
    assert reader.read().state.level == 'off'


# --- the middleware, the route and readiness ----------------------------------------------------


def _app() -> FastAPI:
    import importlib

    from src.core.maintenance import MaintenanceMiddleware
    from src.routers.curation.projects import global_router

    importlib.import_module('src.routers.curation.maintenance')  # puts the route on global_router
    app = FastAPI()
    app.include_router(global_router, prefix='/curation')

    @app.get('/')
    def root() -> dict[str, str]:
        return {'ok': 'root'}

    @app.api_route('/photos', methods=['GET', 'POST', 'DELETE'])
    def photos() -> dict[str, str]:
        return {'ok': 'photos'}

    app.add_middleware(MaintenanceMiddleware)
    return app


@pytest.fixture
def client(reader: maintenance_state.StateReader) -> TestClient:
    return TestClient(_app())


def _go(state_file: Path, clock: _Clock, level: str) -> None:
    state_file.write_text(
        json.dumps({'state': {'level': level, 'message': 'Wait.'}}), encoding='utf-8'
    )
    clock.now += 1.1


@pytest.mark.parametrize('level', ['read_only', 'offline'])
def test_the_middleware_answers_503_with_the_message_the_code_and_retry_after(
    client: TestClient, state_file: Path, clock: _Clock, level: str
) -> None:
    _go(state_file, clock, level)
    response = client.post('/photos')
    assert response.status_code == 503
    assert response.headers['retry-after'] == '5'
    body = response.json()
    assert body['detail'] == 'Wait.'
    assert body['error'] == 'maintenance'
    assert body['maintenance']['level'] == level


def test_read_only_serves_reads_and_refuses_changes(
    client: TestClient, state_file: Path, clock: _Clock
) -> None:
    _go(state_file, clock, 'read_only')
    assert client.get('/photos').status_code == 200
    assert client.delete('/photos').status_code == 503


def test_offline_serves_the_root_and_the_maintenance_route_and_nothing_else(
    client: TestClient, state_file: Path, clock: _Clock
) -> None:
    _go(state_file, clock, 'offline')
    assert client.get('/').status_code == 200
    assert client.get('/photos').status_code == 503
    answer = client.get('/curation/maintenance')
    assert answer.status_code == 200
    assert answer.json()['level'] == 'offline'


def test_with_no_file_everything_is_served_and_the_route_says_off(client: TestClient) -> None:
    from src.schemas.curation.backup import MaintenanceState

    assert client.post('/photos').status_code == 200
    answer = client.get('/curation/maintenance')
    assert answer.json()['level'] == 'off'
    assert set(answer.json()) == set(MaintenanceState.model_fields)


def test_an_unreadable_file_refuses_requests_and_the_route_still_answers_with_words(
    client: TestClient, state_file: Path, clock: _Clock
) -> None:
    state_file.write_text('not json', encoding='utf-8')
    clock.now += 1.1
    assert client.get('/photos').status_code == 503
    answer = client.get('/curation/maintenance').json()
    assert answer['reason'] == 'maintenance_unreadable'
    assert answer['message']


@pytest.fixture
def ready_client(
    reader: maintenance_state.StateReader, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    from src.routers import health

    async def up_triton() -> tuple[bool, str]:
        return True, 'ok'

    async def up_models() -> tuple[bool, str, list[dict[str, str]]]:
        return True, 'ok', []

    async def core_library_ok() -> tuple[bool, str]:
        return True, 'ok'

    async def disk_ok() -> dict[str, Any]:
        return {'ok': True, 'status': 'ok', 'volumes': {}}

    table = {'database': lambda: None, 'queue': lambda: None}
    monkeypatch.setattr(health, 'startup_probes', lambda _settings: table)
    monkeypatch.setattr(health, '_probe_triton', up_triton)
    monkeypatch.setattr(health, '_probe_required_models', up_models)
    monkeypatch.setattr(health, '_probe_core_library', core_library_ok)
    monkeypatch.setattr(health, '_disk_entry', disk_ok)
    app = FastAPI()
    app.include_router(health.router)
    return TestClient(app)


def test_ready_is_503_naming_maintenance_while_it_is_on_and_root_stays_200(
    ready_client: TestClient, state_file: Path, clock: _Clock
) -> None:
    assert ready_client.get('/ready').status_code == 200
    _go(state_file, clock, 'read_only')
    answer = ready_client.get('/ready')
    assert answer.status_code == 503
    entry = answer.json()['services']['maintenance']
    assert entry['ok'] is False
    assert entry['level'] == 'read_only'
    assert ready_client.get('/').status_code == 200


def test_a_cors_preflight_is_passed_on_even_when_offline(
    client: TestClient, state_file: Path, clock: _Clock
) -> None:
    _go(state_file, clock, 'offline')
    preflight = {'origin': 'http://localhost:5184', 'access-control-request-method': 'POST'}
    assert client.options('/photos', headers=preflight).status_code != 503
    assert client.options('/photos').status_code == 503


def test_the_app_puts_the_maintenance_layer_inside_cors_so_its_503_carries_cors_headers() -> None:
    from src.app.factory import create_app

    names = [
        getattr(m.cls, '__name__', '') for m in create_app().user_middleware
    ]  # outermost first
    assert names.index('CORSMiddleware') < names.index('MaintenanceMiddleware')


# --- workers and ticks ---------------------------------------------------------------------------


def _held(monkeypatch: pytest.MonkeyPatch, level: str) -> None:
    """Every process of this test sees the install at ``level`` (the reader is not under test here)."""
    from src.domain.maintenance import MaintenanceFile

    value = MaintenanceFile(state=domain.MaintenanceMode(level=level, reason='restore'))
    monkeypatch.setattr(maintenance_state, '_reader', _Fixed(value))


class _Fixed(maintenance_state.StateReader):
    def __init__(self, value: Any) -> None:
        super().__init__(lambda: Path('/unused'))
        self._value = value

    def read(self) -> Any:
        return self._value


def _kind(queue: str) -> Any:
    from src.config.job_kinds.kind import JobKind

    return JobKind(
        name=f'maintenance_probe_{queue}',
        task_name=f'op.maintenance_probe.{queue}',
        queue=queue,
        project_scope='deployment',
        soft_limit_s=10,
        hard_limit_s=20,
        max_queue_wait_s=60,
    )


class _Marker:
    def __init__(self) -> None:
        self.cleared: list[str] = []

    def enqueue(self, task_name: str, *, job_id: str) -> None:
        raise AssertionError('a held delivery sends nothing')

    def mark_queued(self, job_id: str, *, ttl_s: int) -> None:
        raise AssertionError('a held delivery marks nothing')

    def clear_queued(self, job_id: str) -> None:
        self.cleared.append(job_id)


@pytest.fixture
def delivery(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A delivery of ``run_job`` whose claim, handler and marker are recorded; no database."""
    import uuid

    from src.tasks.runtime import hooks, job_task

    marker = _Marker()
    previous = hooks.queue_hooks()
    hooks.install_queue_hooks(marker)
    claimed: list[uuid.UUID] = []

    def claim(job_id: uuid.UUID) -> None:
        claimed.append(job_id)  # a claim opens a session: the tests below count them

    monkeypatch.setattr(job_task, '_claim', claim)
    ran: list[str] = []

    async def handler(ctx: Any) -> None:
        ran.append('ran')

    def deliver(queue: str) -> str:
        job_id = str(uuid.uuid4())
        job_task.run_job(_kind(queue), handler, {}, job_id)
        return job_id

    class Seen:
        pass

    seen = Seen()
    seen.deliver = deliver  # type: ignore[attr-defined]
    seen.claimed = claimed  # type: ignore[attr-defined]
    seen.cleared = marker.cleared  # type: ignore[attr-defined]
    seen.ran = ran  # type: ignore[attr-defined]
    yield seen
    hooks.install_queue_hooks(previous)


@pytest.mark.parametrize('level', ['read_only', 'offline'])
def test_a_delivered_job_is_held_without_a_session_and_its_marker_cleared(
    delivery: Any, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    _held(monkeypatch, level)
    job_id = delivery.deliver('jobs')
    assert delivery.claimed == []  # no session was opened, so no row was touched
    assert delivery.ran == []
    assert delivery.cleared == [job_id]  # the reaper's rule c sends it again afterwards


def test_the_backup_queue_still_runs_under_maintenance(
    delivery: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _held(monkeypatch, 'offline')
    job_id = delivery.deliver('backup')
    assert [str(c) for c in delivery.claimed] == [job_id]
    assert delivery.cleared == []


def test_a_job_runs_as_before_when_maintenance_is_off(
    delivery: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _held(monkeypatch, 'off')
    delivery.deliver('jobs')
    assert len(delivery.claimed) == 1


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_held_job_keeps_its_row_and_attempt_count(
    pg: Any, job_env: Any, producer: Any, wakes: Any, kinds: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pending wave run: needs the test database (``-m db``)."""
    import asyncio

    from fixtures.job_rows import make_project, sql

    from src.db.session import async_session_factory
    from src.services.jobs.service import start_job
    from src.tasks.runtime.job_task import run_job

    project = make_project(pg)
    async with async_session_factory()() as session:
        job = (await start_job(session, 't_pause', project)).job
    runs: list[int] = []

    async def handler(ctx: Any) -> None:
        runs.append(ctx.attempt)

    _held(monkeypatch, 'read_only')
    await asyncio.to_thread(run_job, kinds['t_pause'], handler, {}, str(job.id))
    assert runs == []
    assert sql(pg, 'SELECT status, attempt FROM jobs WHERE id = %s', job.id) == [('queued', 0)]
    _held(monkeypatch, 'off')
    await asyncio.to_thread(run_job, kinds['t_pause'], handler, {}, str(job.id))
    assert runs == [1]


def test_a_tick_is_skipped_under_maintenance_and_its_body_never_awaited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.periodic.runner import run_periodic

    _held(monkeypatch, 'read_only')
    ran: list[str] = []

    async def body() -> str:
        ran.append('ran')
        return 'done'

    assert run_periodic('job_stats', body()) is None
    assert ran == []


def test_the_one_named_tick_still_runs_under_maintenance(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.domain.maintenance import BACKUP_MAINTENANCE_TICK
    from src.services.periodic import runner

    _held(monkeypatch, 'offline')
    seen: list[str] = []

    async def body() -> str:
        seen.append('ran')
        return 'done'

    monkeypatch.setattr(runner, 'run_with_tick_engine', lambda coro, _name: coro)
    monkeypatch.setattr(runner.asyncio, 'run', lambda coro: _drive(coro))
    assert runner.run_periodic(BACKUP_MAINTENANCE_TICK, body()) == 'done'
    assert seen == ['ran']


def _drive(coro: Any) -> Any:
    import asyncio

    return asyncio.new_event_loop().run_until_complete(coro)


def test_the_reaper_task_does_nothing_under_maintenance(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.tasks import reaper

    reaped: list[str] = []
    monkeypatch.setattr(reaper, 'reap', lambda: reaped.append('reaped'))
    _held(monkeypatch, 'offline')
    reaper.reaper.run()
    assert reaped == []
    _held(monkeypatch, 'off')
    reaper.reaper.run()
    assert reaped == ['reaped']


# Every beat task goes through ``run_periodic`` or asks ``tick_held`` itself, or is named here with
# the reason it may run while the install is held.
EXEMPT_TICKS: dict[str, str] = {}


def _tick_names() -> list[str]:
    import importlib

    from src.tasks.app import TASK_MODULES, app

    for module in TASK_MODULES:
        importlib.import_module(module)
    return sorted(n for n in app.tasks if n.startswith('op.periodic.'))


def _gated(task_name: str) -> bool:
    import ast
    import inspect
    import textwrap

    from src.tasks.app import app

    tree = ast.parse(textwrap.dedent(inspect.getsource(app.tasks[task_name].run)))
    calls = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    return bool(calls & {'run_periodic', 'tick_held'})


def test_there_are_periodic_tasks_to_check() -> None:
    names = _tick_names()
    assert 'op.periodic.reaper' in names
    assert len(names) > 30


@pytest.mark.parametrize('task_name', _tick_names())
def test_every_periodic_task_is_gated_or_named_exempt(task_name: str) -> None:
    assert _gated(task_name) or task_name in EXEMPT_TICKS, (
        f'{task_name} runs while the install is held: route it through run_periodic or ask '
        'src.utils.maintenance_state.tick_held first, or name it in EXEMPT_TICKS with the reason'
    )


# --- the leaf layer ------------------------------------------------------------------------------


def test_the_state_reader_loads_no_wire_schema_so_the_job_runtime_stays_a_leaf() -> None:
    """The trainer image carries ``src/domain``, ``src/utils`` and ``src/config``, not ``src/schemas``,
    and its runtime asks the reader before it claims a job."""
    import subprocess
    import sys

    probe = (
        "import sys; sys.path.insert(0, '.'); import src.utils.maintenance_state; "
        "print(','.join(sorted(m for m in sys.modules if m.startswith('src.schemas'))))"
    )
    result = subprocess.run(
        [sys.executable, '-I', '-c', probe],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        timeout=120,
    )
    assert result.stdout.strip() == ''


def test_the_file_state_has_the_fields_of_the_wire_state_the_route_serves() -> None:
    from src.schemas.curation.backup import MaintenanceState

    mode = domain.MaintenanceMode.model_fields
    wire = MaintenanceState.model_fields
    assert list(mode) == list(wire)
    for name in wire:
        assert mode[name].annotation == wire[name].annotation, name
        assert mode[name].default == wire[name].default, name


# --- the backup overview's maintenance state ------------------------------------------------------


def test_the_file_model_maps_onto_the_wire_state_field_for_field() -> None:
    from src.routers.curation.maintenance import wire_state
    from src.schemas.curation.backup import MaintenanceState

    mode = domain.MaintenanceMode(
        level='offline',
        reason='restore',
        run_id='run-9',
        step=5,
        steps_total=11,
        label='A label',
        message='A message',
        since='2026-11-30T03:12:00+00:00',
    )
    got = wire_state(domain.MaintenanceFile(state=mode))
    assert isinstance(got, MaintenanceState)
    for name in MaintenanceState.model_fields:
        assert getattr(got, name) == getattr(mode, name), name
    assert got.step == 5
    assert got.since == '2026-11-30T03:12:00+00:00'


def test_the_backup_overview_carries_the_real_maintenance_state(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.routers.curation.backup import current_maintenance

    monkeypatch.setattr(
        maintenance_state, '_reader', maintenance_state.StateReader(lambda: state_file)
    )
    assert current_maintenance().level == 'off'
    writer.enter('read_only', 'restore', 'run-1')
    monkeypatch.setattr(
        maintenance_state, '_reader', maintenance_state.StateReader(lambda: state_file)
    )
    got = current_maintenance()
    assert (got.level, got.reason, got.run_id) == ('read_only', 'restore', 'run-1')
    assert got.message
