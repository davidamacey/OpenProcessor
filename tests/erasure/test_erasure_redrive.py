"""An erasure that fails still finishes, or says it did not (``services/erasure/redrive.py``).

The rows of an erased photo go before its files and its copies in other projects, so a job that stops
between the two leaves them on disk. The offline tests check the pieces: the file steps ride through a
restart of the front, a run that fails settles its rows, the daily trash tick finishes what is left,
under the person who asked and never further than they asked. ``test_erasure_redrive_db.py`` does the
same against PostgreSQL (pending the wave run).
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.exc import DBAPIError
from tenacity import wait_none

from src.clients.photo_path_errors import PhotoPathUnavailableError
from src.db.repos.erasure import JobRow
from src.db.session import bind_user_actor, current_actor
from src.domain.job_failure import JobFailedError
from src.services.erasure import files, runner
from src.services.jobs import front_outage
from src.services.periodic import library_trash
from src.services.sharing import share_zip
from src.tasks.runtime import job_task


PROJECT_KEY = 7
SHA = 'ab' * 32
PROJECT = uuid.UUID(int=3)
JOB = uuid.UUID(int=4)
IMAGE = uuid.UUID(int=1)


def _project(kind: str = 'library') -> Any:
    return SimpleNamespace(id=PROJECT, lock_key=PROJECT_KEY, slug='cars', kind=kind)


def _ctx(params: dict[str, Any], *, lost: bool = False) -> Any:
    return SimpleNamespace(
        job_id=JOB,
        project_id=PROJECT,
        params=params,
        progress=AsyncMock(),
        lost=lambda: lost,
    )


def _row(*pending: str, state: str = 'failed') -> JobRow:
    return JobRow(uuid.uuid4(), PROJECT, state, {}, pending)


# --- the file steps ride through a restart of the front -------------------------------------------


@pytest.mark.usefixtures('nothing_held')
@pytest.mark.asyncio
async def test_the_file_steps_are_repeated_while_the_front_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    client.forget_derived = AsyncMock(side_effect=[PhotoPathUnavailableError('down'), 1])
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_WAIT', wait_none())
    cleared: list[int] = []

    async def clear(_project: Any, row: Any, _done: Any, removed: int) -> Any:
        cleared.append(removed)
        return row

    monkeypatch.setattr(files, '_clear', clear)

    await files.remove_pending(_project(), _row(f'derived:{IMAGE.hex}', state='running'))

    assert client.forget_derived.await_count == 2
    assert cleared == [1], 'the files are counted once, however often the call was repeated'


# --- a run that stops settles its rows -------------------------------------------------------------


@pytest.fixture
def settled(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    from src.services.erasure import redrive

    settle = AsyncMock(return_value=1)
    monkeypatch.setattr(redrive, 'settle_job', settle)
    return settle


@pytest.mark.parametrize(
    'params',
    [
        {'subject': 'person', 'person_entity_id': 'x'},
        {'subject': 'trash', 'watermark': '2026-01-01T00:00:00+00:00'},
    ],
)
def test_a_run_that_fails_settles_its_rows_and_raises_the_failure(
    params: dict[str, Any], monkeypatch: pytest.MonkeyPatch, settled: AsyncMock
) -> None:
    broken = AsyncMock(side_effect=OSError('the disk is gone'))
    monkeypatch.setattr(runner, '_person_key', AsyncMock(return_value=5))
    monkeypatch.setattr(runner, 'project_of', AsyncMock(return_value=_project()))
    monkeypatch.setattr(runner, 'erase_person', broken)
    monkeypatch.setattr(runner, 'erase_photos', broken)

    with pytest.raises(OSError, match='disk is gone'):
        asyncio.run(runner.run(_ctx(params)))

    settled.assert_awaited_once_with(JOB)


def test_a_run_that_lost_its_lease_leaves_its_rows_to_the_attempt_that_resumes(
    monkeypatch: pytest.MonkeyPatch, settled: AsyncMock
) -> None:
    monkeypatch.setattr(runner, '_person_key', AsyncMock(return_value=5))
    monkeypatch.setattr(runner, 'erase_person', AsyncMock(side_effect=OSError('lost')))

    with pytest.raises(OSError, match='lost'):
        asyncio.run(runner.run(_ctx({'subject': 'person', 'person_entity_id': 'x'}, lost=True)))

    settled.assert_not_awaited()


def test_a_job_that_finds_its_row_settled_fails_instead_of_reporting_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield object()

    monkeypatch.setattr(runner, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(runner, 'deployment_tx', scope)
    monkeypatch.setattr(runner.repo, 'open_job', AsyncMock(return_value=_row()))

    with pytest.raises(runner.ErasureSettledError):
        asyncio.run(runner.open_row(JOB, PROJECT, 'person', entity_key=5))


@pytest.mark.parametrize(
    ('args', 'settles'), [(('time_limit',), True), ((), False)], ids=['soft-limit', 'shutdown']
)
def test_a_run_cancelled_at_its_time_limit_settles_its_rows_and_a_shutdown_does_not(
    args: tuple[str, ...], settles: bool, monkeypatch: pytest.MonkeyPatch, settled: AsyncMock
) -> None:
    """A shutdown interrupts the job, which resumes from its rows; the time limit ends it."""
    monkeypatch.setattr(runner, '_person_key', AsyncMock(return_value=5))
    monkeypatch.setattr(
        runner, 'erase_person', AsyncMock(side_effect=asyncio.CancelledError(*args))
    )

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner.run(_ctx({'subject': 'person', 'person_entity_id': 'x'})))

    assert settled.await_count == int(settles)


def test_the_jobs_own_time_limit_cancels_the_handler_saying_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, ...]] = []

    class Context:
        def __init__(self, *_args: Any, **_more: Any) -> None:
            pass

        async def aclose(self) -> None:
            pass

    async def handler(_ctx: Any) -> None:
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError as cancelled:
            seen.append(cancelled.args)
            raise

    engine = SimpleNamespace(dispose=AsyncMock())
    monkeypatch.setattr(job_task, 'new_task_async_engine', lambda _name: engine)
    monkeypatch.setattr(job_task, 'JobContext', Context)
    for name in ('bind_async_engine', 'job_actor'):
        monkeypatch.setattr(job_task, name, lambda *_a: contextlib.nullcontext())
    monkeypatch.setattr(job_task.job_keys, 'carrying', lambda _key: contextlib.nullcontext())
    kind: Any = SimpleNamespace(name='library_erasure', soft_limit_s=0.05)
    claim: Any = SimpleNamespace(
        job=SimpleNamespace(requested_by_user_key=1),
        head=SimpleNamespace(project_slug='cars'),
        api_key=None,
    )

    ran = asyncio.run(job_task._main(kind, handler, {}, claim, MagicMock()))

    assert ran.how == 'time_limit'
    assert seen == [('time_limit',)]


# --- the daily trash tick --------------------------------------------------------------------------


@pytest.fixture
def tick_world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    from src.services.erasure import redrive

    seen: dict[str, Any] = {'swept': [], 'started': []}

    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield object()

    async def sweep(project_id: uuid.UUID) -> None:
        seen['swept'].append(project_id)

    async def start(project_id: uuid.UUID, kind: str, key: str, **more: Any) -> bool:
        seen['started'].append((kind, key, dict(more['params'])))
        return True

    monkeypatch.setattr(library_trash, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(library_trash, 'project_tx', scope)
    monkeypatch.setattr(library_trash, 'has_expired', AsyncMock(return_value=True))
    monkeypatch.setattr(library_trash, 'start_job_or_busy', start)
    monkeypatch.setattr(redrive, 'tick_project', sweep)
    return seen


def _tick_project(kind: str) -> Any:
    return SimpleNamespace(id=PROJECT, record=SimpleNamespace(kind=kind))


@pytest.mark.parametrize('kind', ['library', 'workspace'])
def test_the_trash_tick_finishes_leftover_erasures_of_every_project(
    kind: str, tick_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        library_trash, 'expiry_cutoff', AsyncMock(return_value=dt.datetime.now(dt.UTC))
    )

    asyncio.run(library_trash.expire_one(_tick_project(kind)))

    assert tick_world['swept'] == [PROJECT]
    assert bool(tick_world['started']) == (kind == 'library')


def test_every_tick_of_a_day_asks_for_the_same_expiry_and_erases_no_further_than_the_retention(
    tick_world: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    morning = dt.datetime(2026, 1, 9, 1, 15, 30, tzinfo=dt.UTC)
    for cutoff in (morning, morning + dt.timedelta(hours=7)):
        monkeypatch.setattr(library_trash, 'expiry_cutoff', AsyncMock(return_value=cutoff))
        asyncio.run(library_trash.expire_one(_tick_project('library')))

    first, second = tick_world['started']
    assert first == second
    assert first[2]['watermark'] == '2026-01-09T00:00:00+00:00'


def test_the_ticks_of_a_day_start_at_most_one_redrive(monkeypatch: pytest.MonkeyPatch) -> None:
    """A row that can never finish must not add a failed job every tick."""
    from src.services.erasure import redrive

    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield object()

    start = AsyncMock(return_value=True)
    monkeypatch.setattr(redrive, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(redrive, 'deployment_tx', scope)
    monkeypatch.setattr(redrive.redrive_repo, 'lock_dead_rows', AsyncMock(return_value=[]))
    monkeypatch.setattr(redrive.redrive_repo, 'rows_with_work_left', AsyncMock(return_value=[1]))
    monkeypatch.setattr(redrive, 'start_job_or_busy', start)
    days = {dt.datetime.now(dt.UTC).date().isoformat()}

    asyncio.run(redrive.tick_project(PROJECT))

    days.add(dt.datetime.now(dt.UTC).date().isoformat())
    assert start.await_args is not None
    key = start.await_args.args[2]
    assert key in {f'library_erasure:redrive:{PROJECT}:{day}' for day in days}


# --- finishing what a stopped job left -------------------------------------------------------------


@pytest.fixture
def leftover(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """``redrive.run`` with the rows left by a stopped job; records each step and who did it."""
    from src.services.erasure import redrive

    seen: dict[str, Any] = {'rows': [], 'steps': []}

    @contextlib.asynccontextmanager
    async def scope(*_args: Any) -> Any:
        yield object()

    async def walk(_job: Any, _project: Any, ids: Any, _erase: Any) -> None:
        actor = current_actor()
        seen['steps'].append(('copies', actor and actor.user_key, list(ids)))

    async def remove(_project: Any, row: Any, **_more: Any) -> Any:
        seen['steps'].append(('files', row.pending_files))
        return row

    async def work(_session: Any, _project: Any, *_args: Any) -> Any:
        return seen['rows']

    monkeypatch.setattr(redrive, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(redrive, 'deployment_tx', scope)
    monkeypatch.setattr(redrive.redrive_repo, 'rows_with_work_left', work)
    seen['zips'] = AsyncMock(return_value=0)
    monkeypatch.setattr(share_zip, 'delete_files', seen['zips'])
    seen['appended'] = AsyncMock()
    monkeypatch.setattr(redrive.repo, 'finish_chunk', seen['appended'])
    seen['held'] = AsyncMock(return_value=set())
    monkeypatch.setattr(redrive.redrive_repo, 'held_again', seen['held'])
    monkeypatch.setattr(files, 'async_session_factory', lambda: scope)
    monkeypatch.setattr(files, 'deployment_tx', scope)
    monkeypatch.setattr(redrive.repo, 'job_rows', AsyncMock(return_value=[]))
    monkeypatch.setattr(redrive.copies, 'erase_copies', walk)
    monkeypatch.setattr(redrive.files, 'remove_pending', remove)
    monkeypatch.setattr(runner, 'project_of', AsyncMock(return_value=_project()))
    monkeypatch.setattr(runner, 'result_of', AsyncMock(return_value=None))
    return seen


def _left(*, reach_copies: bool | None, actor: int | None) -> Any:
    from src.db.repos.erasure_redrive import WorkRow

    return WorkRow(_row(f'derived:{IMAGE.hex}'), reach_copies, actor)


def test_the_copies_go_first_as_the_person_who_asked_for_the_erasure(
    leftover: dict[str, Any],
) -> None:
    from src.services.erasure import redrive

    leftover['rows'] = [_left(reach_copies=True, actor=42)]

    asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert leftover['steps'] == [
        ('copies', 42, [IMAGE]),
        ('files', (f'derived:{IMAGE.hex}',)),
    ]


def test_a_row_whose_erasure_reached_no_copies_removes_its_files_and_nothing_else(
    leftover: dict[str, Any],
) -> None:
    from src.services.erasure import redrive

    leftover['rows'] = [_left(reach_copies=False, actor=42)]

    asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert [s[0] for s in leftover['steps']] == ['files']


def test_a_photo_added_again_since_the_erasure_keeps_its_files_and_copies(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    again, gone = uuid.UUID(int=8), uuid.UUID(int=9)
    entries = (
        f'derived:{again.hex}',
        f'outbound:{again.hex}',
        'sidecar:sidecars/photos/a.jpg.xmp',
        f'derived:{gone.hex}',
    )
    work = _left(reach_copies=True, actor=None)
    leftover['rows'] = [dataclasses.replace(work, row=_row(*entries))]
    path = 'source/photos/a.jpg'  # a photo row holds it, so it answers both kinds
    leftover['held'].return_value = {('image', again.hex), ('key', path), ('photo_key', path)}
    cleared: list[str] = []

    async def clear(_project: Any, row: JobRow, done: Any, removed: int) -> JobRow:
        assert removed == 0
        cleared.extend(done)
        kept = tuple(e for e in row.pending_files if e not in cleared)
        return dataclasses.replace(row, pending_files=kept)

    monkeypatch.setattr(files, 'clear_in', clear)

    asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert sorted(cleared) == sorted(entries[:3])
    assert leftover['steps'] == [
        ('copies', None, [gone]),
        ('files', (f'derived:{gone.hex}',)),
    ]


def test_one_row_that_cannot_be_finished_does_not_hold_back_the_others(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    first, second = (_left(reach_copies=False, actor=None) for _ in range(2))
    leftover['rows'] = [first, second]
    done: list[uuid.UUID] = []

    async def remove(_project: Any, row: Any, **_more: Any) -> Any:
        if row.id == first.row.id:
            raise OSError('stuck')
        done.append(row.id)
        return row

    monkeypatch.setattr(redrive.files, 'remove_pending', remove)

    with pytest.raises(OSError, match='stuck'):
        asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert done == [second.row.id]


def test_copies_nobody_started_as_a_person_are_walked_as_the_system_not_as_the_clicker(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    leftover['rows'] = [_left(reach_copies=True, actor=None)]
    seen: list[str | None] = []

    async def walk(*_args: Any) -> None:
        actor = current_actor()
        seen.append(None if actor is None else actor.kind)

    monkeypatch.setattr(redrive.copies, 'erase_copies', walk)

    async def retried_by_a_person() -> None:
        with bind_user_actor(42):
            await redrive.run(JOB, PROJECT, progress=None)

    asyncio.run(retried_by_a_person())

    assert seen == ['system']


def test_a_row_with_an_unknown_reach_keeps_the_record_of_its_photos_and_reaches_nothing(
    leftover: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """A row from before the upgrade whose job is gone: the ids are the only trace of its copies."""
    from src.services.erasure import redrive

    other = uuid.UUID(int=2)
    work = _left(reach_copies=None, actor=None)
    row = _row(f'derived:{IMAGE.hex}', f'derived:{other.hex}')
    leftover['rows'] = [dataclasses.replace(work, row=row)]

    asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert [s[0] for s in leftover['steps']] == ['files'], 'no copy is looked for'
    appended = leftover['appended'].await_args.args
    assert appended[2] == row.id
    assert appended[4] == [f'unwalked:{IMAGE.hex}', f'unwalked:{other.hex}']
    assert appended[3] == {'copies_not_walked': 2}
    assert 'photos=2' in caplog.text


def test_a_recorded_photo_is_no_file_to_remove() -> None:
    split = files.split_entries([f'unwalked:{IMAGE.hex}'], PROJECT_KEY)

    assert split == files.Pending()


def test_the_librarys_share_zips_go_even_when_a_row_fails(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    leftover['rows'] = [_left(reach_copies=False, actor=None)]
    monkeypatch.setattr(redrive.files, 'remove_pending', AsyncMock(side_effect=OSError('stuck')))

    with pytest.raises(OSError, match='stuck'):
        asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    leftover['zips'].assert_awaited_once_with(PROJECT, PROJECT_KEY)


def test_a_disabled_persons_row_fails_the_job_saying_why(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    class RefusedError(Exception):
        sqlstate = '42501'
        diag = SimpleNamespace(message_primary='user_not_active')

    leftover['rows'] = [_left(reach_copies=True, actor=42)]
    monkeypatch.setattr(
        redrive.copies,
        'erase_copies',
        AsyncMock(side_effect=DBAPIError('SELECT op_bind_scope()', {}, RefusedError())),
    )

    with pytest.raises(JobFailedError, match='person who asked for it') as failed:
        asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert failed.value.code == 'user_not_active'
    assert [s[0] for s in leftover['steps']] == ['files'], "the library's own files still go"
    assert leftover['appended'].await_args.args[4] == [f'unwalked:{IMAGE.hex}']


def test_a_person_who_lost_a_membership_keeps_the_rows_entries_for_a_later_pass(
    leftover: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.erasure import redrive

    class RefusedError(Exception):
        sqlstate = '42501'
        diag = SimpleNamespace(message_primary='not_a_member')

    leftover['rows'] = [_left(reach_copies=True, actor=42)]
    monkeypatch.setattr(
        redrive.copies,
        'erase_copies',
        AsyncMock(side_effect=DBAPIError('SELECT op_bind_scope()', {}, RefusedError())),
    )

    with pytest.raises(JobFailedError):
        asyncio.run(redrive.run(JOB, PROJECT, progress=None))

    assert leftover['steps'] == []
    leftover['appended'].assert_not_awaited()
