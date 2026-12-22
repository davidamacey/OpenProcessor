"""An erasure that fails still finishes, or says it did not (``services/erasure/redrive.py``).

The rows of an erased photo go before its files and its copies in other projects, so a job that stops
between the two leaves them on disk. The offline tests check the pieces: the file steps ride through a
restart of the front, a run that fails settles its rows, the daily trash tick finishes what is left,
under the person who asked and never further than they asked. The ``db`` tests (pending the wave run)
do the same end to end against PostgreSQL.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import datetime as dt
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from tenacity import wait_none

from src.clients.photo_path_errors import PhotoPathUnavailableError
from src.db.repos.erasure import JobRow
from src.db.session import current_actor
from src.services.erasure import files, runner
from src.services.jobs import front_outage
from src.services.periodic import library_trash


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

PROJECT_KEY = 7
SHA = 'ab' * 32
PROJECT = uuid.UUID(int=3)
JOB = uuid.UUID(int=4)
IMAGE = uuid.UUID(int=1)
TIMEOUT_S = 120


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
    seen['held'] = AsyncMock(return_value=set())
    monkeypatch.setattr(redrive.redrive_repo, 'held_again', seen['held'])
    monkeypatch.setattr(redrive.repo, 'job_rows', AsyncMock(return_value=[]))
    monkeypatch.setattr(redrive.copies, 'erase_copies', walk)
    monkeypatch.setattr(redrive.files, 'remove_pending', remove)
    monkeypatch.setattr(runner, 'project_of', AsyncMock(return_value=_project()))
    monkeypatch.setattr(runner, 'result_of', AsyncMock(return_value=None))
    return seen


def _left(*, reach_copies: bool, actor: int | None) -> Any:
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
    leftover['held'].return_value = {('image', again.hex), ('key', 'source/photos/a.jpg')}
    cleared: list[str] = []

    async def clear(_project: Any, row: JobRow, done: Any, removed: int) -> JobRow:
        assert removed == 0
        cleared.extend(done)
        kept = tuple(e for e in row.pending_files if e not in cleared)
        return dataclasses.replace(row, pending_files=kept)

    monkeypatch.setattr(redrive, 'clear_in', clear)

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


# --- database (pending the wave run) ---------------------------------------------------------------


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    client.remove_links = AsyncMock(return_value=[])
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: MagicMock())
    monkeypatch.setattr(files, 'storage_root_paths', dict)
    monkeypatch.setattr(front_outage, 'FRONT_OUTAGE_BUDGET_S', 0.0)
    return client


def _job(pg: Any, project: uuid.UUID) -> uuid.UUID:
    import psycopg

    job = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            (job, project),
        )
    return job


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall() if cursor.description else []


def _end(pg: Any, job: uuid.UUID, status: str) -> None:
    finished = 'now()' if status in ('failed', 'cancelled') else 'NULL'
    _sql(pg, "UPDATE jobs SET status = 'running' WHERE id = %s", job)
    _sql(pg, f'UPDATE jobs SET status = %s, finished_at = {finished} WHERE id = %s', status, job)


def _redrive_jobs(pg: Any, project: uuid.UUID) -> list[uuid.UUID]:
    found = _sql(
        pg,
        "SELECT id FROM jobs WHERE project_id = %s AND kind = 'library_erasure' "
        "AND params ->> 'subject' = 'redrive'",
        project,
    )
    return [r[0] for r in found]


async def _trash(project: uuid.UUID, keys: list[int]) -> None:
    from _library_gf_seed import builder_for

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.record import human

    await human.run_gallery_act(
        project,
        kind='trash',
        params={},
        photo_keys=keys,
        build_for=builder_for(ClaimKind.TRASHED, Empty()),
    )


def _tick_of(pg: Any, project: uuid.UUID, kind: str) -> Any:
    return SimpleNamespace(
        id=project,
        lock_key=_sql(pg, 'SELECT lock_key FROM projects WHERE id = %s', project)[0][0],
        record=SimpleNamespace(kind=kind),
    )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_after_a_failed_erase_the_next_tick_removes_the_files_and_the_copies(
    pg: Any, front: MagicMock
) -> None:
    from _copy_world import add_copy, library_world, slug_of, workspace

    from src.clients.photo_path_errors import PhotoPathRefusedError

    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 2)
        await _trash(library, keys[:1])
        return library, keys, ids

    library, _keys, ids = asyncio.run(seed())
    copy_in = workspace(pg, 'van')
    add_copy(pg, copy_in, ids[0], (slug_of(pg, library), ids[0]))
    job = _job(pg, library)

    async def scenario() -> None:
        front.forget_derived.side_effect = PhotoPathRefusedError(
            'forget-derived', 'store_not_local', 'refused'
        )
        ctx = _ctx({'subject': 'trash', 'watermark': dt.datetime.now(dt.UTC).isoformat()})
        ctx.job_id, ctx.project_id = job, library
        with pytest.raises(PhotoPathRefusedError):
            await runner.run(ctx)
        _end(pg, job, 'failed')
        front.forget_derived.side_effect = None
        async with asyncio.timeout(TIMEOUT_S):
            # the library's tick finishes its rows; the copy's row is its own project's
            for project, kind in ((library, 'library'), (copy_in, 'workspace')):
                await library_trash.expire_one(_tick_of(pg, project, kind))
                (again,) = _redrive_jobs(pg, project)
                redo = _ctx({'subject': 'redrive'})
                redo.job_id, redo.project_id = again, project
                await runner.run(redo)

    asyncio.run(scenario())

    assert _sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', copy_in) == [(0,)]
    left = _sql(
        pg,
        'SELECT state, pending_files FROM erasure_jobs WHERE project_id = ANY(%s) ORDER BY state',
        [library, copy_in],
    )
    assert [r for r in left if r[1]] == [], 'no row holds files any more'
    assert _sql(pg, 'SELECT state FROM erasure_jobs WHERE job_id = %s', job) != []
    assert {r[0] for r in left} <= {'failed', 'done'}
    sent = [i for c in front.forget_derived.await_args_list if len(c.args) > 1 for i in c.args[1]]
    assert ids[0].hex in sent
    assert _sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', library) == [(1,)], (
        'the photo that was never trashed stays'
    )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_forget_that_fails_is_marked_failed_and_the_person_can_be_forgotten_again(
    pg: Any, monkeypatch: pytest.MonkeyPatch, front: MagicMock
) -> None:
    from db._library_people_seed import look, new_people_world, put_faces

    from src.db.repos import person_faces
    from src.db.session import async_session_factory, project_tx

    w = new_people_world(pg)
    ada = w.person()
    for face in put_faces(w, [(look(0), 1)]):
        w.assign(face, ada)
    w.fold([r[0] for r in w.sql('SELECT face_key FROM faces')])
    job = _job(pg, w.project)

    async def scenario() -> set[int]:
        monkeypatch.setattr(runner, '_person_chunk', AsyncMock(side_effect=OSError('disk')))
        ctx = _ctx({'subject': 'person', 'person_entity_id': 'unused'})
        ctx.job_id, ctx.project_id = job, w.project
        monkeypatch.setattr(runner, '_person_key', AsyncMock(return_value=ada))
        with pytest.raises(OSError, match='disk'):
            await runner.run(ctx)
        async with async_session_factory()() as session, project_tx(session, w.project):
            return await person_faces.persons_under_forget(session, w.project)

    with w.bound():
        busy = asyncio.run(scenario())

    assert busy == set()
    assert _sql(pg, 'SELECT state FROM erasure_jobs WHERE job_id = %s', job) == [('failed',)]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize('status', ['running', 'interrupted', 'paused'])
def test_a_tick_leaves_the_row_of_a_live_or_resumable_job_alone(
    pg: Any, front: MagicMock, status: str
) -> None:
    from _library_gf_seed import library_project

    from src.services.erasure import redrive

    project = library_project(pg, 'live-job')
    job = _job(pg, project)
    _sql(pg, "UPDATE jobs SET status = 'running' WHERE id = %s", job)
    if status != 'running':
        _sql(pg, 'UPDATE jobs SET status = %s WHERE id = %s', status, job)

    async def scenario() -> None:
        await runner.open_row(job, project, 'photo')
        _sql(
            pg,
            'UPDATE erasure_jobs SET pending_files = %s WHERE job_id = %s',
            [f'derived:{IMAGE.hex}'],
            job,
        )
        await redrive.tick_project(project)

    asyncio.run(scenario())

    assert _sql(pg, 'SELECT state, pending_files FROM erasure_jobs WHERE job_id = %s', job) == [
        ('running', [f'derived:{IMAGE.hex}'])
    ]
    assert _redrive_jobs(pg, project) == []
    front.forget_derived.assert_not_awaited()
