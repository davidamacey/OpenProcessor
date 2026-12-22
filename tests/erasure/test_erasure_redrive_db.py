"""Finishing a stopped erasure against PostgreSQL (database tier, pending the wave run).

The offline pieces are in ``test_erasure_redrive.py`` and ``test_erasure_held_again.py``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services.erasure import files, runner
from src.services.jobs import front_outage
from src.services.periodic import library_trash


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

IMAGE = uuid.UUID(int=1)
TIMEOUT_S = 120


def _ctx(params: dict[str, Any], *, lost: bool = False) -> Any:
    return SimpleNamespace(
        job_id=None, project_id=None, params=params, progress=AsyncMock(), lost=lambda: lost
    )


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


def _job(
    pg: Any, project: uuid.UUID, kind: str = 'library_erasure', queue: str = 'library'
) -> uuid.UUID:
    import psycopg

    job = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, %s, %s, 'queued', interval '1 hour', 'test')",
            (job, project, kind, queue),
        )
    return job


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cursor = conn.execute(sql, params)
        return cursor.fetchall() if cursor.description else []


def _claim(pg: Any, job: uuid.UUID) -> None:
    """``queued -> running`` as a worker's claim leaves it: a live job holds an owner and a lease."""
    _sql(
        pg,
        "UPDATE jobs SET status = 'running', owner = 'w:1', "
        "lease_expires_at = now() + interval '2 minutes' WHERE id = %s",
        job,
    )


def _end(pg: Any, job: uuid.UUID) -> None:
    _claim(pg, job)
    _sql(pg, "UPDATE jobs SET status = 'failed', finished_at = now() WHERE id = %s", job)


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
        _end(pg, job)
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
    _claim(pg, job)
    if status != 'running':
        reason = 'user' if status == 'paused' else None
        _sql(
            pg, 'UPDATE jobs SET status = %s, pause_reason = %s WHERE id = %s', status, reason, job
        )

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


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_resumed_erase_leaves_the_files_of_a_photo_added_again_in_the_database(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _copy_world import add_copy, library_world, lock_key, slug_of, workspace

    from src.clients.photo_path_errors import PhotoPathRefusedError

    async def seed() -> tuple[uuid.UUID, list[int], list[uuid.UUID]]:
        library, keys, ids = await library_world(pg, 2)
        await _trash(library, keys[:1])
        return library, keys, ids

    library, keys, ids = asyncio.run(seed())
    ((storage_key,),) = _sql(pg, 'SELECT storage_key FROM photos WHERE photo_key = %s', keys[0])
    copy_in = workspace(pg, 'van')
    add_copy(pg, copy_in, ids[0], (slug_of(pg, library), ids[0]))
    job = _job(pg, library)
    monkeypatch.setattr(runner, 'sweep_renders', AsyncMock())
    monkeypatch.setattr(runner.share_zip, 'delete_files', AsyncMock())

    def attempt(*, lost: bool) -> Any:
        ctx = _ctx(
            {'subject': 'trash', 'watermark': dt.datetime.now(dt.UTC).isoformat()}, lost=lost
        )
        ctx.job_id, ctx.project_id = job, library
        return runner.run(ctx)

    async def scenario() -> None:
        front.forget_derived.side_effect = PhotoPathRefusedError(
            'forget-derived', 'store_not_local', 'refused'
        )
        with pytest.raises(PhotoPathRefusedError):
            await attempt(lost=True)
        add_copy(pg, library, ids[0], None, storage_key=storage_key)
        front.forget_derived.reset_mock(side_effect=True)
        async with asyncio.timeout(TIMEOUT_S):
            await attempt(lost=False)

    asyncio.run(scenario())

    forgotten = {
        c.args[0]: c.args[1] for c in front.forget_derived.await_args_list if len(c.args) > 1
    }
    assert ids[0].hex not in forgotten.get(lock_key(pg, library), []), 'added again: its files stay'
    assert ids[0].hex in forgotten[lock_key(pg, copy_in)], 'the erased copy goes'
    assert _sql(pg, 'SELECT count(*) FROM photos WHERE project_id = %s', library) == [(2,)]
    assert _sql(
        pg, 'SELECT DISTINCT state, pending_files FROM erasure_jobs WHERE job_id = %s', job
    ) == [('done', [])]


async def _left_row(pg: Any, job: uuid.UUID, project: uuid.UUID, entry: str) -> Any:
    """The job's row holding ``entry``, as an earlier attempt left it."""
    row = await runner.open_row(job, project, 'photo')
    _sql(pg, 'UPDATE erasure_jobs SET pending_files = %s WHERE id = %s', [entry], row.id)
    return dataclasses.replace(row, pending_files=(entry,))


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_an_upload_file_waits_for_a_live_combine_into_the_project(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _copy_world import slug_of
    from _library_gf_seed import library_project

    project = library_project(pg, 'uploads')
    key = f'source/project_state/{slug_of(pg, project)}/uploads/combined/cars/a.jpg'
    store = MagicMock()
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: store)
    combine = _job(pg, project, 'combine', 'jobs')
    job = _job(pg, project)

    async def scenario() -> None:
        row = await _left_row(pg, job, project, f'upload:{key}')
        record = await runner.project_of(project)
        async with asyncio.timeout(TIMEOUT_S):
            waiting = await files.remove_pending(record, row)
            assert waiting.pending_files == (f'upload:{key}',)
            store.delete_upload.assert_not_called()
            _end(pg, combine)
            done = await files.remove_pending(record, waiting)
        assert done.pending_files == ()
        store.delete_upload.assert_called_once_with(key, record.slug)

    asyncio.run(scenario())


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize('held_as', ['photo', 'member'])
def test_a_left_quarantine_move_keeps_a_file_another_library_has_scanned(
    pg: Any, front: MagicMock, monkeypatch: pytest.MonkeyPatch, held_as: str
) -> None:
    from _copy_world import add_copy
    from _library_gf_seed import library_project

    mine, other = library_project(pg, 'quar-a'), library_project(pg, 'quar-b')
    key, sha = 'source/photos/shared.jpg', 'cd' * 32
    theirs = key if held_as == 'photo' else 'source/photos/theirs.jpg'
    photo = add_copy(pg, other, uuid.uuid4(), None, storage_key=theirs, sha256=bytes.fromhex(sha))
    if held_as == 'member':
        _sql(
            pg,
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
            "VALUES (%s, %s, 'raw', %s, 1)",
            photo,
            other,
            key,
        )
    move = AsyncMock(return_value=0)
    monkeypatch.setattr(files.quarantine, 'move_pending', move)
    job = _job(pg, mine)

    async def scenario() -> None:
        row = await _left_row(pg, job, mine, f'quarantine:{sha}:{key}')
        record = await runner.project_of(mine)
        done = await files.remove_pending(record, row)
        assert done.pending_files == ()

    asyncio.run(scenario())

    move.assert_not_awaited()


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize('held_as', ['photo', 'member'])
def test_an_exported_sidecar_and_preview_stay_only_for_a_photo_that_holds_them(
    pg: Any, front: MagicMock, held_as: str
) -> None:
    """A member row (an adopted Live Photo clip) keeps the file, not what was made from the erased item."""
    from _copy_world import add_copy
    from _library_gf_seed import library_project

    project = library_project(pg, 'sidecar')
    key, sha = 'source/photos/clip.mov', 'cd' * 32
    if held_as == 'photo':
        add_copy(pg, project, uuid.uuid4(), None, storage_key=key, sha256=bytes.fromhex(sha))
    else:
        still = add_copy(pg, project, uuid.uuid4(), None, storage_key='source/photos/still.heic')
        _sql(
            pg,
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes, '
            "content_sha256) VALUES (%s, %s, 'motion', %s, 1, %s)",
            still,
            project,
            key,
            bytes.fromhex(sha),
        )
    job = _job(pg, project)
    sidecar, preview = 'sidecars/photos/clip.mov.xmp', f'raw_previews/cd/{sha}.jpg'

    async def scenario() -> None:
        record = await runner.project_of(project)
        for entry in (f'sidecar:{sidecar}', f'rawpreview:{sha}'):
            row = await _left_row(pg, job, project, entry)
            assert (await files.remove_pending(record, row)).pending_files == ()

    asyncio.run(scenario())

    paths = [p for c in front.forget_derived.await_args_list for p in c.kwargs.get('paths') or ()]
    assert paths == ([] if held_as == 'photo' else [sidecar, preview])
