"""The erasure runner's photo subject: chunks, resume, the per-project guard and the job's answer.

The offline tests check the pure parts (file entries, the chunk bound, the job's parameters). The
``db`` tests erase a trashed library through the runner against a real PostgreSQL: a job killed after
its first chunk resumes and ends with the same counts; a photo taken out of the trash stays; the
guard of one project's row lets nothing of another project go.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

from src.services.erasure import files, runner


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

PROJECT_KEY = 7
SLUG = 'cars'
SHA = 'ab' * 32
TIMEOUT_S = 120


# --- offline ---------------------------------------------------------------------------------------


def test_a_chunk_names_derived_files_sidecars_originals_and_upload_copies() -> None:
    image = uuid.UUID(int=1)
    original = f'store/projects/{PROJECT_KEY}/originals/ab/{SHA}'
    upload = f'source/project_state/{SLUG}/uploads/set/a.jpg'
    combined = f'source/project_state/{SLUG}/uploads/combined/vans/b.jpg'
    entries = files.chunk_entries(
        [image],
        [original, upload, 'source/photos/2024/c.jpg'],
        [combined, original, f'store/projects/{PROJECT_KEY + 1}/originals/ab/{SHA}'],
        project_key=PROJECT_KEY,
        project_slug=SLUG,
    )
    assert entries == [
        f'derived:{image.hex}',
        f'original:{original}',
        f'upload:{upload}',
        'sidecar:sidecars/project_state/cars/uploads/set/a.jpg.xmp',
        'sidecar:sidecars/photos/2024/c.jpg.xmp',
        f'upload:{combined}',
    ]


def test_an_original_of_another_project_is_not_ours() -> None:
    assert (
        files.original_sha(f'store/projects/{PROJECT_KEY}/originals/ab/{SHA}', PROJECT_KEY) == SHA
    )
    assert files.original_sha(f'store/projects/8/originals/ab/{SHA}', PROJECT_KEY) is None
    assert files.original_sha('source/photos/a.jpg', PROJECT_KEY) is None


def test_an_explicit_set_holds_at_most_one_chunk() -> None:
    runner.PhotoKeys(tuple(range(runner.CHUNK)))
    with pytest.raises(ValueError, match='at most'):
        runner.PhotoKeys(tuple(range(runner.CHUNK + 1)))


@pytest.mark.parametrize(
    'params',
    [
        {'subject': 'everything'},
        {'subject': 'trash'},
        {'subject': 'trash', 'watermark': '2026-01-01T00:00:00'},
    ],
)
def test_the_job_refuses_parameters_it_cannot_act_on(
    params: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = type('Ctx', (), {'job_id': uuid.uuid4(), 'project_id': uuid.uuid4(), 'params': params})()

    async def no_project(_project_id: uuid.UUID) -> Any:
        return type('Row', (), {'kind': 'library'})()

    monkeypatch.setattr(runner, '_project', no_project)
    with pytest.raises(runner.ErasureParamsError):
        asyncio.run(runner.run(ctx))


def test_the_job_result_is_the_trash_dialog_answer() -> None:
    result = runner.ErasureResult(3, 5, 2, 9, runner.nothing_kept())
    assert runner.job_result(result) == {
        'n_photos': 3,
        'n_items': 5,
        'n_faces': 2,
        'kept_for_models': {'n_photos': 0, 'projects': [], 'sentence': ''},
    }


# --- database --------------------------------------------------------------------------------------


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


def _seed_children(pg: Any, project: uuid.UUID, keys: list[int]) -> None:
    """An item and a face on every photo, and an upload-copy storage key on the first."""
    import psycopg
    from _storage_seed import BOX, analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        faces = analyser(conn, 'face_detector', 'scrfd')
        for key in keys:
            conn.execute(
                'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, %s)',
                (project, key, uuid.uuid4()),
            )
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                "det_score) VALUES (%s, %s, %s, %s, %s::real[], '{0,0,0,0,0,0,0,0,0,0}', 0.9)",
                (project, key, uuid.uuid4(), faces, BOX),
            )
        conn.execute(
            'UPDATE photos SET storage_key = %s WHERE photo_key = %s',
            ('source/project_state/x/uploads/a.jpg', keys[0]),
        )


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


def _rows(pg: Any, sql: str, params: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql, params).fetchall()


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_a_killed_trash_erase_resumes_and_ends_with_the_same_counts(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from _library_gf_seed import TIMELINE_NOW, library_photos, library_project, timeline_of_rows

    project = library_project(pg, 'erase-trash')
    job = _job(pg, project)
    monkeypatch.setattr(runner, 'CHUNK', 2)
    real_chunk = runner._photo_chunk
    calls = 0

    async def killed_after_one(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('worker killed')
        return await real_chunk(*args)

    async def scenario() -> tuple[list[int], int, runner.ErasureResult]:
        keys = await library_photos(project, 6)
        _seed_children(pg, project, keys)
        await _trash(project, keys[:5])
        watermark = dt.datetime.now(dt.UTC)
        subject = runner.TrashedBefore(watermark)
        monkeypatch.setattr(runner, '_photo_chunk', killed_after_one)
        with pytest.raises(RuntimeError, match='killed'):
            await runner.erase_photos(job, project, subject, reach_copies=True)
        monkeypatch.setattr(runner, '_photo_chunk', real_chunk)
        async with asyncio.timeout(TIMEOUT_S):
            result = await runner.erase_photos(job, project, subject, reach_copies=True)
            again = await runner.erase_photos(job, project, subject, reach_copies=True)
        assert again == result
        return keys, keys[5], result

    keys, kept, result = asyncio.run(scenario())
    assert (result.n_photos, result.n_items, result.n_faces) == (5, 5, 5)
    assert _rows(pg, 'SELECT photo_key FROM photos WHERE project_id = %s', (project,)) == [(kept,)]
    assert _rows(pg, 'SELECT count(*) FROM items WHERE project_id = %s', (project,)) == [(1,)]
    assert _rows(pg, 'SELECT count(*) FROM faces WHERE project_id = %s', (project,)) == [(1,)]
    jobs = _rows(
        pg,
        'SELECT state, photo_keys, entity_key, counts, pending_files FROM erasure_jobs WHERE job_id = %s',
        (job,),
    )
    assert len(jobs) == 1
    state, photo_keys, entity_key, counts, pending = jobs[0]
    assert (state, photo_keys, entity_key) == ('done', None, None)
    assert (counts['photos'], counts['items'], counts['faces']) == (5, 5, 5)
    assert sum(e.startswith('derived:') for e in pending) == 5
    assert 'upload:source/project_state/x/uploads/a.jpg' not in pending  # another project's folder
    purges = _rows(pg, "SELECT counts FROM privacy_purges WHERE kind = 'photos'", ())
    assert [p[0]['photos'] for p in purges] == [5]
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(TIMELINE_NOW, (project,)).fetchall() == timeline_of_rows(conn, project)
    assert keys


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_an_explicit_set_erases_only_those_photos_and_keeps_the_others(pg: Any) -> None:
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'erase-keys')
    job = _job(pg, project)

    async def scenario() -> tuple[list[int], runner.ErasureResult]:
        keys = await library_photos(project, 3)
        result = await runner.erase_photos(
            job, project, runner.PhotoKeys(tuple(keys[:2])), reach_copies=False
        )
        return keys, result

    keys, result = asyncio.run(scenario())
    assert result.n_photos == 2
    assert _rows(pg, 'SELECT photo_key FROM photos WHERE project_id = %s', (project,)) == [
        (keys[2],)
    ]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_guard_of_one_projects_row_lets_nothing_of_another_project_go(pg: Any) -> None:
    import psycopg
    from _library_gf_seed import library_photos, library_project
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError

    from src.db.repos import erasure as repo
    from src.db.session import async_session_factory, deployment_tx

    async def _delete_claims(row: uuid.UUID, project: uuid.UUID) -> None:
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            await repo.set_guard(session, row)
            await session.execute(text('DELETE FROM claims WHERE project_id = :p'), {'p': project})

    a, b = library_project(pg, 'guard-a'), library_project(pg, 'guard-b')
    job = _job(pg, a)

    async def scenario() -> None:
        (photo_a,) = await library_photos(a, 1)
        (photo_b,) = await library_photos(b, 1)
        for project, key in ((a, photo_a), (b, photo_b)):
            await _trash(project, [key])
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            row_a = await repo.open_job(session, job, a, 'photo')
            row_b = await repo.open_job(session, job, b, 'photo')
        await _delete_claims(row_a.id, a)
        with pytest.raises(IntegrityError, match='claims_append_only'):
            await _delete_claims(row_a.id, b)
        await _delete_claims(row_b.id, b)

    asyncio.run(scenario())
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        n = conn.execute(
            'SELECT count(*) FROM claims WHERE project_id = ANY(%s)', ([a, b],)
        ).fetchone()
    assert n == (0,)
