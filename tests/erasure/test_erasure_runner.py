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
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.domain import storage_keys
from src.domain.sidecar_tags import sidecar_relative
from src.services.erasure import files, kept, runner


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
        f'outbound:{image.hex}',
        f'original:{original}',
        f'upload:{upload}',
        'sidecar:sidecars/project_state/cars/uploads/set/a.jpg.xmp',
        'sidecar:sidecars/photos/2024/c.jpg.xmp',
        f'upload:{combined}',
    ]


def test_a_raw_photo_names_the_picture_kept_under_its_content_and_no_other_photo_does() -> None:
    other = 'cd' * 32
    entries = files.chunk_entries(
        [],
        ['source/photos/IMG_1.CR2', 'source/photos/b.jpg', 'source/photos/c.TIF'],
        [],
        project_key=PROJECT_KEY,
        project_slug=SLUG,
        photo_sha256s=[SHA, other, other],
    )
    assert [e for e in entries if e.startswith('rawpreview:')] == [
        f'rawpreview:{SHA}',
        f'rawpreview:{other}',
    ]
    assert files.split_entries(entries, PROJECT_KEY).raw_previews == {
        f'rawpreview:{SHA}': f'raw_previews/ab/{SHA}.jpg',
        f'rawpreview:{other}': f'raw_previews/cd/{other}.jpg',
    }


def test_a_photo_with_no_recorded_content_names_no_picture() -> None:
    entries = files.chunk_entries(
        [],
        ['source/photos/IMG_1.CR2'],
        [],
        project_key=PROJECT_KEY,
        project_slug=SLUG,
        photo_sha256s=[None],
    )
    assert not [e for e in entries if e.startswith('rawpreview:')]


@pytest.mark.usefixtures('nothing_held')
@pytest.mark.asyncio
async def test_the_pictures_of_erased_raws_are_removed_by_path_and_the_entries_cleared(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=2)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    cleared: list[list[str]] = []

    async def clear(_project: Any, row: Any, done: Any, _removed: int) -> Any:
        cleared.append(sorted(done))
        return row

    monkeypatch.setattr(files, '_clear', clear)
    other = 'cd' * 32
    row = type('Row', (), {'pending_files': (f'rawpreview:{other}', f'rawpreview:{SHA}')})()
    project = type('Project', (), {'id': uuid.uuid4(), 'lock_key': PROJECT_KEY, 'slug': SLUG})()

    await files.remove_pending(project, row)

    client.forget_derived.assert_awaited_once_with(
        PROJECT_KEY, paths=[f'raw_previews/ab/{SHA}.jpg', f'raw_previews/cd/{other}.jpg']
    )
    assert cleared == [sorted([f'rawpreview:{SHA}', f'rawpreview:{other}'])]


class _FakeIncoming:
    """The bucket's ``incoming`` root in memory: project slug to the objects it holds. It answers
    only the one call the project step makes."""

    def __init__(self, calls: list[str], held: dict[str, list[str]]) -> None:
        self.calls = calls
        self.held = held
        self.fail_next = False

    def delete_project_incoming(self, slug: str) -> int:
        self.calls.append(f'incoming {slug}')
        if self.fail_next:
            self.fail_next = False
            raise OSError('the store is down')
        return len(self.held.pop(slug, []))


@pytest.fixture
def project_step(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], _FakeIncoming]:
    """The calls ``erase_project_files`` makes, in order, on a fake front and a fake bucket."""
    calls: list[str] = []

    async def remove_tree(project_key: int, slug: str) -> bool:
        calls.append(f'tree {project_key} {slug}')
        return True

    async def forget_originals(project_key: int, keys: object = None) -> int:
        calls.append(f'originals {project_key} {keys}')
        return 1

    async def forget_derived(project_key: int, *args: object, **kwargs: object) -> int:
        calls.append(f'derived {project_key} {args} {kwargs}')
        return 1

    client = SimpleNamespace(
        remove_tree=remove_tree, forget_originals=forget_originals, forget_derived=forget_derived
    )
    incoming = _FakeIncoming(
        calls, {SLUG: ['incoming/cars/0123/0.jpg'], 'vans': ['incoming/vans/4567/0.jpg']}
    )
    monkeypatch.setattr(runner, 'get_photo_path_client', lambda: client)
    monkeypatch.setattr(runner, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(runner, 'build_rooted_store', lambda _paths: incoming)
    return calls, incoming


@pytest.mark.asyncio
async def test_a_project_erase_sends_all_to_the_front_then_clears_only_its_own_incoming_folder(
    project_step: tuple[list[str], _FakeIncoming],
) -> None:
    calls, incoming = project_step
    await runner.erase_project_files(PROJECT_KEY, SLUG)
    assert calls == [
        f'tree {PROJECT_KEY} {SLUG}',
        f'originals {PROJECT_KEY} None',
        f'derived {PROJECT_KEY} () {{}}',
        f'incoming {SLUG}',
    ]
    assert incoming.held == {'vans': ['incoming/vans/4567/0.jpg']}


@pytest.mark.asyncio
async def test_a_project_erase_that_failed_at_the_bucket_repeats_every_call_when_resumed(
    project_step: tuple[list[str], _FakeIncoming],
) -> None:
    calls, incoming = project_step
    incoming.fail_next = True
    with pytest.raises(OSError, match='store is down'):
        await runner.erase_project_files(PROJECT_KEY, SLUG)
    assert incoming.held[SLUG], 'the failed step removed nothing'

    await runner.erase_project_files(PROJECT_KEY, SLUG)

    one_run = [
        f'tree {PROJECT_KEY} {SLUG}',
        f'originals {PROJECT_KEY} None',
        f'derived {PROJECT_KEY} () {{}}',
        f'incoming {SLUG}',
    ]
    assert calls == one_run + one_run
    assert SLUG not in incoming.held


def test_an_original_of_another_project_is_not_ours() -> None:
    assert (
        storage_keys.original_sha(f'store/projects/{PROJECT_KEY}/originals/ab/{SHA}', PROJECT_KEY)
        == SHA
    )
    assert storage_keys.original_sha(f'store/projects/8/originals/ab/{SHA}', PROJECT_KEY) is None
    assert storage_keys.original_sha('source/photos/a.jpg', PROJECT_KEY) is None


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
        {'subject': 'photo'},
        {'subject': 'photo', 'photo_keys': []},
        {'subject': 'photo', 'photo_keys': ['7']},
        {'subject': 'photo', 'photo_keys': [True]},
    ],
)
def test_the_job_refuses_parameters_it_cannot_act_on(
    params: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = type('Ctx', (), {'job_id': uuid.uuid4(), 'project_id': uuid.uuid4(), 'params': params})()

    async def no_project(_project_id: uuid.UUID) -> Any:
        return type('Row', (), {'kind': 'library'})()

    monkeypatch.setattr(runner, 'project_of', no_project)
    with pytest.raises(runner.ErasureParamsError):
        asyncio.run(runner.run(ctx))


def test_the_photo_subject_erases_the_named_photos_as_one_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctx = type(
        'Ctx',
        (),
        {
            'job_id': uuid.uuid4(),
            'project_id': uuid.uuid4(),
            'params': {'subject': 'photo', 'photo_keys': [7, 9]},
            'progress': AsyncMock(),
        },
    )()
    seen: dict[str, Any] = {}

    async def project(_project_id: uuid.UUID) -> Any:
        return type('Row', (), {'kind': 'library'})()

    async def erase(
        job_id: uuid.UUID,
        project_id: uuid.UUID,
        subject: Any,
        *,
        reach_copies: bool,
        progress: Any,
    ) -> Any:
        seen.update(subject=subject, reach_copies=reach_copies)
        return runner.ErasureResult(2, 3, 1, 4, kept.kept_answer({}))

    monkeypatch.setattr(runner, 'project_of', project)
    monkeypatch.setattr(runner, 'erase_photos', erase)
    out = asyncio.run(runner.run(ctx))
    assert seen == {'subject': runner.PhotoKeys((7, 9)), 'reach_copies': True}
    assert out['n_photos'] == 2


def test_the_job_result_is_the_trash_dialog_answer() -> None:
    result = runner.ErasureResult(3, 5, 2, 9, kept.kept_answer({}))
    assert runner.job_result(result) == {
        'n_photos': 3,
        'n_items': 5,
        'n_faces': 2,
        'n_videos': 0,
        'n_tracks': 0,
        'n_track_points': 0,
        'kept_for_models': {'n_photos': 0, 'projects': [], 'sentence': ''},
    }


# --- database --------------------------------------------------------------------------------------


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Rust front's forget calls, answering a count."""
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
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
@pytest.mark.parametrize('kill', ['chunk', 'files'])
def test_a_killed_trash_erase_resumes_and_ends_with_the_same_counts(
    pg: Any, monkeypatch: pytest.MonkeyPatch, front: MagicMock, kill: str
) -> None:
    from _library_gf_seed import TIMELINE_NOW, library_photos, library_project, timeline_of_rows

    project = library_project(pg, 'erase-trash')
    job = _job(pg, project)
    purges_before = _rows(pg, "SELECT count(*) FROM privacy_purges WHERE kind = 'photos'", ())
    monkeypatch.setattr(runner, 'CHUNK', 2)
    # killed in the second chunk, or between the first chunk's commit and its files
    target, step = (runner, '_photo_chunk') if kill == 'chunk' else (runner.files, 'remove_pending')
    real = getattr(target, step)
    calls = 0

    async def killed(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('worker killed')
        return await real(*args, **kwargs)

    sidecar_paths: list[str] = []

    async def scenario() -> tuple[list[int], int, runner.ErasureResult]:
        keys = await library_photos(project, 6)
        _seed_children(pg, project, keys)
        await _trash(project, keys[:5])
        # every erased photo sits under a source root, so each has a sidecar the front is told to forget
        stored = _rows(pg, 'SELECT storage_key FROM photos WHERE photo_key = ANY(%s)', (keys[:5],))
        sidecar_paths.extend(sidecar_relative(key) for (key,) in stored)
        watermark = dt.datetime.now(dt.UTC)
        subject = runner.TrashedBefore(watermark)
        monkeypatch.setattr(target, step, killed)
        with pytest.raises(RuntimeError, match='killed'):
            await runner.erase_photos(job, project, subject, reach_copies=True)
        monkeypatch.setattr(target, step, real)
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
    assert pending == []
    # five photos' derived files and each one's sidecar
    assert (result.n_files, counts['files']) == (10, 10)
    sent = [i for c in front.forget_derived.await_args_list if len(c.args) > 1 for i in c.args[1]]
    assert len(sent) == 5
    sidecars = [
        path
        for c in front.forget_derived.await_args_list
        if 'paths' in c.kwargs
        for path in c.kwargs['paths']
    ]
    assert sorted(set(sidecars)) == sorted(set(sidecar_paths))
    assert 'sidecars/project_state/x/uploads/a.jpg.xmp' in sidecars
    purges = _rows(pg, "SELECT counts FROM privacy_purges WHERE kind = 'photos' ORDER BY at", ())
    assert len(purges) == purges_before[0][0] + 1
    assert purges[-1][0] == {
        'photos': 5,
        'items': 5,
        'faces': 5,
        'files': 10,
        'videos': 0,
        'tracks': 0,
        'track_points': 0,
    }
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(TIMELINE_NOW, (project,)).fetchall() == timeline_of_rows(conn, project)
    assert keys


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.usefixtures('front')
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
def test_the_picture_of_an_erased_camera_raw_goes_with_it_and_a_jpeg_names_none(
    pg: Any, front: MagicMock
) -> None:
    """The photo's content hash, read in the chunk's one statement, names the picture the front kept
    for a RAW (``raw_previews/<xx>/<sha256>.jpg``); a photo that is no RAW candidate names none."""
    import psycopg
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'erase-raw')
    job = _job(pg, project)

    async def scenario() -> list[int]:
        keys = await library_photos(project, 2)
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            for key, name, sha in ((keys[0], 'a.CR2', SHA), (keys[1], 'b.jpg', 'cd' * 32)):
                conn.execute(
                    'UPDATE photos SET storage_key = %s, content_sha256 = decode(%s, %s) '
                    'WHERE photo_key = %s',
                    (f'source/photos/{name}', sha, 'hex', key),
                )
        await runner.erase_photos(job, project, runner.PhotoKeys(tuple(keys)), reach_copies=False)
        return keys

    asyncio.run(scenario())
    paths = [c.kwargs['paths'] for c in front.forget_derived.await_args_list if 'paths' in c.kwargs]
    assert [p for group in paths for p in group if p.startswith('raw_previews/')] == [
        f'raw_previews/ab/{SHA}.jpg'
    ]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.usefixtures('front')
def test_each_explicit_set_of_one_job_is_erased_and_audited_on_its_own(pg: Any) -> None:
    """An import undo erases page by page under its one job id: every explicit set is a pass of its
    own (its own row and counts-only audit row), and the answer sums the passes."""
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'erase-passes')
    job = _job(pg, project)
    purges_before = _rows(pg, "SELECT count(*) FROM privacy_purges WHERE kind = 'photos'", ())

    async def scenario() -> tuple[list[int], runner.ErasureResult, runner.ErasureResult]:
        keys = await library_photos(project, 4)
        first = await runner.erase_photos(
            job, project, runner.PhotoKeys(tuple(keys[:2])), reach_copies=False
        )
        second = await runner.erase_photos(
            job, project, runner.PhotoKeys((keys[2],)), reach_copies=False
        )
        return keys, first, second

    keys, first, second = asyncio.run(scenario())
    assert (first.n_photos, second.n_photos) == (2, 3)
    assert _rows(pg, 'SELECT photo_key FROM photos WHERE project_id = %s', (project,)) == [
        (keys[3],)
    ]
    rows = _rows(pg, 'SELECT state FROM erasure_jobs WHERE job_id = %s ORDER BY created_at', (job,))
    assert rows == [('done',), ('done',)]
    purges = _rows(pg, "SELECT counts FROM privacy_purges WHERE kind = 'photos' ORDER BY at", ())
    assert len(purges) == purges_before[0][0] + 2
    assert [p[0]['photos'] for p in purges[-2:]] == [2, 1]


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


def _ready_partition(pg: Any, project: uuid.UUID, items: list[int]) -> uuid.UUID:
    """A ready item partition with one cluster holding every item given."""
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((partition,),) = conn.execute(
            'INSERT INTO cluster_partitions (project_id, target, level, embedding_field, '
            'embedding_model, preprocess_id, method, method_version, params, pool_filter, '
            'input_digest, seed, backend, backend_detail, status, created_by) '
            "VALUES (%s, 'item', 'class', 'f', 'm', 'p', 'ivf', '1', '{}', '{}', 'd', 1, 'cpu', "
            "'{}', 'building', 'test') RETURNING id",
            (project,),
        ).fetchall()
        ((uid,),) = conn.execute(
            'INSERT INTO cluster_identities (project_id, target, level) '
            "VALUES (%s, 'item', 'class') RETURNING cluster_uid",
            (project,),
        ).fetchall()
        conn.execute(
            'INSERT INTO partition_clusters (partition_id, cluster_uid, project_id, display_no, '
            "transition, size) VALUES (%s, %s, %s, 1, 'new', %s)",
            (partition, uid, project, len(items)),
        )
        for key in items:
            conn.execute(
                'INSERT INTO cluster_memberships (partition_id, subject_key, cluster_uid) '
                'VALUES (%s, %s, %s)',
                (partition, key, uid),
            )
        conn.execute("UPDATE cluster_partitions SET status = 'ready' WHERE id = %s", (partition,))
    return partition


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.usefixtures('front')
def test_an_erase_removes_the_memberships_of_a_ready_partition_and_keeps_it_ready(
    pg: Any,
) -> None:
    """Revision 0019b: the erasure guard lets the chunk delete a ready partition's rows of its
    items; the partition stays ready with the other photo's membership."""
    from _library_gf_seed import library_photos, library_project

    project = library_project(pg, 'erase-ready')
    job = _job(pg, project)

    async def scenario() -> list[int]:
        keys = await library_photos(project, 2)
        _seed_children(pg, project, keys)
        return keys

    keys = asyncio.run(scenario())
    items = [
        r[0]
        for r in _rows(
            pg, 'SELECT item_key FROM items WHERE project_id = %s ORDER BY photo_key', (project,)
        )
    ]
    partition = _ready_partition(pg, project, items)

    async def erase() -> runner.ErasureResult:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(
                job, project, runner.PhotoKeys((keys[0],)), reach_copies=False
            )

    assert asyncio.run(erase()).n_items == 1
    left = 'SELECT subject_key FROM cluster_memberships WHERE partition_id = %s'
    assert _rows(pg, left, (partition,)) == [(items[1],)]
    status = 'SELECT status FROM cluster_partitions WHERE id = %s'
    assert _rows(pg, status, (partition,)) == [('ready',)]


# --- plate text (step 7) ------------------------------------------------------------------------


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None


@pytest.mark.parametrize('registered', [True, False])
def test_the_render_sweep_is_enqueued_only_when_its_kind_is_registered(
    registered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = AsyncMock()
    kinds = {runner.RENDER_SWEEP: object()} if registered else {}
    monkeypatch.setattr(runner, 'KINDS', kinds)
    monkeypatch.setattr(runner, 'start_job', start)
    monkeypatch.setattr(runner, 'async_session_factory', lambda: _Session)
    project, job = uuid.uuid4(), uuid.uuid4()

    asyncio.run(runner.sweep_renders(project, job))

    if registered:
        start.assert_awaited_once()
        call = start.await_args
        assert call is not None
        args, kwargs = call
        assert args[1:] == (runner.RENDER_SWEEP, project)
        assert kwargs['idempotency_key'] == f'library_erasure:{job}'
        assert kwargs['parent_job_id'] == job
    else:
        start.assert_not_awaited()


@pytest.mark.parametrize(
    ('status', 'code'), [(503, 'queue_unavailable'), (409, 'job_busy')], ids=['queue_down', 'busy']
)
def test_a_refused_render_sweep_start_does_not_fail_the_erase_and_is_logged(
    status: int, code: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from src.services.jobs.service import rejection

    start = AsyncMock(side_effect=rejection(status, code, 'refused'))
    monkeypatch.setattr(runner, 'KINDS', {runner.RENDER_SWEEP: object()})
    monkeypatch.setattr(runner, 'start_job', start)
    monkeypatch.setattr(runner, 'async_session_factory', lambda: _Session)
    job = uuid.uuid4()

    with caplog.at_level('WARNING', logger=runner.logger.name):
        asyncio.run(runner.sweep_renders(uuid.uuid4(), job))

    start.assert_awaited_once()
    assert f'render_sweep_deferred_to_tick job_id={job} status={status}' in caplog.text


def test_the_tick_starts_the_sweep_a_refused_erase_start_left_to_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The erase's own start (key ``library_erasure:<job>``) failed; the tick starts a job of the same
    kind under its slot key whenever a render with a file is left, so the sweep still runs."""
    from src.services.periodic import library_render as tick

    project = SimpleNamespace(
        id=uuid.uuid4(), slug='memories', record=SimpleNamespace(kind='library')
    )
    started: list[tuple[Any, str, str]] = []

    async def start(project_id: Any, kind: str, key: str, **_: Any) -> bool:
        started.append((project_id, kind, key))
        return True

    async def files_page(*_a: Any, **_k: Any) -> list[int]:
        return [1]

    async def for_each(_lock: int, body: Any, *, task: str) -> None:
        await body(project)

    class _Tx:
        def __init__(self, *_a: Any) -> None:
            pass

        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(tick, 'for_each_project', for_each)
    monkeypatch.setattr(tick, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(tick, 'project_tx', _Tx)
    monkeypatch.setattr(tick.renders, 'files_page', files_page)
    monkeypatch.setattr(tick, 'start_job_or_busy', start)

    asyncio.run(tick.tick(now=6000.0))

    assert started == [(project.id, runner.RENDER_SWEEP, 'library_render_sweep:memories:10')]


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_plate_text_purges_the_listed_tables_in_chunks_and_writes_counts_only(
    pg: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import psycopg
    from _library_gf_seed import library_project

    from src.services.erasure import catalogue

    project, neighbour = library_project(pg, 'idtext'), library_project(pg, 'idtext-n')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for owner, n in ((project, 3), (neighbour, 1)):
            for i in range(n):
                conn.execute(
                    'INSERT INTO smart_albums (project_id, title, kind, rule, rule_version, '
                    "revision) VALUES (%s, %s, 'smart_album', %s, 1, 1)",
                    (owner, f'plate {i}', json.dumps({'match': 'all', 'rules': []})),
                )
    # chapter 5 lists its own tables; a project-keyed table stands in for one here
    stand_in = catalogue.Entry('smart_albums', 'smart_album_key', 'explicit', 'projects')
    monkeypatch.setattr(catalogue, 'PLATE_TEXT_TABLES', (stand_in,))
    monkeypatch.setattr(runner, 'CHUNK', 2)
    job = _job(pg, project)

    async def scenario() -> runner.ErasureResult:
        async with asyncio.timeout(TIMEOUT_S):
            first = await runner.erase_plate_text(job, project)
            assert await runner.erase_plate_text(job, project) == first
        return first

    result = asyncio.run(scenario())

    assert result.n_photos == 0
    left = 'SELECT project_id FROM smart_albums WHERE project_id = ANY(%s)'
    assert _rows(pg, left, ([project, neighbour],)) == [(neighbour,)]
    ((counts,),) = _rows(
        pg,
        "SELECT counts FROM privacy_purges WHERE kind = 'plate_text' ORDER BY at DESC LIMIT 1",
        (),
    )
    # the steps after the tables are counted too: the video boxes and the alerts found by text (none here)
    assert counts == {'smart_albums': 3, 'video_still_boxes': 0, 'following_alerts': 0}
    jobs = 'SELECT subject_kind, state FROM erasure_jobs WHERE project_id = %s'
    assert _rows(pg, jobs, (project,)) == [('plate_text', 'done')]


def _seed_video_plate_text(pg: Any, project: uuid.UUID, photo: int) -> None:
    """A vehicle track with a plate: a region box with two readings and a folded text, an alert found by plate text, one
    found by look, and a known vehicle."""
    import psycopg
    from _storage_seed import analyser, scalar

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        det = analyser(conn, 'video_objects', 'erase.objects', '1')
        frame = scalar(
            conn,
            'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 1, 0) '
            'RETURNING video_frame_key',
            (project, photo),
        )
        parent = scalar(
            conn,
            'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
            "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
            "'{0.1,0.1,0.5,0.6}', 0.9) RETURNING still_box_key",
            (project, photo, frame, det),
        )
        plate = scalar(
            conn,
            'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
            'class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) VALUES (%s, %s, '
            "%s, 'region', 1, 1, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, %s, 'AB1234', 'AB1234', 'confident') "
            'RETURNING still_box_key',
            (project, photo, frame, det, parent),
        )
        for reader in ('ocr', 'line_reader'):
            conn.execute(
                'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, tier) '
                "VALUES (%s, %s, %s, %s, 'AB1234', 'confident')",
                (plate, reader, project, det),
            )
        conn.execute(
            'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
            "best_t_s, best_box, score, n_frames) VALUES (%s, %s, 1, 'car', 0, 5, 1, '{0.1,0.1,0.5,0.6}', 0.9, 3)",
            (project, photo),
        )
        for kind in ('text', 'look'):
            alert = scalar(
                conn,
                'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, '
                'n_sightings, n_episodes, n_places, n_turns, rule_digest) VALUES (%s, %s, now(), now(), 0, 0, 1, 1, '
                "1, 0, 'd') RETURNING alert_key",
                (project, kind),
            )
            if kind == 'look':
                conn.execute(
                    'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) '
                    'VALUES (%s, %s, 1, %s)',
                    (alert, photo, project),
                )
        conn.execute(
            'INSERT INTO following_known (project_id, text_fold) VALUES (%s, %s)',
            (project, 'KNOWN1'),
        )


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_plate_text_erasure_takes_video_plate_text_and_keeps_the_footage(pg: Any) -> None:
    from _library_gf_seed import library_photos, library_project

    project, neighbour = (
        library_project(pg, 'erase-vplates'),
        library_project(pg, 'erase-vplates-n'),
    )
    job = _job(pg, project)

    async def scenario() -> None:
        keys = await library_photos(project, 1)
        _seed_video_plate_text(pg, project, keys[0])
        _seed_video_plate_text(pg, neighbour, (await library_photos(neighbour, 1))[0])
        async with asyncio.timeout(TIMEOUT_S):
            first = await runner.erase_plate_text(job, project)
            assert await runner.erase_plate_text(job, project) == first

    asyncio.run(scenario())

    def held(owner: uuid.UUID) -> dict[str, int]:
        sql = {
            'readings': 'SELECT count(*) FROM still_box_texts WHERE project_id = %s',
            'region': "SELECT count(*) FROM video_still_boxes WHERE project_id = %s AND source = 'region'",
            'objects': "SELECT count(*) FROM video_still_boxes WHERE project_id = %s AND source = 'object'",
            'text_alerts': "SELECT count(*) FROM following_alerts WHERE project_id = %s AND identity_kind = 'text'",
            'look_alerts': "SELECT count(*) FROM following_alerts WHERE project_id = %s AND identity_kind = 'look'",
            'known': 'SELECT count(*) FROM following_known WHERE project_id = %s',
        }
        return {name: _rows(pg, q, (owner,))[0][0] for name, q in sql.items()}

    assert held(project) == {
        'readings': 0,
        'region': 0,
        'objects': 1,
        'text_alerts': 0,
        'look_alerts': 1,
        'known': 0,
    }
    assert held(neighbour) == {
        'readings': 2,
        'region': 1,
        'objects': 1,
        'text_alerts': 1,
        'look_alerts': 1,
        'known': 1,
    }
    ((counts,),) = _rows(
        pg,
        "SELECT counts FROM privacy_purges WHERE kind = 'plate_text' ORDER BY at DESC LIMIT 1",
        (),
    )
    assert counts == {
        'still_box_texts': 2,
        'following_known': 1,
        'video_still_boxes': 1,
        'following_alerts': 1,
    }


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.usefixtures('front')
def test_an_alert_left_with_no_member_goes_with_the_photo_that_held_its_track(pg: Any) -> None:
    """Both look alerts name a track; the erased photo held the track of the first only, so the first alert is left
    with no member and goes, and the second stays."""
    import psycopg
    from _library_gf_seed import library_photos, library_project
    from _storage_seed import scalar

    project = library_project(pg, 'erase-alerts')
    job = _job(pg, project)

    async def scenario() -> list[int]:
        keys = await library_photos(project, 2)
        alerts: list[int] = []
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            for key in keys:
                conn.execute(
                    'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
                    "best_t_s, best_box, score, n_frames) VALUES (%s, %s, 1, 'car', 0, 5, 1, '{0.1,0.1,0.5,0.6}', "
                    '0.9, 3)',
                    (project, key),
                )
                alert = scalar(
                    conn,
                    'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, '
                    'n_sightings, n_episodes, n_places, n_turns, rule_digest) VALUES (%s, %s, now(), now(), 0, 0, '
                    "1, 1, 1, 0, 'd') RETURNING alert_key",
                    (project, 'look'),
                )
                conn.execute(
                    'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) '
                    'VALUES (%s, %s, 1, %s)',
                    (alert, key, project),
                )
                alerts.append(alert)
        await runner.erase_photos(job, project, runner.PhotoKeys((keys[0],)), reach_copies=False)
        return alerts

    first, second = asyncio.run(scenario())
    left = _rows(pg, 'SELECT alert_key FROM following_alerts WHERE project_id = %s', (project,))
    assert left == [(second,)]
    assert first != second
