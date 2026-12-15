"""The erasure runner's GPS-track chunks and what it does with a video (lane L-V4, chapter 4; lane L-VI1b, chapter 14;
database tier).

A library holds videos (each a photo of the video kind: one with embedded tracks and a prepared-playback row,
one an upload copy) and GPX tracks, some in the trash. Emptying the trash through the runner leaves no row of
them in the five tables, keeps what was restored or trashed after the watermark, resumes a killed job with the
same counts, starts the library video cache job once, tombstones the original of a source-folder file (owner
ruling M13) and leaves the position a geotag gave a photo (owner ruling M14).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest

from src.db.repos import erasure as erasure_repo
from src.schemas.curation.library_metadata import GeotagRequest
from src.services.erasure import files, kept, media, runner
from src.services.library import media_trash


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'library'))
from _library_media_trash_seed import MediaWorld, add_track, media_world, sha, trash_photos


pytestmark = [pytest.mark.db]
TIMEOUT_S = 120


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> MediaWorld:
    return media_world(pg, 'emedia')


@pytest.fixture
def front(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """The Rust front: forgetting files."""
    client = MagicMock()
    client.forget_derived = AsyncMock(return_value=1)
    client.forget_originals = AsyncMock(return_value=1)
    monkeypatch.setattr(files, 'get_photo_path_client', lambda: client)
    store = MagicMock()
    monkeypatch.setattr(files, 'build_rooted_store', lambda _roots: store)
    monkeypatch.setattr(files, 'storage_root_paths', list)
    client.store = store
    return client


@pytest.fixture
def cache_job(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The start of the library video cache job: what the runner asked for."""
    started: list[Any] = []

    async def start(job_id: uuid.UUID) -> bool:
        started.append(job_id)
        return True

    monkeypatch.setattr(media, 'start_cache_reap', start)
    return started


def _job(world: MediaWorld) -> uuid.UUID:
    job = uuid.uuid4()
    world.rows(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test') "
        'RETURNING id',
        job,
        world.project,
    )
    return job


def _trash(world: MediaWorld, videos: Sequence[int] = (), tracks: Sequence[int] = ()) -> None:
    if videos:
        trash_photos(world.project, [world.photo_keys[i] for i in videos])

    async def go() -> None:
        from src.db.session import async_session_factory

        async with async_session_factory()() as session:
            await media_trash.move_tracks(
                session, world.project, [str(world.track_ids[i]) for i in tracks],
                trash=True, dry_run=False,
            )  # fmt: skip

    if tracks:
        asyncio.run(go())


def _erase(world: MediaWorld, job: uuid.UUID, watermark: dt.datetime | None = None) -> Any:
    subject = runner.TrashedBefore(watermark or dt.datetime.now(dt.UTC))

    async def go() -> Any:
        async with asyncio.timeout(TIMEOUT_S):
            return await runner.erase_photos(job, world.project, subject, reach_copies=True)

    return asyncio.run(go())


def _count(world: MediaWorld, table: str, where: str = 'true', *params: Any) -> int:
    return world.rows(f'SELECT count(*) FROM {table} WHERE {where}', *params)[0][0]


@pytest.mark.usefixtures('front', 'cache_job')
def test_an_erase_leaves_no_row_of_a_video_or_a_track_and_the_rest_stays(world: MediaWorld) -> None:
    _trash(world, videos=[0, 2], tracks=[0])
    result = _erase(world, _job(world))
    # video 0 carried two embedded tracks of 4 points; the GPX track 5: the dry run's counts
    assert (result.n_videos, result.n_tracks, result.n_track_points) == (2, 1, 13)
    left = world.rows(
        'SELECT video_key FROM library_videos WHERE project_id = %s ORDER BY video_key',
        world.project,
    )
    assert left == [(world.video_keys[1],)]
    assert (
        _count(world, 'photos', 'photo_key = ANY(%s)', [world.photo_keys[0], world.photo_keys[2]])
        == 0
    )
    assert world.rows(
        'SELECT track_key FROM media_tracks WHERE project_id = %s', world.project
    ) == [(world.track_keys[1],)]
    gone = [*world.embedded_track_keys, world.track_keys[0]]
    assert _count(world, 'media_track_points', 'track_key = ANY(%s)', gone) == 0
    assert _count(world, 'video_playables', 'photo_key = %s', world.photo_keys[0]) == 0
    assert _count(world, 'library_videos', 'project_id = %s', world.other_project) == 1
    assert _count(world, 'media_tracks', 'project_id = %s', world.other_project) == 1
    audit = world.rows("SELECT counts FROM privacy_purges WHERE kind = 'photos' ORDER BY at DESC")[
        0
    ][0]
    assert (audit['videos'], audit['tracks'], audit['track_points']) == (2, 1, 13)
    assert audit['photos'] == 2, 'a video is a photo row; `videos` counts the videos among them'


@pytest.mark.usefixtures('front')
def test_the_frames_faces_captions_and_highlight_of_a_video_go_with_its_photo(
    world: MediaWorld, cache_job: list[Any]
) -> None:
    key = world.photo_keys[0]
    ((frame,),) = world.rows(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 1.0, 0) '
        'RETURNING video_frame_key',
        world.project,
        key,
    )
    world.rows(
        'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
        "VALUES (%s, %s, 0, 5, 0.5, '{faces}', 'test')",
        world.project,
        key,
    )
    world.rows(
        'INSERT INTO video_captions (project_id, photo_key, source, label, vtt_key, cue_count) '
        "VALUES (%s, %s, 'sidecar', 'English', 'derived/video/x.vtt', 1)",
        world.project,
        key,
    )
    _trash(world, videos=[0])
    job = _job(world)
    _erase(world, job)
    assert frame
    for table in ('video_frames', 'video_highlights', 'video_captions', 'library_videos'):
        assert _count(world, table, 'photo_key = %s', key) == 0, table
    assert cache_job == [job], 'the prepared folder of an erased video is reaped'


def test_a_photo_only_erase_does_not_start_the_cache_job(
    world: MediaWorld, front: MagicMock, cache_job: list[Any]
) -> None:
    _trash(world, tracks=[0])
    _erase(world, _job(world))
    assert cache_job == []


def test_the_job_starts_the_library_video_cache_once_at_the_end(
    world: MediaWorld, front: MagicMock, cache_job: list[Any]
) -> None:
    _trash(world, videos=[0])
    job = _job(world)
    _erase(world, job)
    assert cache_job == [job]


def test_a_broker_that_is_down_leaves_the_reap_to_the_next_tick_and_does_not_fail_the_erase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.jobs.service import rejection

    async def down(*_a: Any, **_k: Any) -> bool:
        raise rejection(503, 'queue_unavailable', 'the job queue is unavailable; retry shortly')

    monkeypatch.setattr(media, 'start_job_or_busy', down)
    assert asyncio.run(media.start_cache_reap(uuid.uuid4())) is False


def test_the_cache_start_is_the_existing_job_with_the_erasure_key(
    world: MediaWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    async def start(project: Any, kind: str, key: str, *, params: dict[str, str]) -> bool:
        seen.update(project=project, kind=kind, key=key, params=params)
        return True

    monkeypatch.setattr(media, 'start_job_or_busy', start)
    job = uuid.uuid4()
    assert asyncio.run(media.start_cache_reap(job)) is True
    assert (seen['project'], seen['kind'], seen['key']) == (
        None,
        'library_video_cache',
        f'video_cache:erasure:{job}',
    )
    assert int(seen['params']['cap_bytes']) > 0


@pytest.mark.usefixtures('front', 'cache_job')
def test_a_video_restored_after_the_person_looked_is_kept_and_one_trashed_later_stays(
    world: MediaWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _trash(world, videos=[0, 1])
    real = erasure_repo.trashed_page

    async def restored_between(*args: Any, **kwargs: Any) -> Any:
        page = await real(*args, **kwargs)
        if page:
            world.rows(
                'UPDATE photo_state SET trashed_at = NULL WHERE photo_key = %s', world.photo_keys[0]
            )
        return page

    monkeypatch.setattr(runner.repo, 'trashed_page', restored_between)
    watermark = dt.datetime.now(dt.UTC)
    _trash(world, videos=[2])  # trashed after the watermark
    result = _erase(world, _job(world), watermark)
    assert result.n_videos == 1
    assert {
        r[0]
        for r in world.rows(
            'SELECT video_key FROM library_videos WHERE project_id = %s', world.project
        )
    } == {
        world.video_keys[0],
        world.video_keys[2],
    }


@pytest.mark.usefixtures('front', 'cache_job')
def test_a_killed_erase_resumes_and_ends_with_the_same_counts(
    world: MediaWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    _trash(world, videos=[0, 1], tracks=[0, 1])
    monkeypatch.setattr(runner, 'CHUNK', 1)
    real = runner._photo_chunk
    calls = 0

    async def killed(*args: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('worker killed')
        return await real(*args)

    job = _job(world)
    watermark = dt.datetime.now(dt.UTC)
    monkeypatch.setattr(runner, '_photo_chunk', killed)
    with pytest.raises(RuntimeError, match='killed'):
        _erase(world, job, watermark)
    assert _count(world, 'library_videos', 'project_id = %s', world.project) == 2, (
        'one chunk landed'
    )
    monkeypatch.setattr(runner, '_photo_chunk', real)
    result = _erase(world, job, watermark)
    assert _erase(world, job, watermark) == result
    assert (result.n_videos, result.n_tracks, result.n_track_points) == (2, 2, 19)
    assert _count(world, 'library_videos', 'project_id = %s', world.project) == 1


def test_a_source_folder_original_is_tombstoned_and_an_owned_upload_is_removed(
    world: MediaWorld, front: MagicMock, cache_job: list[Any]
) -> None:
    ((sha_a, size_a),) = world.rows(
        'SELECT content_sha256, size_bytes FROM photos WHERE photo_key = %s', world.photo_keys[0]
    )
    _trash(world, videos=[0, 2], tracks=[0, 1])
    _erase(world, _job(world))
    rows = world.rows(
        'SELECT content_sha256, size_bytes FROM erased_originals WHERE project_id = %s',
        world.project,
    )
    # the source video (with its size), and both GPX files (no size); the upload copy leaves none
    assert {bytes(r[0]): r[1] for r in rows} == {
        bytes(sha_a): size_a,
        sha('walk.gpx'): None,
        sha('run.gpx'): None,
    }
    front.store.delete_upload.assert_called_once_with(
        f'source/project_state/{world.slug}/uploads/c.mov', world.slug
    )
    assert (
        world.rows(
            'SELECT content_sha256 FROM erased_originals WHERE project_id = %s', world.other_project
        )
        == []
    )


def _geotagged(pg: Any, slug: str) -> tuple[Any, str, str]:
    from _metadata_world import Shot, world as photo_world

    from src.db.session import async_session_factory
    from src.services.library.metadata import geotag

    async def go() -> tuple[Any, str, str]:
        w = await photo_world(pg, slug, [Shot()])
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            _key, track_id = add_track(conn, w.project, 'gpx_file', 'm14.gpx', None, 400)
        with w.bound():
            async with async_session_factory()() as session:
                done = await geotag.run_geotag(session, w.project, str(track_id), GeotagRequest())
        assert done.op_id is not None
        return w, str(track_id), done.op_id

    return asyncio.run(go())


@pytest.mark.usefixtures('front', 'cache_job', 'bound_async_engine')
def test_a_photo_keeps_the_position_a_track_gave_it_and_the_geotag_still_undoes(pg: Any) -> None:
    from _metadata_world import state

    from src.db.session import async_session_factory
    from src.services.library import operations
    from src.services.library.metadata import geotag

    w, track_id, op_id = _geotagged(pg, 'm14')
    before = state(pg, w.keys[0])
    assert before['location_source'] == 'gpx'
    claims_before = _sql(pg, 'SELECT count(*) FROM claims WHERE project_id = %s', w.project)

    async def trash_and_erase() -> Any:
        async with async_session_factory()() as session:
            await media_trash.move_tracks(session, w.project, [track_id], trash=True, dry_run=False)
        job = uuid.uuid4()
        _sql(
            pg,
            'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by) '
            "VALUES (%s, %s, 'library_erasure', 'library', 'queued', interval '1 hour', 'test')",
            job,
            w.project,
        )
        return await runner.erase_photos(
            job, w.project, runner.TrashedBefore(dt.datetime.now(dt.UTC)), reach_copies=True
        )

    result = asyncio.run(trash_and_erase())
    assert result.n_tracks == 1
    assert _sql(pg, 'SELECT count(*) FROM media_tracks WHERE project_id = %s', w.project) == [(0,)]
    assert state(pg, w.keys[0]) == before, "the position is the photo's own"
    assert _sql(pg, 'SELECT count(*) FROM claims WHERE project_id = %s', w.project) == claims_before
    ((params,),) = _sql(pg, 'SELECT params FROM label_operations WHERE id = %s', uuid.UUID(op_id))
    assert isinstance(params['track_key'], int)

    from src.core.exceptions import RequestRejectedError

    async def again() -> None:
        with w.bound():
            async with async_session_factory()() as session:
                with pytest.raises(RequestRejectedError) as refused:
                    await geotag.run_geotag(session, w.project, track_id, GeotagRequest())
        assert refused.value.status_code == 404

    asyncio.run(again())
    with w.bound():
        asyncio.run(operations.undo_operation(w.project, op_id))
    assert state(pg, w.keys[0])['lat'] is None


def _sql(pg: Any, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


def test_the_kept_for_models_answer_is_empty_for_media() -> None:
    assert runner.job_result(
        runner.ErasureResult(
            2, 0, 0, 0, kept.kept_answer({}), n_videos=2, n_tracks=1, n_track_points=13
        )
    )['kept_for_models'] == {'n_photos': 0, 'projects': [], 'sentence': ''}
