"""The file, remux and HLS routes with the store on a bucket (RFC 9110 section 14 ranges, RFC 8216 playlists).

The routes run on a bare app over the real services and an in-memory bucket; only the row lookups are
replaced. A ``store/...`` object has no path: the route checks it exists and answers an empty ``200``
that names it by key (``x-op-store-key``), and the Rust front sends it and honours one ``Range`` (the
header is left as the client sent it). A ``source/...`` file is still a path and is answered as on folders.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient
from fixtures.fake_bucket import rooted_bucket_store

from src.config.project_context import bind_project
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_video_reads as reads
from src.domain import video_keys
from src.domain.wire_ids import to_wire
from src.routers.curation import library_video_playback as playback_routes, library_videos
from src.services.library.video import files, prepared_files
from tests._fake_args import fake_arg


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fixtures.fake_bucket import FakeBucketClient

    from src.config.projects import ProjectRecord

PROJECT_KEY = 7
PLAYABLE_KEY = 3
IMAGE_ID = uuid.UUID(int=0x5EED)
ORIGINAL_KEY = 'store/projects/7/originals/ab/abcdef0123'
SEGMENT = b'0123456789'
RANGE = {'Range': 'bytes=2-5'}


@pytest.fixture
def world(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[FakeBucketClient, dict[str, Any]]:
    """A bucket with a ready remux, a segment and a playlist; ``state`` steers the row."""
    (tmp_path / 'source').mkdir()
    (tmp_path / 'source' / 'clip.mov').write_bytes(b'read in place')
    store, client = rooted_bucket_store(
        monkeypatch, tmp_path / 'scratch', {'photos': tmp_path / 'source'}
    )
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    state: dict[str, Any] = {
        'view': SimpleNamespace(state='ready', playable_key=PLAYABLE_KEY),
        'path': ORIGINAL_KEY,
        'source_state': 'present',
        'source_identifier': None,
    }
    folder = video_keys.playable_folder(PROJECT_KEY, IMAGE_ID, 'remux', PLAYABLE_KEY).removeprefix(
        'store/'
    )
    hls = video_keys.playable_folder(PROJECT_KEY, IMAGE_ID, 'transcode', PLAYABLE_KEY).removeprefix(
        'store/'
    )
    client.put(f'{folder}/remux.mp4', SEGMENT)
    client.put(f'{hls}/seg_00000.m4s', SEGMENT)
    client.put(f'{hls}/index.m3u8', b'#EXTM3U\n')
    client.put('projects/7/originals/ab/abcdef0123', SEGMENT)

    async def view(*_a: Any) -> Any:
        return state['view']

    async def video_by_image_id(*_a: Any) -> dict[str, Any]:
        return {
            'path': state['path'],
            'source_state': state['source_state'],
            'source_identifier': state['source_identifier'],
        }

    @asynccontextmanager
    async def session() -> AsyncIterator[None]:
        yield None

    @asynccontextmanager
    async def tx(*_a: Any) -> AsyncIterator[None]:
        yield

    for module in (prepared_files, files):
        monkeypatch.setattr(module, 'build_rooted_store', lambda _paths: store)
        monkeypatch.setattr(module, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(prepared_files, '_view', view)
    monkeypatch.setattr(prepared_files, 'current_project_key', lambda: PROJECT_KEY)
    monkeypatch.setattr(reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(playback_routes, 'async_session_factory', lambda: None)
    monkeypatch.setattr(playback_routes, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(library_videos, 'async_session_factory', lambda: session)
    monkeypatch.setattr(library_videos, 'project_tx', tx)
    monkeypatch.setattr(library_videos, 'current_project_id', uuid.uuid4)
    return client, state


@pytest.fixture
def client(world: Any, library_record: ProjectRecord) -> TestClient:
    async def bind() -> AsyncIterator[None]:
        with bind_project(library_record):
            yield

    app = FastAPI()
    app.add_exception_handler(RequestRejectedError, fake_arg(request_rejected_response))
    deps = [Depends(bind)]
    app.add_api_route(
        '/videos/{image_id}/file', library_videos.get_video_file_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/remux', playback_routes.get_video_remux_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/hls/index.m3u8',
        playback_routes.get_video_hls_playlist_route,
        dependencies=deps,
    )
    app.add_api_route(
        '/videos/{image_id}/hls/{name}', playback_routes.get_video_hls_file_route, dependencies=deps
    )
    return TestClient(app)


def url(tail: str) -> str:
    return f'/videos/{to_wire(IMAGE_ID)}/{tail}'


def key_of(mode: str, name: str) -> str:
    folder = video_keys.playable_folder(PROJECT_KEY, IMAGE_ID, mode, PLAYABLE_KEY)
    return f'{folder.removeprefix("store/")}/{name}'


def test_the_remux_is_named_to_the_front_and_a_range_is_left_to_it(client: TestClient) -> None:
    for headers in ({}, RANGE):
        got = client.get(url('remux'), headers=headers)
        assert (got.status_code, got.content) == (200, b'')
        assert got.headers['x-op-store-key'] == key_of('remux', 'remux.mp4')
        assert got.headers['content-type'] == 'video/mp4'
        assert got.headers['cache-control'] == 'private, max-age=3600'
        assert 'content-range' not in got.headers  # one range is the front's to answer


def test_a_segment_and_the_playlist_are_named_by_key_with_their_cache_headers(
    client: TestClient,
) -> None:
    segment = client.get(url('hls/seg_00000.m4s'))
    assert segment.headers['x-op-store-key'] == key_of('transcode', 'seg_00000.m4s')
    assert segment.headers['cache-control'] == 'private, max-age=3600'
    playlist = client.get(url('hls/index.m3u8'))
    assert (playlist.status_code, playlist.content) == (200, b'')
    assert playlist.headers['x-op-store-key'] == key_of('transcode', 'index.m3u8')
    assert playlist.headers['content-type'] == 'application/vnd.apple.mpegurl'
    assert playlist.headers['cache-control'] == 'no-cache'


def test_a_segment_of_a_living_job_that_is_not_in_the_bucket_yet_is_503_with_retry_after(
    client: TestClient, world: Any
) -> None:
    _, state = world
    state['view'] = SimpleNamespace(state='preparing', playable_key=PLAYABLE_KEY)
    soon = client.get(url('hls/seg_00009.m4s'))
    assert soon.status_code == 503
    assert soon.headers['retry-after']
    # the playlist is published with the first segment: before that it is a plain 404 the client re-asks
    world[0].objects.pop(key_of('transcode', 'index.m3u8'))
    assert client.get(url('hls/index.m3u8')).status_code == 404


def test_a_part_that_is_not_in_the_bucket_is_404_once_the_version_is_ready_or_dead(
    client: TestClient, world: Any
) -> None:
    bucket, state = world
    bucket.objects.pop(key_of('remux', 'remux.mp4'))
    got = client.get(url('remux'))
    assert (got.status_code, got.json()['detail']['error']) == (404, 'playable_not_ready')
    gone = client.get(url('hls/seg_00009.m4s'))
    assert (gone.status_code, gone.json()['detail']['error']) == (404, 'playable_not_ready')
    state['view'] = None
    assert client.get(url('remux')).status_code == 404


@pytest.mark.parametrize('name', ['ffmpeg.m3u8', 'seg_1.m4s', 'seg_00000.m4s.tmp', '..'])
def test_a_name_that_is_not_a_servable_hls_file_is_404_before_the_bucket_is_asked(
    client: TestClient, world: Any, name: str
) -> None:
    bucket, _ = world
    assert client.get(url(f'hls/{name}')).status_code == 404
    assert bucket.downloads == []


def test_the_original_in_the_bucket_is_named_by_key_with_the_name_it_is_saved_as(
    client: TestClient,
) -> None:
    got = client.get(url('file'), headers=RANGE)
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-op-store-key'] == 'projects/7/originals/ab/abcdef0123'
    assert got.headers['content-disposition'].startswith('inline; filename="abcdef0123"')
    assert got.headers['content-type'] == 'application/octet-stream'


def test_the_original_is_saved_under_the_name_it_was_uploaded_with(
    client: TestClient, world: Any
) -> None:
    _, state = world
    state['source_identifier'] = 'C:\\clips\\BeachDay.mov'
    got = client.get(url('file'), headers=RANGE)
    assert got.status_code == 200
    assert got.headers['content-disposition'].startswith('inline; filename="BeachDay.mov"')


def test_an_original_the_bucket_no_longer_holds_is_the_typed_source_missing_404(
    client: TestClient, world: Any
) -> None:
    bucket, _ = world
    bucket.objects.pop('projects/7/originals/ab/abcdef0123')
    got = client.get(url('file'))
    assert (got.status_code, got.json()['detail']['error']) == (404, 'source_missing')


def test_a_source_folder_original_is_streamed_with_its_range_as_on_folders(
    client: TestClient, world: Any
) -> None:
    _, state = world
    state['path'] = 'source/photos/clip.mov'
    got = client.get(url('file'), headers=RANGE)
    assert (got.status_code, got.content) == (206, b'ad i')
    assert got.headers['content-range'] == 'bytes 2-5/13'
    assert 'x-op-store-key' not in got.headers
