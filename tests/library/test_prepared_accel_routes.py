"""The prepared-file routes behind Cropwright's nginx: ``remux``, the HLS playlist, ``init.mp4`` and segments answer an
empty ``X-Accel-Redirect`` when the proxy header is there, and stream as before when it is not.

The routes run on a bare app; the row lookups (``prepared_files``) are replaced by fakes, so no database is
needed. What is tested is the answer of the route for each ``PreparedFile`` the service can return.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config.project_context import bind_project
from src.core.error_handlers import request_rejected_response
from src.core.exceptions import RequestRejectedError
from src.routers.curation import library_video_playback as routes
from src.services.library.video.prepared_files import PreparedFile
from tests._fake_args import fake_arg


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

DATA = bytes(i % 251 for i in range(4_000))
IMAGE_ID = uuid.uuid4().hex
ACCEL = {'X-Accel-Support': 'x-accel-redirect'}
FOLDER = 'store/projects/7/derived/video/0b1c2d3e/transcode-3'
REMUX_KEY = 'store/projects/7/derived/video/0b1c2d3e/remux-2/remux.mp4'
PREVIEW_KEY = 'store/projects/7/derived/video/0b1c2d3e/preview-5/preview.mp4'
PLAYLIST = b'#EXTM3U\n#EXT-X-ENDLIST\n'


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """``served['answer']`` is what the fake service returns for the next request."""
    seg = tmp_path / 'seg_00001.m4s'
    seg.write_bytes(DATA)
    index = tmp_path / 'index.m3u8'
    index.write_bytes(PLAYLIST)
    state: dict[str, Any] = {'files': {'seg_00001.m4s': seg, 'index.m3u8': index}, 'answer': 'file'}

    def answer(name: str, key: str) -> PreparedFile | None:
        kind = state['answer']
        if kind == 'none':
            return None
        if kind == 'retry':
            return PreparedFile(None, retry=True)
        if kind == 'absent':
            return PreparedFile(None)
        return PreparedFile(state['files'][name], key)

    async def hls(_f: Any, _p: Any, _v: Any, name: str) -> PreparedFile | None:
        return answer(name, f'{FOLDER}/{name}')

    async def remux(*_a: Any) -> PreparedFile | None:
        state['files']['remux.mp4'] = seg
        return answer('remux.mp4', REMUX_KEY)

    monkeypatch.setattr(routes.prepared_files, 'hls_answer', hls)

    async def preview(*_a: Any) -> PreparedFile | None:
        state['files']['preview.mp4'] = seg
        return answer('preview.mp4', PREVIEW_KEY)

    monkeypatch.setattr(routes.prepared_files, 'remux_answer', remux)
    monkeypatch.setattr(routes.prepared_files, 'preview_answer', preview)
    monkeypatch.setattr(routes, 'async_session_factory', lambda: None)
    monkeypatch.setattr(routes, 'current_project_id', uuid.uuid4)
    return state


@pytest.fixture
def client(served: dict[str, Any], library_record: Any) -> TestClient:
    async def bind() -> AsyncIterator[None]:
        with bind_project(library_record):
            yield

    app = FastAPI()
    app.add_exception_handler(RequestRejectedError, fake_arg(request_rejected_response))
    deps = [Depends(bind)]
    app.add_api_route('/videos/{image_id}/remux', routes.get_video_remux_route, dependencies=deps)
    app.add_api_route(
        '/videos/{image_id}/preview', routes.get_video_preview_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/hls/index.m3u8', routes.get_video_hls_playlist_route, dependencies=deps
    )
    app.add_api_route(
        '/videos/{image_id}/hls/{name}', routes.get_video_hls_file_route, dependencies=deps
    )
    return TestClient(app)


def url(tail: str) -> str:
    return f'/videos/{IMAGE_ID}/{tail}'


def test_a_segment_redirects_with_the_private_cache_header(client: TestClient) -> None:
    got = client.get(url('hls/seg_00001.m4s'), headers=ACCEL)
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-accel-redirect'] == f'/_op_store/{FOLDER[6:]}/seg_00001.m4s'
    assert got.headers['content-type'] == 'video/mp4'
    assert got.headers['cache-control'] == 'private, max-age=3600'


def test_the_playlist_redirects_and_is_never_cached(client: TestClient) -> None:
    got = client.get(url('hls/index.m3u8'), headers=ACCEL)
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-accel-redirect'] == f'/_op_store/{FOLDER[6:]}/index.m3u8'
    assert got.headers['content-type'] == 'application/vnd.apple.mpegurl'
    assert got.headers['cache-control'] == 'no-cache'


def test_a_remux_redirects(client: TestClient) -> None:
    got = client.get(url('remux'), headers=ACCEL)
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-accel-redirect'] == f'/_op_store/{REMUX_KEY[6:]}'
    assert got.headers['content-type'] == 'video/mp4'


def test_a_preview_redirects_and_streams_as_an_mp4(client: TestClient) -> None:
    got = client.get(url('preview'), headers=ACCEL)
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-accel-redirect'] == f'/_op_store/{PREVIEW_KEY[6:]}'
    assert got.headers['content-type'] == 'video/mp4'
    plain = client.get(url('preview'), headers={'Range': 'bytes=0-99'})
    assert (plain.status_code, plain.headers['content-range']) == (206, 'bytes 0-99/4000')


def test_without_the_header_every_file_streams_as_before(client: TestClient) -> None:
    seg = client.get(url('hls/seg_00001.m4s'))
    assert (seg.status_code, seg.content) == (200, DATA)
    part = client.get(url('hls/seg_00001.m4s'), headers={'Range': 'bytes=0-99'})
    assert (part.status_code, part.headers['content-range']) == (206, 'bytes 0-99/4000')
    index = client.get(url('hls/index.m3u8'))
    assert (index.content, index.headers['cache-control']) == (PLAYLIST, 'no-cache')
    assert client.get(url('remux')).content == DATA
    for got in (seg, part, index):
        assert 'x-accel-redirect' not in got.headers


def test_the_refusals_come_before_the_redirect(client: TestClient, served: dict[str, Any]) -> None:
    served['answer'] = 'retry'
    soon = client.get(url('hls/seg_00009.m4s'), headers=ACCEL)
    assert soon.status_code == 503
    assert soon.headers['retry-after']
    served['answer'] = 'absent'
    gone = client.get(url('hls/seg_00009.m4s'), headers=ACCEL)
    assert (gone.status_code, gone.json()['detail']['error']) == (404, 'playable_not_ready')
    served['answer'] = 'none'
    assert client.get(url('remux'), headers=ACCEL).status_code == 404
    assert client.get(url('preview'), headers=ACCEL).status_code == 404
    for got in (soon, gone):
        assert 'x-accel-redirect' not in got.headers
