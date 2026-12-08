"""``GET {L}/videos/{image_id}/file``: byte ranges (RFC 9110 section 14), the root guard, the typed 404 and a
session that is closed before the body streams.

The route runs on a bare app over a real temporary file; the row read, the session and the rooted store
are replaced by fakes. The range answers are Starlette's ``FileResponse``: what is tested here is that the
route wires it, and that a request with several ranges is answered for its first.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from src.config.project_context import bind_project
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_video_reads as reads
from src.routers.curation import _accel_send, library_videos
from src.routers.curation._range_send import SingleRangeFileResponse, first_range_scope
from src.services.library.video import files
from src.services.library.video.files import VideoFile, find_video_file, media_type_of


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

SIZE = 4_000
DATA = bytes(i % 251 for i in range(SIZE))
IMAGE_ID = uuid.uuid4().hex


class _Sessions:
    """A session factory that counts the sessions it has open."""

    def __init__(self) -> None:
        self.live = 0

    def __call__(self) -> Any:
        return self

    async def __aenter__(self) -> object:
        self.live += 1
        return SimpleNamespace()

    async def __aexit__(self, *_a: object) -> None:
        self.live -= 1


@pytest.fixture
def sessions(monkeypatch: pytest.MonkeyPatch) -> _Sessions:
    live = _Sessions()

    @asynccontextmanager
    async def tx(*_a: Any) -> AsyncIterator[None]:
        yield

    class Guarded(SingleRangeFileResponse):
        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            assert live.live == 0, 'a database session is open while the file streams'
            await super().__call__(scope, receive, send)

    monkeypatch.setattr(library_videos, 'async_session_factory', live)
    monkeypatch.setattr(library_videos, 'project_tx', tx)
    monkeypatch.setattr(library_videos, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(_accel_send, 'SingleRangeFileResponse', Guarded)
    return live


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """The file the fake row names: ``served['present']`` and ``served['found']`` steer the row."""
    movie = tmp_path / 'IMG_0001.MOV'
    movie.write_bytes(DATA)
    state: dict[str, Any] = {
        'path': movie,
        'key': 'source/source_root/IMG_0001.MOV',
        'present': True,
        'found': True,
    }

    async def find(*_a: Any) -> VideoFile | None:
        if not state['found']:
            return None
        path = state['path']
        return VideoFile(path, state['key'], path.name, media_type_of(path.name), state['present'])

    monkeypatch.setattr(library_videos, 'find_video_file', find)
    return state


@pytest.fixture
def client(sessions: _Sessions, served: dict[str, Any], library_record: Any) -> TestClient:
    async def bind() -> AsyncIterator[None]:
        with bind_project(library_record):
            yield

    app = FastAPI()
    app.add_api_route(
        '/videos/{image_id}/file',
        library_videos.get_video_file_route,
        dependencies=[Depends(bind)],
    )
    return TestClient(app)


def test_a_plain_get_is_the_whole_file_and_says_it_takes_ranges(client: TestClient) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file')
    assert got.status_code == 200
    assert got.content == DATA
    assert got.headers['accept-ranges'] == 'bytes'
    assert got.headers['content-disposition'] == 'inline; filename="IMG_0001.MOV"'
    assert got.headers['cache-control'] == 'private, max-age=3600'
    assert got.headers['content-type'] == 'video/mp4'


def test_a_range_answers_206_with_that_part(client: TestClient) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=0-99'})
    assert got.status_code == 206
    assert got.headers['content-range'] == f'bytes 0-99/{SIZE}'
    assert got.content == DATA[:100]
    assert len(got.content) == 100


def test_an_open_ended_and_a_suffix_range(client: TestClient) -> None:
    tail = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=3900-'})
    assert tail.status_code == 206
    assert tail.content == DATA[3900:]
    last = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=-50'})
    assert last.status_code == 206
    assert last.content == DATA[-50:]


def test_several_ranges_are_answered_for_the_first_only(client: TestClient) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=0-9,20-29'})
    assert got.status_code == 206
    assert got.headers['content-range'] == f'bytes 0-9/{SIZE}'
    assert got.content == DATA[:10]
    assert 'multipart' not in got.headers['content-type']


def test_a_range_past_the_end_is_416_with_the_size(client: TestClient) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': f'bytes={SIZE}-'})
    assert got.status_code == 416
    assert got.headers['content-range'] == f'bytes */{SIZE}'


def test_a_stale_if_range_gives_the_whole_file(client: TestClient) -> None:
    first = client.get(f'/videos/{IMAGE_ID}/file')
    fresh = client.get(
        f'/videos/{IMAGE_ID}/file',
        headers={'Range': 'bytes=0-9', 'If-Range': first.headers['etag']},
    )
    assert fresh.status_code == 206
    stale = client.get(
        f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=0-9', 'If-Range': '"stale"'}
    )
    assert stale.status_code == 200
    assert stale.content == DATA


def test_a_video_this_library_does_not_hold_is_404_not_403(
    client: TestClient, served: dict[str, Any]
) -> None:
    served['found'] = False
    got = client.get(f'/videos/{IMAGE_ID}/file')
    assert got.status_code == 404
    assert got.json()['detail']['error'] == 'not_found'
    assert client.get('/videos/not-a-uuid/file').status_code == 404


def test_a_gone_file_and_a_missing_source_state_are_the_typed_404(
    client: TestClient, served: dict[str, Any], tmp_path: Path
) -> None:
    served['present'] = False
    got = client.get(f'/videos/{IMAGE_ID}/file')
    assert got.status_code == 404
    assert got.json()['detail']['error'] == 'source_missing'
    served['present'] = True
    served['path'] = tmp_path / 'gone.MOV'
    again = client.get(f'/videos/{IMAGE_ID}/file')
    assert again.status_code == 404
    assert again.json()['detail']['error'] == 'source_missing'


def test_no_session_is_open_while_the_file_streams(client: TestClient, sessions: _Sessions) -> None:
    # the Guarded response of the fixture asserts it; a leak would be a 500 here
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={'Range': 'bytes=0-9'})
    assert got.status_code == 206
    assert sessions.live == 0


# --- behind Cropwright's nginx: the answer is a redirect, nginx sends the bytes ---------------------

ACCEL = {'X-Accel-Support': 'x-accel-redirect'}


def test_with_the_proxy_header_the_answer_is_empty_and_names_the_internal_path(
    client: TestClient, sessions: _Sessions
) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers=ACCEL)
    assert got.status_code == 200
    assert got.content == b''
    assert got.headers['x-accel-redirect'] == '/_op_source/IMG_0001.MOV'
    assert got.headers['content-type'] == 'video/mp4'
    assert got.headers['content-disposition'] == 'inline; filename="IMG_0001.MOV"'
    assert got.headers['cache-control'] == 'private, max-age=3600'
    assert sessions.live == 0


def test_the_range_is_left_to_nginx_not_read_by_the_route(client: TestClient) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={**ACCEL, 'Range': 'bytes=0-99'})
    assert (got.status_code, got.content) == (200, b'')
    assert got.headers['x-accel-redirect'] == '/_op_source/IMG_0001.MOV'


@pytest.mark.parametrize('value', ['', 'yes', 'X-ACCEL-REDIRECT', '1'])
def test_any_other_value_of_the_header_still_streams(client: TestClient, value: str) -> None:
    got = client.get(f'/videos/{IMAGE_ID}/file', headers={'X-Accel-Support': value})
    assert got.status_code == 200
    assert got.content == DATA
    assert 'x-accel-redirect' not in got.headers


def test_a_root_nginx_does_not_mount_streams_even_with_the_header(
    client: TestClient, served: dict[str, Any]
) -> None:
    served['key'] = 'source/phone/IMG_0001.MOV'
    got = client.get(f'/videos/{IMAGE_ID}/file', headers=ACCEL)
    assert got.content == DATA
    assert 'x-accel-redirect' not in got.headers


def test_the_checks_come_before_the_redirect(
    client: TestClient, served: dict[str, Any], tmp_path: Path
) -> None:
    served['found'] = False
    assert client.get(f'/videos/{IMAGE_ID}/file', headers=ACCEL).status_code == 404
    served['found'] = True
    served['present'] = False
    gone = client.get(f'/videos/{IMAGE_ID}/file', headers=ACCEL)
    assert (gone.status_code, gone.json()['detail']['error']) == (404, 'source_missing')
    served['present'] = True
    served['path'] = tmp_path / 'gone.MOV'
    again = client.get(f'/videos/{IMAGE_ID}/file', headers=ACCEL)
    assert (again.status_code, again.json()['detail']['error']) == (404, 'source_missing')
    assert 'x-accel-redirect' not in again.headers


# --- the row and its root ---------------------------------------------------------------------------


class _Store:
    def local_path_for(self, key: str) -> Path:
        if not key.startswith('source/'):
            msg = f'not under a configured root: {key}'
            raise ValueError(msg)
        return Path('/data') / key


@pytest.fixture
def row(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'path': 'source/phone/IMG_0001.MOV',
        'source_identifier': 'Phone/IMG_0001.MOV',
        'source_state': 'present',
    }

    async def video_by_image_id(*_a: Any) -> dict[str, Any] | None:
        return state or None

    monkeypatch.setattr(reads, 'video_by_image_id', video_by_image_id)
    monkeypatch.setattr(files, 'build_rooted_store', lambda _paths: _Store())
    monkeypatch.setattr(files, 'storage_root_paths', lambda: None)
    return state


@pytest.mark.asyncio
async def test_the_path_comes_from_the_rooted_store(row: dict[str, Any]) -> None:
    found = await find_video_file(None, uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
    assert found == VideoFile(
        Path('/data/source/phone/IMG_0001.MOV'),
        'source/phone/IMG_0001.MOV',
        'IMG_0001.MOV',
        'video/mp4',
        present=True,
    )
    row['source_state'] = 'missing'
    gone = await find_video_file(None, uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
    assert gone is not None
    assert not gone.present


@pytest.mark.asyncio
async def test_an_uploaded_video_is_sent_under_the_name_its_owner_gave_it(
    row: dict[str, Any],
) -> None:
    row['path'] = 'source/ab/cd/ab12cd34ef56.mp4'
    row['source_identifier'] = 'Holiday/Beach day.MP4'
    found = await find_video_file(None, uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
    assert found is not None
    assert (found.file_name, found.media_type) == ('Beach day.MP4', 'video/mp4')


@pytest.mark.asyncio
async def test_a_key_outside_the_configured_roots_is_refused(row: dict[str, Any]) -> None:
    row['path'] = '/etc/passwd'
    with pytest.raises(RequestRejectedError) as caught:
        await find_video_file(None, uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]
    assert caught.value.status_code == 404


@pytest.mark.parametrize(
    ('name', 'expected'),
    [
        ('a.mp4', 'video/mp4'),
        ('a.M4V', 'video/mp4'),
        ('a.mov', 'video/mp4'),
        ('a.3gp', 'video/3gpp'),
        ('a.bin', 'application/octet-stream'),
    ],
)
def test_content_type_by_extension(name: str, expected: str) -> None:
    assert media_type_of(name) == expected


def test_only_a_multi_range_header_is_changed() -> None:
    scope = {'type': 'http', 'headers': [(b'host', b'x'), (b'range', b'bytes=0-9, 20-29, 40-')]}
    assert first_range_scope(scope)['headers'] == [(b'host', b'x'), (b'range', b'bytes=0-9')]
    one = {'type': 'http', 'headers': [(b'range', b'bytes=5-')]}
    assert first_range_scope(one) is one
    none = {'type': 'http', 'headers': []}
    assert first_range_scope(none) is none
