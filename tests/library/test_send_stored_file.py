"""``send_stored_file`` for a bucket store and for a folder.

With a bucket nginx's mount is empty: a ``store/...`` file is named to the Rust front by key whether or not
the proxy sent ``X-Accel-Support``, and ``Range`` is left to the front. With a folder the ``X-Accel-Redirect``
answer (and the streamed file without the proxy header) is unchanged. A ``source/...`` key is never
a bucket object: it keeps both folder answers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from starlette.requests import Request

from src.routers.curation._accel_send import send_stored_file


if TYPE_CHECKING:
    from pathlib import Path

STORE_KEY = 'store/projects/7/derived/video/0b1c2d3e/remux-2/remux.mp4'
SOURCE_KEY = 'source/source_root/phone/IMG_0001.MOV'
ACCEL = [(b'x-accel-support', b'x-accel-redirect')]


def _request(*, accel: bool, range_: str | None = None) -> Request:
    headers = list(ACCEL) if accel else []
    if range_ is not None:
        headers.append((b'range', range_.encode()))
    return Request({'type': 'http', 'method': 'GET', 'headers': headers})


@pytest.fixture
def bucket(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')
    return tmp_path


@pytest.mark.usefixtures('bucket')
@pytest.mark.parametrize('accel', [True, False])
def test_with_a_bucket_a_store_file_is_named_to_the_front(accel: bool, tmp_path: Path) -> None:
    answer = send_stored_file(
        _request(accel=accel, range_='bytes=0-99'),
        STORE_KEY,
        tmp_path / 'never-read.mp4',
        media_type='video/mp4',
        headers={'Cache-Control': 'private, max-age=3600'},
        filename='IMG 1.mp4',
    )
    assert (answer.status_code, answer.body) == (200, b'')
    assert answer.headers['x-op-store-key'] == 'projects/7/derived/video/0b1c2d3e/remux-2/remux.mp4'
    assert 'x-accel-redirect' not in answer.headers
    assert answer.headers['content-type'] == 'video/mp4'
    assert answer.headers['cache-control'] == 'private, max-age=3600'
    assert answer.headers['content-disposition'] == "inline; filename*=utf-8''IMG%201.mp4"


@pytest.mark.usefixtures('bucket')
def test_with_a_bucket_the_path_may_be_absent() -> None:
    answer = send_stored_file(
        _request(accel=False), STORE_KEY, None, media_type='video/mp4', headers={}
    )
    assert answer.headers['x-op-store-key'].startswith('projects/7/')


def test_with_a_folder_nginx_serves_a_store_file(folder: Path) -> None:
    file = folder / 'remux.mp4'
    file.write_bytes(b'x' * 10)
    answer = send_stored_file(
        _request(accel=True), STORE_KEY, file, media_type='video/mp4', headers={}
    )
    assert (
        answer.headers['x-accel-redirect']
        == '/_op_store/projects/7/derived/video/0b1c2d3e/remux-2/remux.mp4'
    )
    assert 'x-op-store-key' not in answer.headers
    assert answer.body == b''


def test_with_a_folder_and_no_proxy_header_the_file_is_streamed(folder: Path) -> None:
    file = folder / 'remux.mp4'
    file.write_bytes(b'x' * 10)
    answer = send_stored_file(
        _request(accel=False), STORE_KEY, file, media_type='video/mp4', headers={}
    )
    assert 'x-op-store-key' not in answer.headers
    assert 'x-accel-redirect' not in answer.headers
    assert getattr(answer, 'path', None) == file


@pytest.mark.usefixtures('bucket')
def test_a_source_key_with_a_bucket_keeps_the_folder_answers(tmp_path: Path) -> None:
    file = tmp_path / 'IMG_0001.MOV'
    file.write_bytes(b'x')
    nginx = send_stored_file(
        _request(accel=True), SOURCE_KEY, file, media_type='video/quicktime', headers={}
    )
    assert nginx.headers['x-accel-redirect'] == '/_op_source/phone/IMG_0001.MOV'
    streamed = send_stored_file(
        _request(accel=False), SOURCE_KEY, file, media_type='video/quicktime', headers={}
    )
    assert getattr(streamed, 'path', None) == file
    assert 'x-op-store-key' not in streamed.headers
