"""``scripts/curation/ingest_upload.py`` on the direct path: it signs, sends each file to the
store (one POST form, or one ``PUT`` per part) and finishes; against a server that does not serve
direct upload it keeps using ``/ingest/upload``.

The server and the store are one ``httpx.MockTransport``; no network is involved.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any

import httpx
import pytest

from scripts.curation import ingest_upload
from scripts.curation.ingest_upload import UploadConfig, UploadRunner, direct_upload_served


if TYPE_CHECKING:
    from pathlib import Path

API_BASE = 'http://x/curation/projects/default'
STORE = 'http://store.test'
UPLOAD_ID = '0123456789abcdef0123456789abcdef'
# The fake server signs a file above this many bytes as a multipart upload of 4-byte parts.
POST_LIMIT = 8
PART_SIZE = 4


@pytest.fixture(autouse=True)
def _person_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """The scripts under test send the person's key (`OP_API_KEY`); their fake APIs ignore it."""
    monkeypatch.setenv('OP_API_KEY', 'op_abcdefgh_' + 'c3' * 32)


class FakeServer:
    """The curation API and the bucket in one handler."""

    def __init__(self, *, direct: bool = True) -> None:
        self.direct = direct
        self.calls: list[str] = []
        self.posted: dict[int, bytes] = {}
        self.parts: dict[tuple[int, int], bytes] = {}
        self.finish_body: dict[str, Any] | None = None
        self.known: set[str] = set()
        self.rejected: list[dict[str, Any]] = []
        self.fail_part_once = False
        self.refuse_name: str | None = None
        # The file names in the order of the last sign request: the walker's order is not fixed.
        self.names: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(f'{request.method} {request.url.path}')
        if str(request.url).startswith(STORE):
            return self._store(request)
        path = request.url.path.removeprefix('/curation/projects/default')
        if path == '/ingest/config':
            return httpx.Response(200, json={'upload': {'direct': self.direct}})
        if path == '/ingest/path_lookup':
            asked = json.loads(request.content)['image_paths']
            return httpx.Response(
                200, json={'known_paths': {i: 'id' for i in asked if i in self.known}}
            )
        if path == '/uploads/direct':
            return self._sign(json.loads(request.content)['files'])
        if path == f'/uploads/direct/{UPLOAD_ID}/finish':
            return self._finish(json.loads(request.content))
        if path == '/ingest/upload':
            return httpx.Response(200, json={'status': 'success', 'summary': {'successful': 1}})
        raise AssertionError(f'unexpected request {request.method} {request.url}')

    def _sign(self, files: list[dict[str, Any]]) -> httpx.Response:
        signed: list[dict[str, Any]] = []
        self.names = [file['name'] for file in files]
        for index, file in enumerate(files):
            assert file['content_type'].startswith('image/'), file
            key = f'incoming/default/{UPLOAD_ID}/{index}.jpg'
            if file['size'] <= POST_LIMIT:
                post = {'url': f'{STORE}/post/{index}', 'fields': {'key': f'k{index}'}}
                signed.append({'index': index, 'key': key, 'post': post})
                continue
            count = -(-file['size'] // PART_SIZE)
            parts = [
                {'number': n, 'url': f'{STORE}/part/{index}/{n}?X-Amz-Signature=secret'}
                for n in range(1, count + 1)
            ]
            signed.append(
                {
                    'index': index,
                    'key': key,
                    'multipart_id': f'mp-{index}',
                    'part_size': PART_SIZE,
                    'parts': parts,
                }
            )
        return httpx.Response(
            200,
            json={'upload_id': UPLOAD_ID, 'expires_at': '2026-11-26T12:15:00Z', 'files': signed},
        )

    def _store(self, request: httpx.Request) -> httpx.Response:
        parts = request.url.path.strip('/').split('/')
        if parts[0] == 'post':
            index = int(parts[1])
            if self.names[index] == self.refuse_name:
                return httpx.Response(403)
            self.posted[index] = request.content
            return httpx.Response(204)
        index, number = int(parts[1]), int(parts[2])
        assert request.method == 'PUT'
        if self.fail_part_once:
            self.fail_part_once = False
            return httpx.Response(503)
        self.parts[(index, number)] = request.content
        return httpx.Response(200, headers={'ETag': f'"etag-{index}-{number}"'})

    def _finish(self, body: dict[str, Any]) -> httpx.Response:
        self.finish_body = body
        done = len(body['files']) - len(self.rejected)
        results = [{'status': 'success', 'image_path': f's3://b/{i}'} for i in range(done)]
        ingest = {'status': 'success', 'summary': {'successful': done}, 'results': results}
        return httpx.Response(200, json={'ingest': ingest, 'rejected': self.rejected})


def _files(root: Path, *sizes: int) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, size in enumerate(sizes):
        path = root / f'frame_{i}.jpg'
        path.write_bytes(bytes([65 + i]) * size)
        paths.append(path)
    return paths


def _run(server: FakeServer, paths: list[Path], **overrides: object) -> Any:
    cfg = UploadConfig(
        api_base=API_BASE,
        batch_size=8,
        reader_threads=2,
        submit_concurrency=1,
        queue_size=1,
        retry_backoff_s=0.0,
        **{'path_lookup': False, 'direct': True, **overrides},  # type: ignore[arg-type]
    )

    async def go() -> Any:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            return await UploadRunner(cfg, http).run(paths)

    return asyncio.run(go())


def test_the_served_flag_picks_the_direct_path() -> None:
    async def served(server: FakeServer) -> bool:
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            return await direct_upload_served(http, API_BASE)

    assert asyncio.run(served(FakeServer(direct=True))) is True
    assert asyncio.run(served(FakeServer(direct=False))) is False


def test_a_server_that_does_not_answer_the_upload_settings_is_an_error() -> None:
    async def served() -> bool:
        transport = httpx.MockTransport(lambda _request: httpx.Response(503))
        async with httpx.AsyncClient(transport=transport) as http:
            return await direct_upload_served(http, API_BASE)

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(served())


def test_a_small_and_a_large_file_go_straight_to_the_store_then_finish(tmp_path: Path) -> None:
    server = FakeServer()
    counts = _run(server, _files(tmp_path, 6, 10))
    assert counts.successful == 2
    assert counts.failed == 0
    small, large = server.names.index('frame_0.jpg'), server.names.index('frame_1.jpg')
    on_disk = tmp_path / 'frame_0.jpg', tmp_path / 'frame_1.jpg'
    posted = server.posted[small]
    assert b'AAAAAA' in posted
    # The store ignores any form field after the file.
    assert posted.index(b'name="key"') < posted.index(b'name="file"')
    assert [server.parts[(large, n)] for n in (1, 2, 3)] == [b'BBBB', b'BBBB', b'BB']
    assert server.finish_body is not None
    by_index = {f['index']: f for f in server.finish_body['files']}
    assert by_index == {
        small: {
            'index': small,
            'name': 'frame_0.jpg',
            'identifier': str(on_disk[0]),
            'multipart_id': None,
            'parts': None,
        },
        large: {
            'index': large,
            'name': 'frame_1.jpg',
            'identifier': str(on_disk[1]),
            'multipart_id': f'mp-{large}',
            'parts': [{'number': n, 'etag': f'"etag-{large}-{n}"'} for n in (1, 2, 3)],
        },
    }
    assert not any('/ingest/upload' in call for call in server.calls)


def test_the_finish_names_each_photo_as_the_other_path_would_and_sends_the_source(
    tmp_path: Path,
) -> None:
    server = FakeServer()
    root = tmp_path / 'archive'
    counts = _run(
        server,
        _files(root, 6, 7),
        path_map=(str(root), 'archive://'),
        source='archive_2024',
    )
    assert counts.successful == 2
    assert server.finish_body is not None
    assert server.finish_body['source'] == 'archive_2024'
    assert sorted(f['identifier'] for f in server.finish_body['files']) == [
        'archive://frame_0.jpg',
        'archive://frame_1.jpg',
    ]
    assert [f['name'] for f in server.finish_body['files']] == [
        server.names[f['index']] for f in server.finish_body['files']
    ]


def test_a_photo_the_library_already_names_is_skipped_before_it_is_read(tmp_path: Path) -> None:
    server = FakeServer()
    root = tmp_path / 'archive'
    server.known = {'archive://frame_0.jpg'}
    counts = _run(server, _files(root, 6, 7), path_map=(str(root), 'archive://'), path_lookup=True)
    assert counts.skipped_known == 1
    assert counts.successful == 1
    assert server.names == ['frame_1.jpg']
    assert any('/ingest/path_lookup' in call for call in server.calls)


@pytest.mark.parametrize(('force_rehash', 'lookups'), [(False, 1), (True, 0)])
def test_the_command_line_looks_photos_up_on_the_direct_path_unless_forced_to_rehash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force_rehash: bool, lookups: int
) -> None:
    server = FakeServer()
    server.known = {'archive://frame_0.jpg'}
    root = tmp_path / 'archive'
    _files(root, 6, 7)
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ingest_upload.httpx,
        'AsyncClient',
        lambda: real_client(transport=httpx.MockTransport(server)),
    )
    argv = [
        '--root',
        str(root),
        '--api-base',
        'http://x/curation',
        '--allow-insecure-http',
        '--path-map',
    ]
    argv += [f'{root}=archive://', '--source', 'archive_2024']
    argv += ['--force-rehash'] if force_rehash else []
    args = ingest_upload.build_parser().parse_args(argv)
    assert asyncio.run(ingest_upload._async_main(args)) == 0
    assert sum('/ingest/path_lookup' in call for call in server.calls) == lookups
    assert server.finish_body is not None
    assert server.finish_body['source'] == 'archive_2024'
    assert len(server.finish_body['files']) == 2 - lookups


def test_a_part_that_gets_a_5xx_is_sent_again(tmp_path: Path) -> None:
    server = FakeServer()
    server.fail_part_once = True
    counts = _run(server, _files(tmp_path, 10))
    assert counts.successful == 1
    assert [c for c in server.calls if c.startswith('PUT /part/0/1')] == ['PUT /part/0/1'] * 2


def test_a_refused_post_is_failed_and_not_finished(tmp_path: Path) -> None:
    server = FakeServer()
    server.refuse_name = 'frame_0.jpg'
    failed_log = tmp_path / 'failed.jsonl'
    counts = _run(server, _files(tmp_path / 'c', 6, 7), failed_log=failed_log)
    assert counts.failed == 1
    assert counts.successful == 1
    assert server.finish_body is not None
    assert [f['name'] for f in server.finish_body['files']] == ['frame_1.jpg']
    assert 'frame_0.jpg' in failed_log.read_text()


def test_a_file_the_finish_rejects_is_counted_failed(tmp_path: Path) -> None:
    server = FakeServer()
    server.rejected = [{'index': 0, 'name': 'frame_0.jpg', 'error': 'bad_type'}]
    failed_log = tmp_path / 'failed.jsonl'
    counts = _run(server, _files(tmp_path / 'c', 6), failed_log=failed_log)
    assert counts.failed == 1
    assert counts.successful == 0
    assert 'bad_type' in failed_log.read_text()


def test_no_signed_url_reaches_a_log_line(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpx logs every request URL at INFO, and a presigned URL is a credential."""
    httpx_logger = logging.getLogger('httpx')
    monkeypatch.setattr(httpx_logger, 'level', logging.INFO)
    server = FakeServer()
    server.fail_part_once = True
    server.refuse_name = 'frame_1.jpg'
    caplog.set_level('DEBUG')
    _run(server, _files(tmp_path, 10, 6))
    assert 'store part HTTP 503' in caplog.text, 'nothing was logged: the test checked nothing'
    assert 'store post rejected: HTTP 403' in caplog.text
    assert 'X-Amz-Signature' not in caplog.text


def test_the_old_route_is_used_when_direct_is_off(tmp_path: Path) -> None:
    server = FakeServer(direct=False)
    counts = _run(server, _files(tmp_path, 6), direct=False)
    assert counts.successful == 1
    assert any('/ingest/upload' in call for call in server.calls)
    assert not any('/uploads/direct' in call for call in server.calls)
