"""The ``scripts/curation/ingest_upload.py`` driver against an ``httpx.MockTransport`` that answers
the upload route and the path lookup (the Rust front serves the real route)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from scripts.curation.ingest_upload import (
    UploadConfig,
    UploadRunner,
    map_identifier,
    parse_path_map,
)
from src.services.curation.bulk_ingest.walk import iter_image_paths


API_BASE = 'http://x/curation'
IDENTIFIERS = re.compile(rb'name="image_paths"\r\n\r\n(.*?)\r\n--', re.DOTALL)


class FakeUploadServer:
    """Answers ``/ingest/path_lookup`` from the identifiers it has been sent, and the upload route
    with one success per photo; ``reject`` makes every upload answer that status."""

    def __init__(self, reject: int | None = None) -> None:
        self.stored: list[str] = []
        self.uploads = 0
        self.reject = reject

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/ingest/path_lookup'):
            asked = json.loads(request.content)['image_paths']
            return httpx.Response(
                200, json={'known_paths': {i: 'id' for i in asked if i in self.stored}}
            )
        self.uploads += 1
        if self.reject is not None:
            return httpx.Response(self.reject, json={'detail': 'nope'})
        found = IDENTIFIERS.search(request.content)
        assert found is not None
        identifiers = json.loads(found.group(1))
        self.stored.extend(identifiers)
        return httpx.Response(
            200,
            json={
                'status': 'success',
                'summary': {'successful': len(identifiers)},
                'results': [{'source_identifier': i, 'status': 'success'} for i in identifiers],
            },
        )


def _tree(root: Path, n: int) -> list[Path]:
    paths = []
    for i in range(n):
        p = root / f'sub{i % 2}' / f'frame_{i}.jpg'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(bytes([i]) * 64)
        paths.append(p)
    (root / 'notes.txt').write_text('not an image')
    return sorted(paths)


def _run(server: FakeUploadServer, paths: list[Path], **overrides: Any):
    cfg = UploadConfig(
        api_base=API_BASE,
        batch_size=2,
        reader_threads=3,
        submit_concurrency=2,
        queue_size=1,
        retry_backoff_s=0.0,
        **overrides,
    )

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as http:
            return await UploadRunner(cfg, http).run(paths)

    return asyncio.run(go())


def test_driver_uploads_tree_and_resumes(tmp_path: Path) -> None:
    root = tmp_path / 'corpus'
    expected = _tree(root, 5)
    walked = sorted(iter_image_paths(root))
    assert walked == expected  # the .txt is not picked up

    server = FakeUploadServer()
    progress = tmp_path / 'progress.json'
    counts = _run(server, walked, path_map=(str(root), 'corpus://'), progress_file=progress)
    assert counts.successful == 5
    assert counts.failed == 0
    assert sorted(server.stored) == sorted(f'corpus://{p.relative_to(root)}' for p in expected)
    snapshot = json.loads(progress.read_text())
    assert snapshot['final'] is True
    assert snapshot['counts']['successful'] == 5

    # Resume: identifiers already indexed are skipped before any read.
    uploads = server.uploads
    again = _run(server, walked, path_map=(str(root), 'corpus://'))
    assert again.skipped_known == 5
    assert again.uploaded == 0
    assert server.uploads == uploads


def test_driver_records_read_failures(tmp_path: Path) -> None:
    root = tmp_path / 'corpus'
    paths = _tree(root, 2)
    missing = root / 'gone.jpg'
    failed_log = tmp_path / 'failed.jsonl'
    counts = _run(FakeUploadServer(), [*paths, missing], failed_log=failed_log)
    assert counts.successful == 2
    assert counts.read_failed == 1
    rows = [json.loads(line) for line in failed_log.read_text().splitlines()]
    assert rows == [{'image_path': str(missing), 'error': rows[0]['error']}]


def test_driver_counts_server_rejections_as_failed(tmp_path: Path) -> None:
    """A 4xx is not retried and every image in the batch is counted failed."""
    server = FakeUploadServer(reject=422)
    counts = _run(server, _tree(tmp_path / 'c', 3))
    assert counts.failed == 3
    assert server.uploads == 2  # two batches, no retries


def test_driver_retries_transient_5xx(tmp_path: Path) -> None:
    attempts = {'n': 0}
    inner = FakeUploadServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith('/ingest/path_lookup'):
            attempts['n'] += 1
            if attempts['n'] == 1:
                return httpx.Response(503)
        return inner(request)

    cfg = UploadConfig(api_base=API_BASE, retry_backoff_s=0.0)

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            return await UploadRunner(cfg, http).run(_tree(tmp_path / 'c', 1))

    counts = asyncio.run(go())
    assert attempts['n'] == 2
    assert counts.successful == 1
    assert counts.failed == 0


def test_path_map_rewrites_prefix_only() -> None:
    pm = parse_path_map('/media/usb0/archive=archive://')
    assert map_identifier(Path('/media/usb0/archive/a/b.jpg'), pm) == 'archive://a/b.jpg'
    assert map_identifier(Path('/media/usb0/archive2/x.jpg'), pm) == '/media/usb0/archive2/x.jpg'
    pm2 = parse_path_map('/data=/mnt/shared')
    assert map_identifier(Path('/data/x.jpg'), pm2) == '/mnt/shared/x.jpg'


def test_the_upload_client_takes_every_extension_the_folder_ingest_takes() -> None:
    """One list: a HEIC library uploads by default, as the folder ingest reads it."""
    from scripts.curation import ingest_upload
    from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS

    assert set(ingest_upload.DEFAULT_EXTENSIONS) == set(DEFAULT_EXTENSIONS)
    assert {'.heic', '.heif'} <= set(ingest_upload.DEFAULT_EXTENSIONS)


def _loading_server(refusals: int, sent: list[int]) -> Any:
    """The API while its models load: the first ``refusals`` uploads are answered 503 with ``Retry-After``."""
    inner = FakeUploadServer()

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith('/ingest/path_lookup'):
            sent.append(1)
            if len(sent) <= refusals:
                return httpx.Response(
                    503, headers={'Retry-After': '5'}, json={'code': 'engine_unavailable'}
                )
        return inner(request)

    return handler


@pytest.mark.parametrize(('card_full', 'sends'), [(False, 3), (True, 9)])
def test_the_driver_gives_up_on_a_model_that_does_not_load_and_waits_for_a_full_card(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    card_full: bool,
    sends: int,
) -> None:
    sent: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/ingest/path_lookup'):
            return httpx.Response(200, json={'known_paths': {}})
        sent.append(1)
        body = {
            'code': 'engine_unavailable',
            'detail': 'my_det says why',
            'load_failed': {'model': 'my_det', 'card_full': card_full},
        }
        return httpx.Response(503, headers={'Retry-After': '5'}, json=body)

    async def sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr('scripts.curation.ingest_upload.asyncio.sleep', sleep)
    with caplog.at_level('INFO', logger='ingest_upload'):
        counts = _run(cast('Any', handler), _tree(tmp_path / 'c', 1), busy_wait_s=200.0)

    assert (counts.successful, counts.failed) == (0, 1)
    assert len(sent) == sends
    assert 'my_det says why' in caplog.text


def test_the_driver_waits_out_loading_models_and_drops_no_photo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[int] = []
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr('scripts.curation.ingest_upload.asyncio.sleep', sleep)
    counts = _run(_loading_server(6, sent), _tree(tmp_path / 'c', 1))

    assert (counts.successful, counts.failed) == (1, 0)
    assert slept == [5, 10, 20, 40, 60, 60]


def test_the_driver_gives_up_when_the_models_never_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr('scripts.curation.ingest_upload.asyncio.sleep', sleep)
    counts = _run(_loading_server(10_000, []), _tree(tmp_path / 'c', 1), busy_wait_s=100.0)

    assert counts.failed == 1
    assert sum(slept) <= 100.0


def test_a_photo_the_engine_could_not_take_is_sent_again_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith('/ingest/path_lookup'):
            return httpx.Response(200, json={'known_paths': {}})
        found = IDENTIFIERS.search(request.content)
        assert found is not None
        idents = json.loads(found.group(1))
        sent.append(idents)
        rows = [{'status': 'success', 'source_identifier': i, 'image_path': i} for i in idents]
        if len(sent) == 1:
            rows[0] |= {'status': 'failed', 'error_kind': 'engine_unavailable'}
        failed = sum(r['status'] == 'failed' for r in rows)
        summary = {'successful': len(rows) - failed, 'failed': failed}
        return httpx.Response(200, json={'summary': summary, 'results': rows})

    async def sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr('scripts.curation.ingest_upload.asyncio.sleep', sleep)
    failed_log = tmp_path / 'failed.jsonl'
    counts = _run(cast('Any', handler), _tree(tmp_path / 'c', 2), failed_log=failed_log)

    assert sent[1] == sent[0][:1]
    assert (counts.successful, counts.failed) == (2, 0)
    assert not failed_log.exists() or not failed_log.read_text()
