"""``export/source_fetch.py``: a publisher's file is kept only when it is the pinned file, and a stopped
transfer resumes. No network: ``_stream`` (the one function that touches it) is replaced."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import requests


if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

sf = importlib.import_module('source_fetch')

PAYLOAD = bytes(range(256)) * 40
URL = 'https://publisher.test/model.bin'


def _source(*urls: str, payload: bytes = PAYLOAD) -> object:
    return sf.SourceFile('model.bin', urls or (URL,), hashlib.sha256(payload).hexdigest())


class _Server:
    """A fake publisher: serves ``files`` by URL, honours ``Range`` unless ``ranges`` is false."""

    def __init__(self, files: dict[str, bytes], *, ranges: bool = True) -> None:
        self.files, self.ranges = files, ranges
        self.calls: list[tuple[str, int]] = []

    def __call__(self, url: str, start: int) -> tuple[int, Iterator[bytes]]:
        self.calls.append((url, start))
        if url not in self.files:
            raise requests.ConnectionError('Connection reset by peer')
        body = self.files[url]
        if start and self.ranges:
            return 206, iter([body[start:]])
        return 200, iter([body[:1000], body[1000:]])


def test_the_pinned_file_is_downloaded_and_kept(tmp_path: Path, monkeypatch) -> None:
    server = _Server({URL: PAYLOAD})
    monkeypatch.setattr(sf, '_stream', server)
    got = sf.fetch(_source(), tmp_path)
    assert got.read_bytes() == PAYLOAD
    assert [p.name for p in tmp_path.iterdir()] == ['model.bin']


def test_a_file_with_the_pinned_digest_is_not_fetched_again(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'model.bin').write_bytes(PAYLOAD)
    server = _Server({})
    monkeypatch.setattr(sf, '_stream', server)
    sf.fetch(_source(), tmp_path)
    assert server.calls == []


def test_a_file_that_is_not_the_pinned_one_is_refused_and_not_kept(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(sf, '_stream', _Server({URL: b'something else entirely'}))
    with pytest.raises(sf.SourceError, match='is not the pinned'):
        sf.fetch(_source(), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_stale_file_with_another_digest_is_replaced(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'model.bin').write_bytes(b'an older download')
    monkeypatch.setattr(sf, '_stream', _Server({URL: PAYLOAD}))
    assert sf.fetch(_source(), tmp_path).read_bytes() == PAYLOAD


def test_a_stopped_transfer_resumes_from_the_part_file(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / 'model.bin.part').write_bytes(PAYLOAD[:3000])
    server = _Server({URL: PAYLOAD})
    monkeypatch.setattr(sf, '_stream', server)
    assert sf.fetch(_source(), tmp_path).read_bytes() == PAYLOAD
    assert server.calls == [(URL, 3000)]


def test_a_server_that_ignores_the_range_sends_the_file_again_from_the_start(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / 'model.bin.part').write_bytes(PAYLOAD[:3000])
    monkeypatch.setattr(sf, '_stream', _Server({URL: PAYLOAD}, ranges=False))
    assert sf.fetch(_source(), tmp_path).read_bytes() == PAYLOAD


def test_the_next_mirror_is_tried_when_one_fails(tmp_path: Path, monkeypatch) -> None:
    mirror = 'https://mirror.test/model.bin'
    monkeypatch.setattr(sf, '_stream', _Server({mirror: PAYLOAD}))
    assert sf.fetch(_source(URL, mirror), tmp_path).read_bytes() == PAYLOAD


def test_every_failure_is_named_when_no_url_works(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(sf, '_stream', _Server({}))
    with pytest.raises(sf.SourceError, match=r'ConnectionError.*Connection reset'):
        sf.fetch(_source(), tmp_path)


def test_a_plain_http_url_is_refused_without_a_request(tmp_path: Path, monkeypatch) -> None:
    server = _Server({})
    monkeypatch.setattr(sf, '_stream', server)
    with pytest.raises(sf.SourceError, match='only https'):
        sf.fetch(_source('http://publisher.test/model.bin'), tmp_path)
    assert server.calls == []


def test_pins_that_name_different_files_are_refused() -> None:
    hub = importlib.import_module('hub_pins')
    one = hub.HubFilePin('a/b', 'f', 'c' * 40, '1' * 64)
    other = hub.HubFilePin('a/b', 'f', 'c' * 40, '2' * 64)
    with pytest.raises(ValueError, match='same file'):
        sf.SourceFile.from_pins('f', one, other)
