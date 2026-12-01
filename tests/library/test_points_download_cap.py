"""A byte cap on the download of the places-of-interest files (lane L-PL, stage-3 audit F7): a body larger than
its manifest declares is refused before the checksum is computed, never retried, and leaves no partial file.
The notice file's checksum is required like the data file's. Offline: the network is replaced."""

from __future__ import annotations

import gzip
import io
import json
from typing import TYPE_CHECKING, Any

import pytest
from library.test_points_of_interest import HEADER, ROWS, manifest

from src.domain import points_of_interest as poi
from src.services.library import points_fetch
from src.utils import http_download as common
from src.utils.http_download import DownloadTooLargeError, FetchError


if TYPE_CHECKING:
    from pathlib import Path


class _Response:
    def __init__(self, body: bytes, headers: dict[str, str]) -> None:
        self._body = io.BytesIO(body)
        self.headers = headers
        self.read_bytes = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._body.read(n)
        self.read_bytes += len(chunk)
        return chunk

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_a: object) -> None:
        return None


class _Served(list[_Response]):
    """The responses opened so far; ``make`` sets what the next ``urlopen`` serves."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        self._monkeypatch = monkeypatch

    def make(self, body: bytes, headers: dict[str, str]) -> None:
        def urlopen(*_a: Any, **_k: Any) -> _Response:
            self.append(_Response(body, headers))
            return self[-1]

        self._monkeypatch.setattr(common.urllib.request, 'urlopen', urlopen)


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> _Served:
    monkeypatch.setattr(common.time, 'sleep', lambda _s: None)
    return _Served(monkeypatch)


def test_a_declared_length_above_the_cap_is_refused_before_a_byte_is_read(
    served: _Served, tmp_path: Path
) -> None:
    served.make(b'x' * 100, {'Content-Length': '100'})
    with pytest.raises(DownloadTooLargeError, match='more than 50 bytes'):
        common.download('https://example.org/f', tmp_path / 'f', max_bytes=50)
    assert [r.read_bytes for r in served] == [0]  # one attempt: a too-large body is not retried
    assert not (tmp_path / 'f').exists()
    assert not list(tmp_path.iterdir())


def test_a_body_that_outgrows_the_cap_without_saying_so_is_stopped_and_removed(
    served: _Served, tmp_path: Path
) -> None:
    served.make(b'x' * (3 << 20), {})  # no Content-Length: the stream is counted
    with pytest.raises(DownloadTooLargeError):
        common.download('https://example.org/f', tmp_path / 'f', max_bytes=1 << 20)
    assert len(served) == 1
    assert served[0].read_bytes <= (1 << 20) + (1 << 20)  # stopped within one chunk of the cap
    assert not list(tmp_path.iterdir())


def test_a_body_within_the_cap_is_kept(served: _Served, tmp_path: Path) -> None:
    served.make(b'hello', {'Content-Length': '5'})
    assert (
        common.download('https://example.org/f', tmp_path / 'f', max_bytes=5).read_bytes()
        == b'hello'
    )


def test_no_cap_is_the_old_behaviour(served: _Served, tmp_path: Path) -> None:
    served.make(b'x' * 5000, {})
    assert common.download('https://example.org/f', tmp_path / 'f').stat().st_size == 5000


# --- the fetch passes the caps ----------------------------------------------------------------------------


class _Asked:
    """A stand-in for ``download`` that records the cap each file was asked with."""

    def __init__(self, data: bytes, **over: Any) -> None:
        self.files = {
            'points-2026-11-18.manifest.json': json.dumps(manifest(data, **over)).encode(),
            'points-2026-11-18.0.csv.gz': data,
            'NOTICE.txt': b'notice',
        }
        self.caps: dict[str, int | None] = {}

    def __call__(self, url: str, dest: Path, **kw: Any) -> Path:
        name = url.rsplit('/', 1)[1].replace('2026-11-18.0.manifest', '2026-11-18.manifest')
        self.caps[url.rsplit('/', 1)[1]] = kw.get('max_bytes')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(self.files[name])
        return dest


def _fetch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, asked: _Asked) -> None:
    monkeypatch.setattr(points_fetch, 'download', asked)
    monkeypatch.setattr(points_fetch, 'MIN_DATA_BYTES', 10)
    points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])


def _with_sizes(data: bytes, data_bytes: int, notice_bytes: int = 6) -> dict[str, Any]:
    body = manifest(data)
    files = {k: dict(v) for k, v in body['files'].items()}
    files['points-2026-11-18.0.csv.gz']['bytes'] = data_bytes
    files['NOTICE.txt']['bytes'] = notice_bytes
    return {'files': files}


def test_the_manifest_is_capped_at_a_mebibyte_and_each_file_at_its_declared_size_plus_a_margin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = gzip.compress((HEADER + ROWS).encode() * 40)
    asked = _Asked(data, **_with_sizes(data, len(data)))
    _fetch(monkeypatch, tmp_path, asked)
    assert (
        asked.caps['points-2026-11-18.0.manifest.json']
        == points_fetch.MANIFEST_MAX_BYTES
        == 1 << 20
    )
    declared = len(data)
    assert asked.caps['points-2026-11-18.0.csv.gz'] == declared + max(1 << 20, declared // 20)
    assert asked.caps['NOTICE.txt'] == 6 + max(1 << 20, 6 // 20)


def test_a_file_whose_size_the_manifest_does_not_declare_gets_the_fixed_bound(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = gzip.compress((HEADER + ROWS).encode() * 40)
    asked = _Asked(data)
    _fetch(monkeypatch, tmp_path, asked)
    assert asked.caps['points-2026-11-18.0.csv.gz'] == poi.MAX_DOWNLOAD_BYTES
    assert asked.caps['NOTICE.txt'] == points_fetch.NOTICE_MAX_BYTES


def test_a_download_that_outgrows_its_cap_is_a_served_refusal_not_a_checksum_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = gzip.compress((HEADER + ROWS).encode() * 40)
    asked = _Asked(data)

    def too_big(url: str, dest: Path, **kw: Any) -> Path:
        if url.endswith('.csv.gz'):
            raise DownloadTooLargeError(f'{url}: more than {kw["max_bytes"]} bytes')
        return asked(url, dest, **kw)

    monkeypatch.setattr(points_fetch, 'download', too_big)
    with pytest.raises(FetchError) as raised:
        points_fetch.main(['--out', str(tmp_path / 'p'), '--base-url', 'https://example.org/p/'])
    assert str(raised.value) == poi.DOWNLOAD_TOO_LARGE.format(name='points-2026-11-18.0.csv.gz')


def test_a_manifest_without_the_notice_checksum_is_refused() -> None:
    data = gzip.compress(b'x' * 50)
    body = manifest(data)
    body['files']['NOTICE.txt'] = {}
    with pytest.raises(poi.PointsDataError, match='SHA-256'):
        poi.parse_manifest(body)
