"""export/onnx_assets.py: one pinned file of the ONNX asset set, from a folder, a file:// URL or https."""

from __future__ import annotations

import hashlib
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest
import requests


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'export'))

assets = importlib.import_module('onnx_assets')

BODY = b'onnx bytes'
DIGEST = hashlib.sha256(BODY).hexdigest()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    src = tmp_path / 'assets'
    src.mkdir()
    (src / 'm.onnx').write_bytes(BODY)
    return src


def test_a_folder_source_is_copied_and_checked(folder: Path, tmp_path: Path) -> None:
    dest = assets.fetch('m.onnx', tmp_path / 'work' / 'm.onnx', DIGEST, source=str(folder))
    assert dest.read_bytes() == BODY
    assert not list((tmp_path / 'work').glob('*.part'))


def test_a_file_url_source_is_the_same_as_a_folder(folder: Path, tmp_path: Path) -> None:
    dest = assets.fetch('m.onnx', tmp_path / 'm.onnx', DIGEST, source=folder.as_uri())
    assert dest.read_bytes() == BODY


def test_the_environment_names_the_source_when_no_argument_does(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_ONNX_ASSET_SOURCE', str(folder))
    assert assets.fetch('m.onnx', tmp_path / 'm.onnx', DIGEST).read_bytes() == BODY


def test_a_file_that_is_not_the_pinned_digest_is_refused_and_not_kept(
    folder: Path, tmp_path: Path
) -> None:
    (folder / 'm.onnx').write_bytes(b'something else')
    dest = tmp_path / 'm.onnx'
    with pytest.raises(assets.AssetError, match='pinned') as err:
        assets.fetch('m.onnx', dest, DIGEST, source=str(folder))
    assert not isinstance(err.value, assets.AssetUnavailableError)  # a wrong file is a failure
    assert not dest.exists()
    assert not list(tmp_path.glob('*.part'))


def test_a_missing_asset_is_refused_by_name(folder: Path, tmp_path: Path) -> None:
    with pytest.raises(assets.AssetUnavailableError, match=r'other\.onnx'):
        assets.fetch('other.onnx', tmp_path / 'o.onnx', DIGEST, source=str(folder))


@pytest.mark.parametrize(
    'base', ['http://example.invalid/r', 'ftp://example.invalid/r', 's3://b/r']
)
def test_only_a_folder_file_or_https_source_is_allowed(base: str, tmp_path: Path) -> None:
    with pytest.raises(assets.AssetError, match='https'):
        assets.fetch('m.onnx', tmp_path / 'm.onnx', DIGEST, source=base)


def test_a_file_already_at_the_pinned_digest_is_kept_without_a_source(tmp_path: Path) -> None:
    dest = tmp_path / 'm.onnx'
    dest.write_bytes(BODY)
    assert assets.fetch('m.onnx', dest, DIGEST, source='/does/not/exist') == dest


class _Response:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, size: int) -> list[bytes]:
        return [self._body]


def test_an_https_source_is_downloaded_with_a_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_get(url: str, **kwargs: Any) -> _Response:
        seen.update(url=url, **kwargs)
        return _Response(BODY)

    monkeypatch.setattr(requests, 'get', fake_get)
    dest = assets.fetch('m.onnx', tmp_path / 'm.onnx', DIGEST, source='https://example.invalid/r/')
    assert dest.read_bytes() == BODY
    assert seen['url'] == 'https://example.invalid/r/m.onnx'
    assert seen['timeout'] == assets.DOWNLOAD_TIMEOUT_S


def test_a_download_failure_names_the_local_folder_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_get(url: str, **kwargs: Any) -> _Response:
        raise requests.ConnectionError('no route')

    monkeypatch.setattr(requests, 'get', fake_get)
    with pytest.raises(assets.AssetUnavailableError, match='OP_ONNX_ASSET_SOURCE'):
        assets.fetch('m.onnx', tmp_path / 'm.onnx', DIGEST, source='https://example.invalid/r')


def test_the_default_source_is_the_release_of_this_version() -> None:
    version = (ROOT / 'VERSION').read_text().strip()
    assert assets.release_url() == (
        f'https://github.com/davidamacey/OpenProcessor/releases/download/v{version}'
    )
