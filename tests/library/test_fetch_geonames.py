"""``scripts/library/fetch_geonames.py``: the six files it asks for and the sizes it refuses below.

The download is replaced (no network); the manifest the loader reads is what is under test.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from scripts.datasets._common import FetchError
from scripts.library import fetch_geonames


if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    asked: list[str] = []

    def download(url: str, dest: Path, **_kw: object) -> Path:
        asked.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'x' * fetch_geonames.MIN_BYTES[dest.name])
        return dest

    monkeypatch.setattr(fetch_geonames, 'download', download)
    return asked


def test_the_towns_the_region_names_the_countries_and_their_outlines_are_fetched(
    downloads: list[str], tmp_path: Path
) -> None:
    out = tmp_path / 'geonames'
    assert fetch_geonames.main(['--out', str(out)]) == 0
    assert [u.rsplit('/', 1)[1] for u in downloads] == [
        'cities500.zip',
        'admin1CodesASCII.txt',
        'admin2Codes.txt',
        'countryInfo.txt',
        'shapes_all_low.zip',
        'alternateNamesV2.zip',
    ]
    manifest = json.loads((out / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['licence'] == 'CC-BY-4.0'
    assert set(manifest['files']) == {u.rsplit('/', 1)[1] for u in downloads}
    assert manifest['dataset_version'].startswith('geonames-')


def test_a_file_shorter_than_a_real_one_is_refused(
    downloads: list[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def short(url: str, dest: Path, **_kw: object) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b'x')
        return dest

    monkeypatch.setattr(fetch_geonames, 'download', short)
    with pytest.raises(FetchError, match='shorter than a real file'):
        fetch_geonames.main(['--out', str(tmp_path / 'geonames')])
