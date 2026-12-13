"""The ExifTool client's one job in Python, the export's GPS strip, against the real ``exiftool``.

Every file is generated: Pillow writes a small JPEG and ``exiftool`` itself writes the tags into
it, so no photo is stored in the repository. The binary is the pinned release of
``docker/buildlib/exiftool.pin`` (the api image and CI install it with ``install_exiftool.sh``). The
capture read is the front's (``engine/crates/op_media/tests/exiftool_real.rs``).
"""

from __future__ import annotations

import json
import subprocess
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from src.clients.exiftool_client import ExifToolClient, ExifToolError


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def _jpeg(directory: Path, name: str, *tags: str) -> Path:
    path = directory / name
    Image.new('RGB', (64, 48), (200, 10, 10)).save(path)
    if tags:
        subprocess.run(
            ['exiftool', '-overwrite_original', '-q', *tags, str(path)], check=True, timeout=60
        )
    return path


def _tags(path: Path) -> dict[str, object]:
    out = subprocess.run(
        ['exiftool', '-json', '-G', '-n', str(path)],
        check=True,
        capture_output=True,
        timeout=60,
    ).stdout
    return json.loads(out)[0]


@pytest.fixture
def client() -> Iterator[ExifToolClient]:
    c = ExifToolClient()
    yield c
    c.close()


def test_strip_gps_writes_a_copy_without_any_gps_tag_and_keeps_the_rest(
    client: ExifToolClient, tmp_path: Path
) -> None:
    src = _jpeg(
        tmp_path,
        'gps.jpg',
        '-GPSLatitude=47.5',
        '-GPSLatitudeRef=N',
        '-GPSLongitude=8.25',
        '-GPSLongitudeRef=E',
        '-Make=Acme',
    )
    dest = tmp_path / 'out.jpg'
    client.strip_gps(src, dest)

    assert not [key for key in _tags(dest) if 'GPS' in key]
    assert _tags(dest)['EXIF:Make'] == 'Acme'
    assert [key for key in _tags(src) if 'GPS' in key], 'the source is left as it was'


def test_a_source_without_an_extension_is_stripped_too(
    client: ExifToolClient, tmp_path: Path
) -> None:
    """A kept original is ``originals/<xx>/<sha256>``, a file with no extension."""
    named = _jpeg(tmp_path, 'gps.jpg', '-GPSLatitude=47.5', '-GPSLatitudeRef=N', '-Make=Acme')
    src = named.rename(tmp_path / ('ab' + '0' * 62))
    dest = tmp_path / 'out.jpg'
    client.strip_gps(src, dest)

    assert not [key for key in _tags(dest) if 'GPS' in key]
    assert _tags(dest)['EXIF:Make'] == 'Acme'
    assert [key for key in _tags(src) if 'GPS' in key], 'the source is left as it was'


def test_one_process_serves_every_strip(client: ExifToolClient, tmp_path: Path) -> None:
    src = _jpeg(tmp_path, 'a.jpg', '-GPSLatitude=1', '-GPSLatitudeRef=N')
    client.strip_gps(src, tmp_path / 'one.jpg')
    process = client._process()
    client.strip_gps(src, tmp_path / 'two.jpg')
    assert client._process() is process


def test_a_strip_onto_an_existing_file_is_an_error_not_an_overwrite(
    client: ExifToolClient, tmp_path: Path
) -> None:
    src = _jpeg(tmp_path, 'a.jpg', '-Make=Acme')
    dest = _jpeg(tmp_path, 'b.jpg', '-Make=Other')
    with pytest.raises(ExifToolError):
        client.strip_gps(src, dest)
    assert _tags(dest)['EXIF:Make'] == 'Other'


def test_a_missing_binary_is_a_typed_outage(tmp_path: Path) -> None:
    c = ExifToolClient(executable='/nonexistent/exiftool')
    with pytest.raises(ExifToolError):
        c.strip_gps(_jpeg(tmp_path, 'a.jpg'), tmp_path / 'out.jpg')
