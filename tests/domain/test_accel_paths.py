"""``accel_paths.internal_uri``: the internal nginx path of a stored file, built from its storage key alone.

nginx serves ``/_op_store/`` and ``/_op_source/`` from read-only mounts (``frontend/nginx.conf``). The path is
the key's parts, each percent-encoded, so no byte of it comes from the request and none can leave the mount.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import unquote

import pytest

from src.domain import accel_paths


if TYPE_CHECKING:
    from pathlib import Path


VIDEO_DIR = 'store/projects/7/derived/video/0b1c2d3e/transcode-3'


def test_a_store_key_maps_under_the_store_prefix() -> None:
    assert (
        accel_paths.internal_uri(f'{VIDEO_DIR}/seg_00012.m4s')
        == '/_op_store/projects/7/derived/video/0b1c2d3e/transcode-3/seg_00012.m4s'
    )


def test_with_a_bucket_nginx_holds_no_store_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cropwright's store mount is empty when the store is a bucket: no internal path for a store key."""
    monkeypatch.setenv('OP_STORAGE_URL', 's3://photos')
    assert accel_paths.internal_uri(f'{VIDEO_DIR}/seg_00012.m4s') is None
    assert (
        accel_paths.internal_uri('source/source_root/phone/IMG_0001.MOV')
        == '/_op_source/phone/IMG_0001.MOV'
    )


def test_with_a_folder_the_store_key_still_maps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path}')
    assert accel_paths.internal_uri(f'{VIDEO_DIR}/seg_00012.m4s') == (
        '/_op_store/projects/7/derived/video/0b1c2d3e/transcode-3/seg_00012.m4s'
    )


def test_a_key_under_the_main_source_root_maps_under_the_source_prefix() -> None:
    assert (
        accel_paths.internal_uri('source/source_root/phone/IMG_0001.MOV')
        == '/_op_source/phone/IMG_0001.MOV'
    )


def test_every_part_is_percent_encoded_so_a_name_cannot_add_a_query_or_a_dot_segment() -> None:
    assert accel_paths.internal_uri('source/source_root/a b/c#d?e%2e%2e.mp4') == (
        '/_op_source/a%20b/c%23d%3Fe%252e%252e.mp4'
    )


@pytest.mark.parametrize(
    'key',
    [
        'source/photos/IMG_0001.MOV',  # a path alias is not mounted into nginx
        'source/project_state/slug/uploads/a.mp4',
        'projects/slug/file.mp4',
        'models/yolo/1/model.plan',
        'staging/a.jpg',
        'upgrade/a',
        'bakeoff_results/slug/job',
    ],
)
def test_a_root_nginx_does_not_mount_has_no_internal_path(key: str) -> None:
    assert accel_paths.internal_uri(key) is None


@pytest.mark.parametrize(
    'key',
    [
        'store/projects/../../etc/passwd',
        'source/source_root/../../etc/passwd',
        'source/source_root/a/./b',
        'store/projects//7/x',
        'store/projects/7\\x',
        'store/projects/7/x\x00.mp4',
        '/etc/passwd',
        'nowhere/x',
        'store',
        '',
    ],
)
def test_an_unsafe_key_is_refused_never_mapped(key: str) -> None:
    with pytest.raises(ValueError, match=r'storage|root'):
        accel_paths.internal_uri(key)


def test_a_source_root_without_a_file_has_no_path() -> None:
    with pytest.raises(ValueError, match='names a root'):
        accel_paths.internal_uri('source/source_root')


@pytest.mark.parametrize(
    'key',
    [
        f'{VIDEO_DIR}/index.m3u8',
        'source/source_root/..%2f..%2fetc/passwd',
        'source/source_root/%2e%2e/%2e%2e/etc',
        'store/projects/7/%2e%2e/x',
    ],
)
def test_what_nginx_decodes_never_has_a_dot_segment_or_a_second_slash(key: str) -> None:
    uri = accel_paths.internal_uri(key)
    assert uri is not None
    rest = unquote(uri).split('/', 2)[2]
    assert '..' not in rest.split('/')
    assert '//' not in unquote(uri)
    # a literal "%2e" in a file name must come out as the same three characters, not as a dot
    assert uri.count('%25') == key.count('%')
