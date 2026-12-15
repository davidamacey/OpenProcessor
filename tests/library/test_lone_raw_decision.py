"""Which camera RAWs are photos of their own: the queue lists them, a RAW beside a still of its
stem stays a member of that photo, and a RAW that gave no picture is a terminal failure by name."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.domain.raw_formats import RAW_SUFFIXES
from src.services.curation.bulk_ingest.limits import (
    DEFAULT_EXTENSIONS,
    MEMBER_EXTENSIONS,
    RAW_EXTENSIONS,
)
from src.services.curation.bulk_ingest.source_queue import TERMINAL_ERROR_KINDS
from src.services.curation.bulk_ingest.source_scan import photo_listing
from src.services.library.metadata.bundles import is_member_file, is_member_raw


if TYPE_CHECKING:
    from pathlib import Path


def _touch(folder: Path, *names: str) -> None:
    for name in names:
        (folder / name).write_bytes(b'x')


def test_the_media_pass_lists_every_raw_suffix_as_a_member_file() -> None:
    assert RAW_EXTENSIONS == RAW_SUFFIXES
    assert set(RAW_EXTENSIONS) <= set(MEMBER_EXTENSIONS)
    assert '.rw2' in RAW_EXTENSIONS
    assert '.iiq' in RAW_EXTENSIONS


@pytest.mark.parametrize(
    'still', ['IMG_1.jpg', 'IMG_1.JPG', 'IMG_1.jpeg', 'IMG_1.HEIC', 'IMG_1.png']
)
def test_a_raw_beside_a_still_of_its_stem_is_a_member_not_a_photo(
    tmp_path: Path, still: str
) -> None:
    _touch(tmp_path, 'IMG_1.CR2', still)
    assert is_member_raw(tmp_path / 'IMG_1.CR2')


def test_a_lone_raw_and_a_raw_beside_another_stem_are_photos_of_their_own(tmp_path: Path) -> None:
    _touch(tmp_path, 'IMG_1.CR2', 'IMG_2.CR2', 'IMG_2.jpg', 'IMG_3.xmp', 'IMG_3.NEF')
    assert not is_member_raw(tmp_path / 'IMG_1.CR2')
    assert not is_member_raw(tmp_path / 'IMG_3.NEF'), 'a sidecar is no still'


def test_a_tiff_and_a_still_are_never_a_raw_member(tmp_path: Path) -> None:
    _touch(tmp_path, 'scan.tif', 'scan.jpg', 'IMG_4.jpg', 'IMG_4.xmp')
    assert not is_member_raw(tmp_path / 'scan.tif'), 'a TIFF is decided by its content'
    assert not is_member_raw(tmp_path / 'IMG_4.jpg')


def test_a_member_file_is_a_member_render_or_a_member_raw(tmp_path: Path) -> None:
    _touch(tmp_path, 'IMG_5.jpg', 'IMG_E5.jpg', 'IMG_5.DNG', 'IMG_6.DNG')
    assert is_member_file(tmp_path / 'IMG_E5.jpg')
    assert is_member_file(tmp_path / 'IMG_5.DNG')
    assert not is_member_file(tmp_path / 'IMG_6.DNG')
    assert not is_member_file(tmp_path / 'IMG_5.jpg')


def test_a_library_lists_the_raw_candidates_and_leaves_out_its_members(tmp_path: Path) -> None:
    _touch(tmp_path, 'IMG_1.CR2', 'IMG_1.jpg', 'IMG_2.CR2')
    extensions, skip = photo_listing(list(DEFAULT_EXTENSIONS), library=True)

    assert {'.jpg', '.cr2', '.iiq', '.tif', '.tiff'} <= set(extensions)
    assert skip is not None
    assert skip(tmp_path / 'IMG_1.CR2')
    assert not skip(tmp_path / 'IMG_2.CR2')
    assert not skip(tmp_path / 'IMG_1.jpg')


def test_any_other_project_lists_what_its_source_names_and_skips_nothing() -> None:
    extensions, skip = photo_listing(['.jpg', '.png'], library=False)
    assert list(extensions) == ['.jpg', '.png']
    assert skip is None


def test_a_file_that_is_no_raw_is_a_terminal_failure_and_a_raw_with_no_jpeg_is_no_failure_at_all() -> (
    None
):
    assert 'not_a_raw' in TERMINAL_ERROR_KINDS
    assert 'no_embedded_jpeg' not in TERMINAL_ERROR_KINDS
