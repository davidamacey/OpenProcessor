"""HEIC and HEIF photos are accepted at every entrance by default (lane H1): the upload's
extension list, the bulk ingest's default list and the walk that finds files in a source folder."""

from __future__ import annotations

from pathlib import Path

from src.config.curation import CurationConfig
from src.services.curation.bulk_ingest import limits
from src.services.curation.bulk_ingest.walk import iter_image_paths


HEIF_SUFFIXES = {'.heic', '.heif'}


def test_the_upload_accepts_heic_and_heif_by_default() -> None:
    assert set(CurationConfig().upload_accepted_extensions) >= HEIF_SUFFIXES


def test_the_bulk_ingest_lists_heic_and_heif_by_default() -> None:
    assert set(limits.DEFAULT_EXTENSIONS) >= HEIF_SUFFIXES


def test_the_walk_finds_heic_and_heif_files_whatever_their_case(tmp_path: Path) -> None:
    for name in ('a.heic', 'b.HEIF', 'c.jpg', 'd.txt'):
        (tmp_path / name).write_bytes(b'x')

    found = {Path(p).name for p in iter_image_paths(tmp_path)}

    assert found == {'a.heic', 'b.HEIF', 'c.jpg'}
