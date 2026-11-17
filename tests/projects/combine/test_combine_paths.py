"""Where a source image lands in the target: upload-root files move to the
same relative place under the target's upload root, and nothing climbs out."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.services.projects.combine.copy_docs import target_image_path


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_an_upload_root_file_moves_under_the_target_root(tmp_path: Path) -> None:
    src, tgt = tmp_path / 'up' / 'a', tmp_path / 'up' / 'b'
    image = src / 'ab' / 'x.jpg'
    path, link = target_image_path(str(image), source_upload_root=src, target_upload_root=tgt)
    assert path == str(tgt / 'ab' / 'x.jpg')
    assert link == image.resolve()


def test_a_dotdot_path_cannot_escape_the_target_root(tmp_path: Path) -> None:
    src, tgt = tmp_path / 'up' / 'a', tmp_path / 'up' / 'b'
    (tmp_path / 'up' / 'elsewhere').mkdir(parents=True)
    src.mkdir()
    tgt.mkdir()
    (tmp_path / 'up' / 'elsewhere' / 'x.jpg').write_bytes(b'x')
    raw = f'{src}/../elsewhere/x.jpg'
    path, link = target_image_path(raw, source_upload_root=src, target_upload_root=tgt)
    assert link is None
    assert path == raw


def test_a_dotdot_path_that_stays_inside_the_root_is_judged_by_where_it_lands(
    tmp_path: Path,
) -> None:
    src, tgt = tmp_path / 'up' / 'a', tmp_path / 'up' / 'b'
    raw = f'{src}/ab/../cd/x.jpg'
    path, link = target_image_path(raw, source_upload_root=src, target_upload_root=tgt)
    assert path == str(tgt / 'cd' / 'x.jpg')
    assert link == (src / 'cd' / 'x.jpg').resolve()


def test_a_kept_original_moves_to_the_same_name_under_the_target_originals(
    tmp_path: Path,
) -> None:
    store = tmp_path / 'store' / 'projects'
    src_orig, tgt_orig = store / '3' / 'originals', store / '5' / 'originals'
    sha = 'ab' + 'c' * 62
    image = src_orig / 'ab' / sha
    image.parent.mkdir(parents=True)
    image.write_bytes(b'x')
    path, link = target_image_path(
        str(image),
        source_upload_root=tmp_path / 'up' / 'a',
        target_upload_root=tmp_path / 'up' / 'b',
        source_originals=src_orig,
        target_originals=tgt_orig,
    )
    assert path == str(tgt_orig / 'ab' / sha)
    assert link == image.resolve()


def test_with_originals_given_a_dataset_copy_still_moves_under_the_uploads_folder(
    tmp_path: Path,
) -> None:
    src, tgt = tmp_path / 'up' / 'a', tmp_path / 'up' / 'b'
    image = src / 'datasets' / 'd' / 'x.jpg'
    path, link = target_image_path(
        str(image),
        source_upload_root=src,
        target_upload_root=tgt,
        source_originals=tmp_path / 'store' / 'projects' / '3' / 'originals',
        target_originals=tmp_path / 'store' / 'projects' / '5' / 'originals',
    )
    assert path == str(tgt / 'datasets' / 'd' / 'x.jpg')
    assert link == image.resolve()


def test_with_originals_given_a_source_folder_path_is_referenced_as_it_is(
    tmp_path: Path,
) -> None:
    raw = str(tmp_path / 'archive' / 'x.jpg')
    path, link = target_image_path(
        raw,
        source_upload_root=tmp_path / 'up' / 'a',
        target_upload_root=tmp_path / 'up' / 'b',
        source_originals=tmp_path / 'store' / 'projects' / '3' / 'originals',
        target_originals=tmp_path / 'store' / 'projects' / '5' / 'originals',
    )
    assert (path, link) == (raw, None)


def test_a_kept_original_counts_as_linked_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from src.services.projects.combine.dedup import Fingerprint
    from src.services.projects.combine.plan import _byte_counts

    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path / "store"}')
    kept = tmp_path / 'store' / 'projects' / '3' / 'originals' / 'ab' / ('ab' + 'c' * 62)
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b'0123456789')
    record = SimpleNamespace(lock_key=3, resources=SimpleNamespace(upload_root=tmp_path / 'up'))
    prints = [Fingerprint(0, 'i', 'h', str(kept))]

    assert _byte_counts([record], prints, {}, tmp_path / 'other-device') == (10, 0)  # type: ignore[list-item]
