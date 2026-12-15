"""``_disk_usage`` reports the bytes under a project's export, upload and run directories."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.services.projects.stats import _disk_usage


if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _record(slug: str, resources: SimpleNamespace, lock_key: int | None = None) -> Any:
    return SimpleNamespace(slug=slug, lock_key=lock_key, resources=resources)


def test_disk_usage_counts_bytes_per_directory(tmp_path: Path) -> None:
    exports, uploads = tmp_path / 'exports', tmp_path / 'uploads'
    (exports / 'sub').mkdir(parents=True)
    (exports / 'sub' / 'a.bin').write_bytes(b'0123456789')
    (exports / 'b.bin').write_bytes(b'xyz')
    uploads.mkdir()
    resources = SimpleNamespace(export_root=exports, upload_root=uploads)

    usage = _disk_usage(_record('disk-usage-test', resources))

    assert (usage['exports_bytes'], usage['uploads_bytes']) == (13, 0)
    assert 'runs_bytes' not in usage


def test_one_ten_byte_file_is_ten_bytes(tmp_path: Path) -> None:
    (tmp_path / 'f.bin').write_bytes(b'0123456789')
    resources = SimpleNamespace(export_root=tmp_path, upload_root=tmp_path / 'none')

    assert _disk_usage(_record('disk-usage-ten', resources))['exports_bytes'] == 10


def test_the_originals_folder_counts_as_uploaded_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{tmp_path / "store"}')
    originals = tmp_path / 'store' / 'projects' / '7' / 'originals' / 'ab'
    originals.mkdir(parents=True)
    (originals / ('ab' + 'c' * 62)).write_bytes(b'0123456789')
    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    (uploads / 'old.jpg').write_bytes(b'abc')
    resources = SimpleNamespace(export_root=tmp_path / 'none', upload_root=uploads)

    usage = _disk_usage(_record('disk-usage-originals', resources, lock_key=7))

    assert usage['uploads_bytes'] == 13


class _Unreadable:
    def exists(self) -> bool:
        raise PermissionError('denied')


def test_a_folder_that_cannot_be_read_is_unknown_not_zero_and_is_not_cached(
    tmp_path: Path,
) -> None:
    uploads = tmp_path / 'uploads'
    uploads.mkdir()
    (uploads / 'a.jpg').write_bytes(b'abc')
    resources = SimpleNamespace(export_root=_Unreadable(), upload_root=uploads)
    record = _record('disk-usage-unreadable', resources)

    usage = _disk_usage(record)

    assert (usage['exports_bytes'], usage['uploads_bytes']) == (None, 3)
    resources.export_root = tmp_path / 'none'
    assert _disk_usage(record)['exports_bytes'] == 0


def test_one_unreadable_uploads_folder_makes_the_uploads_total_unknown(tmp_path: Path) -> None:
    resources = SimpleNamespace(export_root=tmp_path / 'none', upload_root=_Unreadable())

    assert _disk_usage(_record('disk-usage-uploads', resources))['uploads_bytes'] is None
