"""The walk of a library source: the photo pass skips the files that are members of a photo, the
media pass lists videos, GPX files and member files only, and neither feeds the other."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from src.services.curation.bulk_ingest.limits import DEFAULT_EXTENSIONS, LIBRARY_MEDIA_EXTENSIONS
from src.services.library.metadata.bundles import is_member_still


if TYPE_CHECKING:
    from pathlib import Path

from src.services.curation.bulk_ingest.folder_scan import scan_folder, scan_library_media


class _Queue:
    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.queued: list[str] = []

    def meta_get(self, name: str) -> Any:
        return self.meta.get(name)

    def meta_set(self, name: str, value: Any) -> None:
        self.meta[name] = value

    def enqueue(self, chunk: list[Any]) -> tuple[int, int]:
        self.queued.extend(entry.key for entry in chunk)
        return len(chunk), 0


def _touch(path: Path, mtime: float = 1_000_000.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x')
    os.utime(path, (mtime, mtime))
    return path


def test_the_photo_pass_of_a_library_source_skips_an_edited_render(tmp_path: Path) -> None:
    _touch(tmp_path / 'IMG_1234.HEIC')
    _touch(tmp_path / 'IMG_E1234.HEIC')
    _touch(tmp_path / 'IMG_E9999.HEIC')  # no IMG_9999.*: the render is the only file, a photo
    queue = _Queue()

    scan_folder(
        queue,  # type: ignore[arg-type]
        tmp_path,
        extensions=DEFAULT_EXTENSIONS,
        full=True,
        skip=lambda path: is_member_still(path),
    )

    assert sorted(p.rsplit('/', 1)[1] for p in queue.queued) == ['IMG_1234.HEIC', 'IMG_E9999.HEIC']


def test_a_workspace_source_is_scanned_as_before(tmp_path: Path) -> None:
    _touch(tmp_path / 'IMG_1234.HEIC')
    _touch(tmp_path / 'IMG_E1234.HEIC')
    queue = _Queue()

    scan_folder(queue, tmp_path, extensions=DEFAULT_EXTENSIONS, full=True)  # type: ignore[arg-type]

    assert len(queue.queued) == 2


def test_the_render_of_a_live_video_is_also_a_member(tmp_path: Path) -> None:
    _touch(tmp_path / 'IMG_0001.MOV')
    _touch(tmp_path / 'IMG_E0001.JPG')
    assert is_member_still(tmp_path / 'IMG_E0001.JPG')
    assert not is_member_still(tmp_path / 'IMG_0001.MOV')
    assert not is_member_still(tmp_path / 'holiday.jpg')


def test_photo_and_media_extensions_are_disjoint() -> None:
    assert not set(DEFAULT_EXTENSIONS) & set(LIBRARY_MEDIA_EXTENSIONS)
    assert {'.mov', '.mp4', '.m4v', '.3gp', '.gpx', '.aae', '.xmp', '.dng', '.cr3'} <= set(
        LIBRARY_MEDIA_EXTENSIONS
    )


def test_the_media_pass_lists_videos_tracks_and_members_but_no_photo(tmp_path: Path) -> None:
    for name in ('a.jpg', 'b.mp4', 'c.GPX', 'd.AAE', 'e.dng', 'f.txt', 'sub/g.MOV'):
        _touch(tmp_path / name)

    entries = list(
        scan_library_media(tmp_path, watermark=None, should_stop=lambda: False, now=2_000_000.0)
    )

    assert sorted((e.path.name, e.kind) for e in entries) == [
        ('b.mp4', 'video'),
        ('c.GPX', 'track'),
        ('d.AAE', 'member'),
        ('e.dng', 'member'),
        ('g.MOV', 'video'),
    ]
    assert {e.size for e in entries} == {1}


def test_the_media_pass_honours_the_settle_delay_and_the_watermark(tmp_path: Path) -> None:
    _touch(tmp_path / 'old.mp4', mtime=1_000.0)
    _touch(tmp_path / 'fresh.mp4', mtime=1_999_999.0)  # inside the settle delay of now
    _touch(tmp_path / 'new.mp4', mtime=1_500_000.0)

    def names(watermark: float | None) -> list[str]:
        walk = scan_library_media(
            tmp_path, watermark=watermark, should_stop=lambda: False, now=2_000_000.0
        )
        return sorted(e.path.name for e in walk)

    assert names(None) == ['new.mp4', 'old.mp4']
    assert names(1_400_000.0) == ['new.mp4']


def test_a_stop_request_ends_the_media_pass(tmp_path: Path) -> None:
    for i in range(3):
        _touch(tmp_path / f'v{i}.mp4')
    assert (
        list(
            scan_library_media(tmp_path, watermark=None, should_stop=lambda: True, now=2_000_000.0)
        )
        == []
    )


def test_videos_and_gpx_never_reach_the_photo_queue(tmp_path: Path) -> None:
    for name in ('a.jpg', 'b.mp4', 'c.gpx', 'd.aae', 'e.dng'):
        _touch(tmp_path / name)
    queue = _Queue()

    scan_folder(queue, tmp_path, extensions=DEFAULT_EXTENSIONS, full=True, skip=is_member_still)  # type: ignore[arg-type]

    assert [p.rsplit('/', 1)[1] for p in queue.queued] == ['a.jpg']


def _source(root: Path) -> Any:
    from src.services.curation.bulk_ingest.sources import IngestSource

    return IngestSource(name='photos', backend='folder', path=str(root), source_id='s1')


def test_the_dispatcher_passes_the_member_rule_for_a_library_source_only(
    tmp_path: Path, monkeypatch: Any, bound_library: Any
) -> None:
    from src.services.curation.bulk_ingest import source_scan

    _touch(tmp_path / 'IMG_1234.HEIC')
    _touch(tmp_path / 'IMG_E1234.HEIC')
    queue = _Queue()
    monkeypatch.setattr(source_scan, 'source_queue', lambda _source: queue)

    source_scan.scan_source(_source(tmp_path), should_stop=lambda: False, full=True)

    assert [p.rsplit('/', 1)[1] for p in queue.queued] == ['IMG_1234.HEIC']


def test_the_dispatcher_leaves_a_workspace_source_alone(
    tmp_path: Path, monkeypatch: Any, bound_workspace: Any
) -> None:
    from src.services.curation.bulk_ingest import source_scan

    _touch(tmp_path / 'IMG_1234.HEIC')
    _touch(tmp_path / 'IMG_E1234.HEIC')
    queue = _Queue()
    monkeypatch.setattr(source_scan, 'source_queue', lambda _source: queue)

    source_scan.scan_source(_source(tmp_path), should_stop=lambda: False, full=True)

    assert len(queue.queued) == 2
