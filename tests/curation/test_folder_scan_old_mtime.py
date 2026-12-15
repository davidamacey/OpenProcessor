"""The photo pass of a folder source finds a file whatever its modification time.

A camera import, ``cp -p``, ``rsync -t`` and a restore keep the file's old mtime, so a photo added to a
folder that an earlier pass already read is older than that pass. The source queue is idempotent by
``(path, "<mtime_ns>:<size>")``, so the pass lists every file and lets the queue tell the known from the
new (``INSERT ... ON CONFLICT DO NOTHING``, which writes nothing for a known key).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from src.services.curation.bulk_ingest.folder_scan import scan_folder
from src.services.curation.bulk_ingest.source_queue import SourceQueue
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from pathlib import Path

    from src.services.curation.bulk_ingest.source_queue import QueueEntry

EXT = ('.jpg',)
OLD = 1_000_000.0
NOW = 2_000_000_000.0


class _Queue:
    """The queue's idempotence by key, in memory, with the scan state a pass leaves behind."""

    def __init__(self) -> None:
        self.known: set[str] = set()
        self.meta: dict[str, Any] = {}

    def meta_get(self, name: str, default: Any = None) -> Any:
        return self.meta.get(name, default)

    def meta_set(self, name: str, value: Any) -> None:
        self.meta[name] = value

    def enqueue(self, entries: list[QueueEntry]) -> tuple[int, int]:
        keys = [f'{e.key}\0{e.etag}' for e in entries]
        new = [k for k in keys if k not in self.known]
        self.known.update(new)
        return len(new), len(keys) - len(new)


def _photo(path: Path, mtime: float = OLD) -> None:
    path.write_bytes(b'x')
    os.utime(path, (mtime, mtime))


def test_a_photo_older_than_the_last_pass_is_queued_by_the_next_pass(tmp_path: Path) -> None:
    queue = _Queue()
    _photo(tmp_path / 'january.jpg')
    assert scan_folder(fake_as(SourceQueue, queue), tmp_path, extensions=EXT, now=NOW).queued == 1

    _photo(tmp_path / 'camera_card.jpg')  # copied later, the camera's own time kept

    second = scan_folder(fake_as(SourceQueue, queue), tmp_path, extensions=EXT, now=NOW + 3600)
    assert second.queued == 1
    assert len(queue.known) == 2


def test_a_photo_that_has_not_changed_is_not_queued_again(tmp_path: Path) -> None:
    queue = _Queue()
    _photo(tmp_path / 'january.jpg')
    scan_folder(fake_as(SourceQueue, queue), tmp_path, extensions=EXT, now=NOW)

    again = scan_folder(fake_as(SourceQueue, queue), tmp_path, extensions=EXT, now=NOW + 3600)

    assert (again.listed, again.queued, again.duplicates) == (1, 0, 1)
