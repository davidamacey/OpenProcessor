"""Scan a local folder into a source's queue (the folder watcher's discovery).

A pass lists every file and the queue keeps what is new: rows are idempotent by
``(path, "<mtime_ns>:<size>")`` (``INSERT ... ON CONFLICT DO NOTHING`` writes nothing for a
known key), so a file added with its old modification time (a camera import, ``cp -p``,
``rsync -t``, a restore) is found, and a file rewritten with a new size or time is queued again.
The S3 pass keeps a watermark on the object's upload time instead, which a copy cannot keep.
A file modified in the last :data:`SETTLE_S` seconds is left for the next pass, so a copy still
in progress is not ingested half written.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from src.domain.photo_refresh import file_version
from src.services.curation.bulk_ingest.limits import (
    LIBRARY_MEDIA_EXTENSIONS,
    TRACK_EXTENSIONS,
    VIDEO_EXTENSIONS,
)
from src.services.curation.bulk_ingest.s3_listing import LAST_SCAN_META, ScanResult
from src.services.curation.bulk_ingest.source import iter_manifest_entries
from src.services.curation.bulk_ingest.source_queue import QueueEntry, manifest_key
from src.services.curation.bulk_ingest.walk import WalkStats, iter_image_paths


if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

    from src.services.curation.bulk_ingest.source_queue import SourceQueue

SETTLE_S = 5.0
LIBRARY_MEDIA_WATERMARK_META = 'library_media_watermark'
UNREADABLE_SAMPLE_LIMIT = 10
_CHUNK = 500


def _relative(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def scan_folder(
    queue: SourceQueue,
    root: Path,
    *,
    extensions: Iterable[str],
    workers: int = 8,
    should_stop: Callable[[], bool] = lambda: False,
    now: float | None = None,
    full: bool = False,
    skip: Callable[[Path], bool] | None = None,
) -> ScanResult:
    """One pass. ``full`` ignores the settle delay and queues every file: a one-shot start names a
    folder a person has finished writing, and has no next pass. ``skip`` names
    the files that belong to another file (a library's member of a photo) and are not queued."""
    started = now if now is not None else time.time()
    result = ScanResult()
    chunk: list[QueueEntry] = []

    def flush() -> None:
        queued, duplicates = queue.enqueue(chunk)
        result.queued += queued
        result.duplicates += duplicates
        chunk.clear()

    stats = WalkStats()
    unreadable_files: list[str] = []
    for path in iter_image_paths(
        root, frozenset(e.lower() for e in extensions), workers, stats=stats
    ):
        if should_stop():
            break
        if skip is not None and skip(path):
            continue
        try:
            stat = path.stat()
        except OSError:
            unreadable_files.append(_relative(path, root))
            continue
        result.listed += 1
        if not full and stat.st_mtime > started - SETTLE_S:
            continue
        chunk.append(
            QueueEntry(str(path), file_version(stat.st_mtime_ns, stat.st_size), None, stat.st_size)
        )
        if len(chunk) >= _CHUNK:
            flush()
    flush()
    result.unreadable = stats.unreadable_dirs + stats.symlinks + len(unreadable_files)
    result.unreadable_samples = [
        _relative(Path(p), root) for p in (*stats.unreadable_samples, *stats.symlink_samples)
    ][:UNREADABLE_SAMPLE_LIMIT]
    if len(result.unreadable_samples) < UNREADABLE_SAMPLE_LIMIT:
        result.unreadable_samples += unreadable_files[
            : UNREADABLE_SAMPLE_LIMIT - len(result.unreadable_samples)
        ]
    if should_stop():
        return result
    queue.meta_set(
        LAST_SCAN_META,
        {
            'finished_at': time.time(),
            'pages': 0,
            'listed': result.listed,
            'queued': result.queued,
            'unreadable': result.unreadable,
        },
    )
    return result


@dataclass(frozen=True)
class MediaEntry:
    """A file of a library's media pass: a video, a GPX file or a member of a photo."""

    path: Path
    size: int
    mtime_ns: int

    @property
    def kind(self) -> Literal['video', 'track', 'member']:
        suffix = self.path.suffix.lower()
        if suffix in VIDEO_EXTENSIONS:
            return 'video'
        return 'track' if suffix in TRACK_EXTENSIONS else 'member'


def scan_library_media(
    root: Path,
    *,
    should_stop: Callable[[], bool],
    now: float | None = None,
    workers: int = 8,
    stats: WalkStats | None = None,
) -> Generator[MediaEntry]:
    """Every settled file of ``root`` the media pass can read, one at a time: the walk of
    :func:`scan_folder` over :data:`LIBRARY_MEDIA_EXTENSIONS` with its settle delay. The listing is
    whole whatever the files' times: a file copied in with its old time kept (``cp -p``, ``rsync -t``,
    a camera import) is older than any earlier pass. The caller keeps ``LIBRARY_MEDIA_WATERMARK_META``
    in the source's queue (a file at or after it is read again; an older one only when no stored row
    holds it) and moves it only after a pass that was not stopped."""
    started = now if now is not None else time.time()
    for path in iter_image_paths(
        root, frozenset(LIBRARY_MEDIA_EXTENSIONS), workers, stats=stats, should_stop=should_stop
    ):
        if should_stop():
            return
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_mtime > started - SETTLE_S:
            continue
        yield MediaEntry(path, stat.st_size, stat.st_mtime_ns)


def scan_manifest(
    queue: SourceQueue, path: Path, *, should_stop: Callable[[], bool] = lambda: False
) -> ScanResult:
    """Queue every entry of a manifest (``source.py``) under its own stage set; known entries queue nothing. An
    entry the run cannot honour is not queued: it is reported as unreadable with its reason."""
    result = ScanResult()
    chunk: list[str] = []

    def flush() -> None:
        queued, duplicates = queue.enqueue_keys(chunk)
        result.queued += queued
        result.duplicates += duplicates
        chunk.clear()

    for entry in iter_manifest_entries(path):
        if should_stop():
            break
        result.listed += 1
        if entry.refused is not None:
            result.unreadable += 1
            if len(result.unreadable_samples) < UNREADABLE_SAMPLE_LIMIT:
                result.unreadable_samples.append(f'{entry.path}: {entry.refused}')
            continue
        chunk.append(manifest_key(entry.path, entry.stages))
        if len(chunk) >= _CHUNK:
            flush()
    flush()
    return result


__all__ = [
    'LIBRARY_MEDIA_WATERMARK_META',
    'MediaEntry',
    'scan_folder',
    'scan_library_media',
    'scan_manifest',
]
