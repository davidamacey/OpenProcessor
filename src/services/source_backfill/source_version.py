"""The source-version step: each folder photo's ``source_version``, from the ingest queue's rows.

A folder file's queue key is its path and the version it had when it was queued, joined by the version separator
(``source_queue.VERSION_SEP``): ``<path>\x1f<mtime_ns>:<size>``. The row is ``done`` with the wire id of the photo that
ingest made. A photo stored before ``photos.source_version`` existed has no version, and without one an edit and bit rot
look alike to the path identity rule (``docs/design/changed_file_same_photo_plan.md`` section 3), so the step records the
version the queue holds.

A queue row names a photo only when both agree: the photo at the row's storage key (``file_key(path)``) has the row's
``image_id``. A copy of the same bytes at another path therefore donates nothing, and a path the library does not
serve (a root no longer configured) is counted as unmatched. A photo that already has a version keeps it, so a re-run
writes nothing and the step never overwrites what an ingest wrote. Where a photo has several rows (the file was queued
again with a new mtime and the same bytes), the most recently updated row's version is the one recorded.

The walk is a keyset over the queue's primary key, one page and one transaction at a time: the page's rows, their photos
by storage key (one read) and the versions (one write for the page).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.clients.photo_path_keys import UnservablePathError, file_key
from src.db.repos.library_files import stored_at_keys
from src.db.repos.photo_refresh import folder_files_page
from src.db.repos.photos import set_source_versions
from src.services.curation.bulk_ingest.source_queue import VERSION_SEP


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.library_files import StoredAtKey
    from src.db.repos.photo_refresh import IngestedFile

PAGE: Final = 500
START: Final = (uuid.UUID(int=0), '')
"""The cursor before the first row: every ``(source_id, file_key)`` is after it."""
_VERSION: Final = re.compile(r'\d+:\d+')


@dataclass
class VersionCounts:
    """What the step did: the queue rows read, the photos given a version and the rows that named none."""

    scanned: int = 0
    written: int = 0
    unmatched: int = 0

    def add(self, other: VersionCounts) -> None:
        self.scanned += other.scanned
        self.written += other.written
        self.unmatched += other.unmatched


def split_file_key(queue_key: str) -> tuple[str, str] | None:
    """The path and the version of a folder file's queue key; ``None`` for a key that has no version part or whose
    version is not ``<mtime_ns>:<size>``."""
    path, sep, version = queue_key.partition(VERSION_SEP)
    if not sep or not path or not _VERSION.fullmatch(version):
        return None
    return path, version


def storage_keys_of(paths: Sequence[str]) -> dict[str, str]:
    """The storage key of each path the library serves (``source/<root>/<relative path>``); a path under no
    configured root is left out. It resolves each path on the file system, so an async caller runs it in a thread."""
    keys: dict[str, str] = {}
    for path in paths:
        try:
            keys[path] = file_key(path)
        except UnservablePathError:
            continue
    return keys


def plan_versions(
    files: Sequence[IngestedFile],
    key_of: Mapping[str, str],
    stored: Mapping[str, Sequence[StoredAtKey]],
) -> tuple[list[tuple[int, str]], int]:
    """``([(photo_key, version)], unmatched)``: for each queue row, the photo at its storage key with its image id and
    no version yet; one version per photo, the most recently updated row's. A row that names no such photo counts as
    unmatched."""
    newest: dict[int, tuple[dt.datetime, str]] = {}
    unmatched = 0
    for row in files:
        parsed = split_file_key(row.file_key)
        key = None if parsed is None else key_of.get(parsed[0])
        photos = () if key is None else stored.get(key, ())
        hit = next(
            (p for p in photos if p.image_id == row.image_id and p.source_version is None), None
        )
        if parsed is None or hit is None:
            unmatched += 1
            continue
        if hit.photo_key not in newest or row.updated_at > newest[hit.photo_key][0]:
            newest[hit.photo_key] = (row.updated_at, parsed[1])
    return [(k, v) for k, (_, v) in sorted(newest.items())], unmatched


async def read_page(
    session: AsyncSession, project_id: uuid.UUID, after: tuple[uuid.UUID, str]
) -> list[IngestedFile]:
    """The next :data:`PAGE` ``done`` files of the project's folder sources after ``after``."""
    return await folder_files_page(session, project_id, after, PAGE)


async def keys_of_page(files: Sequence[IngestedFile]) -> dict[str, str]:
    """The storage key of each path of the page (:func:`storage_keys_of`, off the event loop). It runs between the
    page's read and its write, never inside a transaction."""
    paths = sorted({p[0] for f in files if (p := split_file_key(f.file_key)) is not None})
    return await asyncio.to_thread(storage_keys_of, paths)


async def record_page(
    session: AsyncSession,
    project_id: uuid.UUID,
    files: Sequence[IngestedFile],
    key_of: Mapping[str, str],
) -> VersionCounts:
    """Give the page's photos their version: their photos by storage key in one read, the versions in one write."""
    stored = await stored_at_keys(session, project_id, sorted(set(key_of.values())))
    rows, unmatched = plan_versions(files, key_of, stored)
    written = await set_source_versions(session, project_id, rows, only_unset=True)
    return VersionCounts(len(files), written, unmatched)
