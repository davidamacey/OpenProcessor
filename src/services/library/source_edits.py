"""Edits of source files that no run reads: the scan sends them to the ingest queue.

A person saves an edited photo over its file in a folder source. The ingest decides what that file is to the photo
at its key (``src/domain/photo_refresh.py``: a refresh, a touch or a refusal), but only a run of the source reads the
file, and a source with the watch and the schedule off has no run: the edit was never seen and the photo kept
serving its old pixels. The ``library_source_scan`` job and the health run list the files of every folder source
anyway (:mod:`src.services.library.source_scan`), so they also read each listed file's version
(``<mtime_ns>:<size>``, :func:`~src.domain.photo_refresh.file_version`) and compare it with the version the photo
stored. A file the rule calls edited (:func:`~src.domain.photo_refresh.has_edit_evidence`: the stored version differs,
or none is stored and the file is newer than the photo, so bit rot that keeps the old time is not an edit) is put in
the source's queue, as the folder watcher does, and the one runner of the source is started
(:func:`~src.services.curation.bulk_ingest.source_runs.start_source_run`, as the quarantine restore does). The refresh
itself is the ingest's; no pipeline is written here.

The work is bounded. A listed file costs one ``stat`` (the scan already lists every file), at most
:data:`EDITS_PER_TICK` new queue rows are written in one scan, and a file changed in the last
:data:`~src.services.curation.bulk_ingest.folder_scan.SETTLE_S` seconds waits for the next scan, as the watcher's
does. A queue row is idempotent by path and version, so a file whose run was refused is not queued again, and a run is
started only while rows are pending.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.clients.photo_path_keys import UnservablePathError, key_path
from src.core.logging import get_logger
from src.db.repos.library_files import stored_at_keys
from src.db.session import async_session_factory
from src.domain.photo_refresh import file_version, has_edit_evidence
from src.services.curation.bulk_ingest.folder_scan import SETTLE_S
from src.services.curation.bulk_ingest.source_queue import QueueEntry
from src.services.curation.bulk_ingest.source_runs import BulkBusyError, start_source_run
from src.services.curation.bulk_ingest.sources import source_queue


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from src.db.repos.library_files import StoredAtKey
    from src.services.curation.bulk_ingest.source_queue import SourceQueue
    from src.services.curation.bulk_ingest.sources import IngestSource
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

CHUNK: Final = 500
EDITS_PER_TICK: Final = 1000
"""The most queue rows one scan of a source writes; the rest wait for the next scan."""
_NS_PER_S: Final = 1_000_000_000


@dataclass
class EditTally:
    """What a scan found among the files of one source."""

    edited: int = 0
    """Files whose version shows an edit (an earlier scan may have queued some already)."""
    queued: int = 0
    """New queue rows."""
    run_started: bool = False


def _versions(keys: Sequence[str]) -> dict[str, tuple[int, int]]:
    """``{key: (mtime_ns, size)}`` of the files that can be read now (blocking); a file that vanished, cannot be read
    or has no servable path is left out and tried again next scan."""
    found: dict[str, tuple[int, int]] = {}
    for key in keys:
        try:
            stat = key_path(key).stat()
        except (OSError, UnservablePathError):
            continue
        found[key] = (stat.st_mtime_ns, stat.st_size)
    return found


def _sole_photo(rows: list[StoredAtKey]) -> StoredAtKey | None:
    """The one present photo at a key; with none, several or a video the ingest decides (and refuses)."""
    only = rows[0] if len(rows) == 1 else None
    return only if only and only.source_state == 'present' and only.media_kind == 'photo' else None


async def _edited_entries(
    ctx: JobContext, project: uuid.UUID, keys: Sequence[str], settled_ns: int
) -> list[QueueEntry]:
    async with ctx.session() as session:
        stored = await stored_at_keys(session, project, keys)
    photos = {key: p for key, rows in stored.items() if (p := _sole_photo(rows)) is not None}
    versions = await asyncio.to_thread(_versions, sorted(photos))
    entries = []
    for key, (mtime_ns, size) in versions.items():
        version = file_version(mtime_ns, size)
        if mtime_ns <= settled_ns and has_edit_evidence(
            version, mtime_ns, photos[key].source_version, photos[key].created_at
        ):
            entries.append(QueueEntry(str(key_path(key)), version, None, size))
    return entries


async def queue_edited_files(
    ctx: JobContext, project: uuid.UUID, source: IngestSource, present_keys: Sequence[str]
) -> EditTally:
    """Queue the edited files among ``present_keys`` (the keys of present photos whose file the scan listed, in key
    order) in ``source``'s queue, and start the source's run while rows are pending."""
    tally = EditTally()
    settled_ns = time.time_ns() - int(SETTLE_S * _NS_PER_S)
    queue = source_queue(source)
    for start in range(0, len(present_keys), CHUNK):
        if ctx.cancelled() or tally.queued >= EDITS_PER_TICK:
            break
        entries = await _edited_entries(
            ctx, project, present_keys[start : start + CHUNK], settled_ns
        )
        tally.edited += len(entries)
        if entries:
            queued, _known = await asyncio.to_thread(queue.enqueue, entries)
            tally.queued += queued
    if tally.edited:
        tally.run_started = await _start_run(project, source, queue)
    return tally


async def _start_run(project: uuid.UUID, source: IngestSource, queue: SourceQueue) -> bool:
    """Start the run while rows are pending; a run that holds the project drains what was queued, and the next scan
    starts one if it did not."""
    counts = await asyncio.to_thread(queue.counts)
    if not counts['pending']:
        return False
    async with async_session_factory()() as session:
        try:
            await start_source_run(session, project, source, scan=False)
        except BulkBusyError:
            logger.info('source_edits_run_deferred', source=source.source_id)
            return False
    return True
