"""The runner's media chunks: the trashed videos, then the trashed GPX tracks of a library (lane L-V4).

They run inside the ``trash`` subject of job ``library_erasure``, on the job's row and guard, before its
photo loop. A chunk of at most :data:`CHUNK` rows is one deployment-wide transaction in the lock order of
15a section 7 extended by two ranks: videos ``FOR UPDATE`` (rank 8), then GPX tracks (rank 9); a media
chunk takes no photo lock. After the lock the chunk re-checks ``trashed_at`` against the watermark (a
row restored after the person looked is kept), counts the points of the embedded tracks the cascade takes, deletes the rows and records the original of a source-folder file
as a tombstone (owner ruling M13). The row's pending list gains the entries of an original the project
owns (``original:`` / ``upload:``); a video read in place from a source root has none.

The prepared playback files (kind ``video`` of the store) are not removed here: only the media workers
write that kind. After the job's rows commit the runner starts the existing cache job once
(:func:`start_cache_reap`); its ``reap_orphans`` removes every folder with no video row. A track keeps
the positions it gave photos (owner ruling M14): no claim or ``photo_state`` row is touched.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.db.repos import erased_originals, erasure as repo, library_media_trash as media
from src.db.session import async_session_factory, deployment_tx
from src.services.erasure import files
from src.services.library.video import lifecycle
from src.services.periodic.runner import start_job_or_busy


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import Mapping

    from src.db.repos.projects import ProjectRow

logger = logging.getLogger(__name__)
CHUNK = 1_000
_REASON = 'the erasure runner deletes a subject and, later, its copies in other projects'
CACHE_JOB = 'library_video_cache'


def _in_source_folder(path: str, project: ProjectRow) -> bool:
    """A video read in place from a source folder, not a copy the project owns."""
    return path.startswith(files.SOURCE) and not files.owned_entries(
        [path], project.lock_key, project.slug
    )


async def _fingerprints(sizes: Mapping[str, int | None]) -> dict[str, erased_originals.Tombstone]:
    """SHA-256 of source-folder videos, by the Rust front and outside any row transaction. A file that
    cannot be read leaves no tombstone: it is not there to come back."""
    paths = sorted(sizes)
    if not paths:
        return {}
    found = await get_photo_path_client().fingerprint(paths)
    return {
        p: erased_originals.Tombstone(bytes.fromhex(f.sha256), sizes[p])
        for p, f in zip(paths, found, strict=True)
        if not isinstance(f, PhotoPathError)
    }


def _added(counts: Mapping[str, int], **moves: int) -> dict[str, int]:
    out = dict(counts)
    for name, n in moves.items():
        out[name] = int(out.get(name, 0)) + n
    return out


async def _video_chunk(
    project: ProjectRow, row: repo.JobRow, watermark: dt.datetime
) -> tuple[repo.JobRow, bool]:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        page = await media.chunk_page(session, project.id, media.VIDEO, watermark, CHUNK)
    if not page:
        return row, False
    sources = {m.path: m.size_bytes for m in page if m.path and _in_source_folder(m.path, project)}
    tombstones = await _fingerprints(sources)
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await repo.set_guard(session, row.id)
        locked = await media.lock_videos_for_erase(
            session, project.id, [m.key for m in page], watermark
        )
        counts: Mapping[str, int] = row.counts
        entries: list[str] = []
        if locked:
            keys = [m.key for m in locked]
            n_points = await media.embedded_points(session, keys)
            await erased_originals.record(
                session, project.id, [tombstones[m.path] for m in locked if m.path in tombstones]
            )
            await media.delete_rows(session, project.id, media.VIDEO, keys)
            entries = files.owned_entries(
                [m.path for m in locked if m.path], project.lock_key, project.slug
            )
            counts = _added(counts, videos=len(keys), track_points=n_points)
        await repo.finish_chunk(session, project.id, row.id, counts, entries)
    pending = (*row.pending_files, *entries)
    return repo.JobRow(row.id, row.project_id, row.state, dict(counts), pending), True


async def _track_chunk(
    project: ProjectRow, row: repo.JobRow, watermark: dt.datetime
) -> tuple[repo.JobRow, bool]:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await repo.set_guard(session, row.id)
        page = await media.chunk_page(session, project.id, media.TRACK, watermark, CHUNK)
        if not page:
            return row, False
        locked = await media.lock_tracks_for_erase(
            session, project.id, [m.key for m in page], watermark
        )
        counts: Mapping[str, int] = row.counts
        if locked:
            keys = [m.key for m in locked]
            n_points = await media.track_points_of(session, keys)
            await erased_originals.record(
                session,
                project.id,
                [
                    erased_originals.Tombstone(m.source_sha256, None)
                    for m in locked
                    if m.source_sha256 is not None
                ],
            )
            await media.delete_rows(session, project.id, media.TRACK, keys)
            counts = _added(counts, tracks=len(keys), track_points=n_points)
        await repo.finish_chunk(session, project.id, row.id, counts, [])
    return repo.JobRow(row.id, row.project_id, row.state, dict(counts), row.pending_files), True


async def erase_media_chunks(
    project: ProjectRow, row: repo.JobRow, watermark: dt.datetime
) -> repo.JobRow:
    """Erase the library's videos, then its GPX tracks, trashed up to ``watermark``; resumable from the
    job's row (erased rows are gone, so each chunk reads from the start). Files an erased video owned
    are removed after each chunk's commit, as a photo chunk's are."""
    for chunk in (_video_chunk, _track_chunk):
        more = True
        while more:
            row, more = await chunk(project, row, watermark)
            row = await files.remove_pending(project, row)
    return row


async def start_cache_reap(job_id: uuid.UUID) -> bool:
    """After the job's rows commit, start the library video cache job once: its ``reap_orphans`` removes
    the prepared-playback folder of every video with no row (the media workers own that kind's writes).
    ``False`` when a cache job is already live or the queue refuses the start (503 ``queue_unavailable``):
    the erased rows are committed and the 10-minute tick of the same job does the reap, so neither fails
    the erase."""
    try:
        return await start_job_or_busy(
            None,
            CACHE_JOB,
            f'video_cache:erasure:{job_id}',
            params={'cap_bytes': str(lifecycle.cache_cap_bytes())},
        )
    except RequestRejectedError as exc:
        logger.warning('video_cache_reap_deferred job_id=%s status=%s', job_id, exc.status_code)
        return False
