"""The runner's track chunks: the trashed GPX tracks of a library (lane L-V4), and the reap of a video's prepared folder.

A video is a photo (chapter 14, lane L-VI1b): the photo chunks of the runner erase its rows, its derived
files and the tombstone of its original like any photo's, so this module keeps only what has no photo.

The track chunks run inside the ``trash`` subject of job ``library_erasure``, on the job's row and guard,
before its photo loop. A chunk of at most :data:`CHUNK` rows is one deployment-wide transaction in the lock
order of 15a section 7 extended by one rank: GPX tracks ``FOR UPDATE`` (rank 9); a track chunk takes no
photo lock. After the lock the chunk re-checks ``trashed_at`` against the watermark (a track restored after
the person looked is kept), counts the points the cascade takes, deletes the rows and records the SHA-256
of the file a track was read from as a tombstone (owner ruling M13). A track keeps the positions it gave
photos (owner ruling M14): no claim or ``photo_state`` row is touched.

The prepared playback files (kind ``video`` of the store) are not removed with the rows: only the media
workers write that kind. After the job's rows commit the runner starts the existing cache job once
(:func:`start_cache_reap`) when videos went; its ``reap_orphans`` removes every folder with no video row.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.db.repos import erased_originals, erasure as repo, library_media_trash as media
from src.db.session import async_session_factory, deployment_tx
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


def _added(counts: Mapping[str, int], **moves: int) -> dict[str, int]:
    out = dict(counts)
    for name, n in moves.items():
        out[name] = int(out.get(name, 0)) + n
    return out


async def _track_chunk(
    project: ProjectRow, row: repo.JobRow, watermark: dt.datetime
) -> tuple[repo.JobRow, bool]:
    async with async_session_factory()() as session, deployment_tx(session, _REASON):
        await repo.set_guard(session, row.id)
        page = await media.chunk_page(session, project.id, watermark, CHUNK)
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
            await media.delete_tracks(session, project.id, keys)
            counts = _added(counts, tracks=len(keys), track_points=n_points)
        await repo.finish_chunk(session, project.id, row.id, counts, [])
    return repo.JobRow(row.id, row.project_id, row.state, dict(counts), row.pending_files), True


async def erase_track_chunks(
    project: ProjectRow, row: repo.JobRow, watermark: dt.datetime
) -> repo.JobRow:
    """Erase the library's GPX tracks trashed up to ``watermark``; resumable from the job's row (erased
    rows are gone, so each chunk reads from the start)."""
    more = True
    while more:
        row, more = await _track_chunk(project, row, watermark)
    return row


async def start_cache_reap(job_id: uuid.UUID) -> bool:
    """After the job's rows commit and videos went, start the library video cache job once: its
    ``reap_orphans`` removes the prepared-playback folder of every video with no row (the media workers
    own that kind's writes).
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
