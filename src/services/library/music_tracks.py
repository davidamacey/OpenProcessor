"""The music of a library: its list, an upload, a delete and the default track of a memory.

A track is a file under ``projects/<slug>/library/music/`` (the rooted store) and a ``music_tracks`` row; its
beats are found once by the job ``library_music_analyse`` (``render/music_job.py``), so a track counts for a
suggestion or a render only once it is analysed. The starter set (``render/starter_tracks.json``: public-domain
recordings whose licence was read on the source page) is added to a library on first use: its rows are
inserted by the first list or suggestion, and the suggestion starts the analysis job that fetches each file
(size and SHA-1 checked, fail closed). A starter track cannot be deleted: it would come back on the next use.

An upload is streamed to the store in bounded chunks and refused past :data:`MAX_BYTES`; the row and the
job are inserted in one transaction, so a track is never listed without its analysis queued. The client's
file name is never used to store anything.
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
import uuid
from typing import TYPE_CHECKING, Final

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.project_context import current_project
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import music_tracks as tracks
from src.db.session import project_tx
from src.domain.memory_timeline import MusicSeed, music_credit
from src.domain.music_pick import TrackChoice, pick_track
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import MusicTrack, MusicTracks
from src.services.jobs.service import start_job
from src.services.library.render import music
from src.services.rejections import rejection
from src.services.system_capabilities import slideshow_render_status


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.storage.roots import RootedStore
    from src.db.repos.jobs import JobRow
    from src.schemas.curation.library_create import MusicTrackUpload

logger = logging.getLogger(__name__)

ANALYSE_KIND: Final = 'library_music_analyse'
ANALYSE_BATCH: Final = 20
"""The uploads one request queues at most."""
LICENCES: Final = ('own', 'public_domain', 'cc0', 'cc_by', 'other')
EXTENSIONS: Final = frozenset({'.mp3', '.m4a', '.aac', '.wav', '.flac', '.ogg', '.opus'})
MEDIA_TYPES: Final = {
    '.mp3': 'audio/mpeg',
    '.m4a': 'audio/mp4',
    '.aac': 'audio/aac',
    '.wav': 'audio/wav',
    '.flac': 'audio/flac',
    '.ogg': 'audio/ogg',
    '.opus': 'audio/ogg',
}
"""The ``Content-Type`` a stored track is served with, by the extension it was accepted under."""
MAX_BYTES: Final = 64 * 1024 * 1024
"""The largest music file an upload may hold (a 6 minute track at 320 kbit/s is about 15 MiB)."""
MAX_TRACKS: Final = tracks.MAX_TRACKS


class MusicTooLargeError(Exception):
    """An upload is larger than :data:`MAX_BYTES`."""


def to_wire(row: tracks.TrackRow) -> MusicTrack:
    """The served form of a track: ``analysed`` is whether its beats were found."""
    return _wire(row, bpm=row.bpm, analysed=row.analysed_at is not None)


def _wire(
    row: tracks.TrackRow | tracks.NewTrack, *, bpm: float | None, analysed: bool
) -> MusicTrack:
    return MusicTrack.model_validate(
        {
            'track_id': str(row.track_id),
            'title': row.title,
            'artist': row.artist,
            'licence': row.licence,
            'duration_s': row.duration_s,
            'bpm': bpm,
            'analysed': analysed,
            'mood': row.mood,
            'analysis_off': None if analysed else _analysis_off(),
        }
    )


def _analysis_off() -> str | None:
    """Why no worker analyses a track here (the worker is the slideshow renderer); ``None`` when one does."""
    renderer = slideshow_render_status()
    return None if renderer.available else renderer.words


def _store() -> RootedStore:
    try:
        return build_rooted_store(storage_root_paths())
    except RootNotConfiguredError:
        raise rejection(
            503, 'storage_unavailable', 'the store for music files is not configured'
        ) from None


def _track_uuid(track_id: str) -> uuid.UUID:
    parsed = parse_dashed(track_id)
    if parsed is None:
        raise rejection(404, 'not_found', f'no music track {track_id!r} in this library')
    return parsed


async def _analyse(session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID) -> bool:
    """Queue the analysis of a track; one already queued or running is left to finish, and nothing is
    queued where no worker would run it. ``False`` when the job queue did not take it."""
    if _analysis_off():
        return True
    try:
        await start_job(
            session, ANALYSE_KIND, project, params={'track_id': str(track_id)}, requested_by='api'
        )
    except RequestRejectedError as refused:
        if _queue_down(refused):
            logger.warning('music_analysis_not_queued track_id=%s', track_id)
            return False
        if refused.status_code != 409:
            raise
    return True


def _queue_down(refused: RequestRejectedError) -> bool:
    """Whether ``start_job`` could not reach the broker (the rows of the start are committed)."""
    return refused.status_code == 503 and refused.detail.get('error') == 'queue_unavailable'


async def ensure_starter(session: AsyncSession, project: uuid.UUID, *, analyse: bool) -> None:
    """Add the starter set to the library on first use; with ``analyse`` queue the analysis (which fetches
    the file) of every starter track that is not analysed, and of every upload never attempted. The session
    has no transaction."""
    slug = current_project().record.slug
    wanted = [
        tracks.NewTrack(
            track_id=uuid.uuid4(),
            title=t.title,
            artist=t.artist,
            mood=t.mood,
            licence=t.licence,
            licence_url=t.licence_url,
            attribution=None,
            storage_key=music.music_key(slug, t.file_name),
            duration_s=t.duration_s,
        )
        for t in music.starter_tracks()
    ]
    async with project_tx(session, project):
        await tracks.add_missing(session, project, wanted)
        rows = await tracks.list_all(session, project)
    if analyse:
        for row in rows:
            if row.analysed_at is None and music.starter_for_key(row.storage_key) is not None:
                await _analyse(session, project, row.track_id)
        await _analyse_waiting(session, project, rows)


async def _analyse_waiting(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[tracks.TrackRow]
) -> None:
    """Queue the uploads whose analysis never ran (stored while slideshow videos were off, or while
    the job queue was down), oldest first and :data:`ANALYSE_BATCH` at most, so that none waits past the
    queue's limit. One whose analysis ran and failed stays as it is: a broken file is not analysed for
    ever."""
    waiting = [
        r.track_id
        for r in rows
        if r.analysed_at is None
        and r.analysis_attempted_at is None
        and music.starter_for_key(r.storage_key) is None
    ]
    for track_id in waiting[:ANALYSE_BATCH]:
        if not await _analyse(session, project, track_id):
            return


async def list_tracks(session: AsyncSession, project: uuid.UUID) -> MusicTracks:
    """``GET {L}/music``: the library's tracks, oldest first, at most :data:`MAX_TRACKS`. An upload
    whose analysis never ran is queued now (where an analysis can run)."""
    await ensure_starter(session, project, analyse=False)
    async with project_tx(session, project):
        rows = await tracks.list_all(session, project)
    await _analyse_waiting(session, project, rows)
    return MusicTracks(tracks=[to_wire(r) for r in rows])


def _extension(fields: MusicTrackUpload, filename: str | None) -> str:
    """The file's extension; a 422 for a licence, an attribution or a file type the library refuses."""
    if fields.licence not in LICENCES:
        raise rejection(
            422,
            'validation_failed',
            f'licence is one of {", ".join(LICENCES)}, not {fields.licence!r}',  # uk-ok: names the field
        )
    if fields.licence == 'cc_by' and not (fields.attribution or '').strip():
        raise rejection(
            422,
            'validation_failed',
            'a track under cc_by needs its attribution (it goes on the end card)',
        )
    extension = posixpath.splitext(filename or '')[1].lower()
    if extension not in EXTENSIONS:
        raise rejection(
            422, 'validation_failed', f'send an audio file: {", ".join(sorted(EXTENSIONS))}'
        )
    return extension


async def _receive(stream: AsyncIterator[bytes], path: Path) -> int:
    """Write the stream to ``path`` in the order it comes, never holding more than a chunk; the bytes
    written. Raises :class:`MusicTooLargeError` past :data:`MAX_BYTES`."""
    size = 0
    handle = await asyncio.to_thread(path.open, 'wb')
    try:
        async for chunk in stream:
            size += len(chunk)
            if size > MAX_BYTES:
                raise MusicTooLargeError
            await asyncio.to_thread(handle.write, chunk)
    finally:
        await asyncio.to_thread(handle.close)
    return size


async def upload(
    session: AsyncSession,
    project: uuid.UUID,
    fields: MusicTrackUpload,
    *,
    filename: str | None,
    stream: AsyncIterator[bytes],
) -> MusicTrack:
    """``POST {L}/music``: store the file, insert the row and queue its analysis in one transaction (no
    analysis where slideshow videos are off: the served track says why).

    Raises:
        RequestRejectedError: 422 for a licence, an attribution or a file type the library refuses or
            an empty file, 413 ``music_too_large``, 409 ``music_library_full`` at :data:`MAX_TRACKS`,
            503 when the store is not configured.
    """
    extension = _extension(fields, filename)
    store = _store()
    track_id = uuid.uuid4()
    final = music.music_key(current_project().record.slug, f'{track_id}{extension}')
    part = f'{final}.part'
    path = store.reserve_path(part)
    row = tracks.NewTrack(
        track_id=track_id,
        title=fields.title,
        artist=fields.artist,
        mood=fields.mood,
        licence=fields.licence,
        licence_url=fields.licence_url,
        attribution=(fields.attribution or '').strip() or None,
        storage_key=final,
        duration_s=0.0,
    )

    async def insert(rows: AsyncSession, _job: JobRow | None = None) -> None:
        if not await tracks.add_if_room(rows, project, row):
            raise rejection(
                409, 'music_library_full', f'a library holds at most {MAX_TRACKS} music tracks'
            )

    try:
        try:
            size = await _receive(stream, path)
        except MusicTooLargeError:
            raise rejection(
                413, 'music_too_large', f'a music file is at most {MAX_BYTES // (1024 * 1024)} MiB'
            ) from None
        if size == 0:
            raise rejection(422, 'validation_failed', 'the music file is empty')
        await asyncio.to_thread(store.commit, part, final)
        if _analysis_off():
            async with project_tx(session, project):
                await insert(session)
        else:
            try:
                await start_job(
                    session,
                    ANALYSE_KIND,
                    project,
                    params={'track_id': str(track_id)},
                    requested_by='api',
                    with_rows=insert,
                )
            except RequestRejectedError as refused:
                if not _queue_down(refused):
                    raise
                # the track is stored; a later list queues its analysis
                logger.warning('music_analysis_not_queued track_id=%s', track_id)
    except BaseException:
        await asyncio.to_thread(store.delete_prefix, part)
        await asyncio.to_thread(store.delete_prefix, final)
        raise
    return _wire(row, bpm=None, analysed=False)


async def delete_track(session: AsyncSession, project: uuid.UUID, track_id: str) -> None:
    """``DELETE {L}/music/{track_id}``: the row, its file and its beats file. A render made with it keeps
    its own file; a timeline that still names it renders without music, or fails with ``music_missing``.

    Raises:
        RequestRejectedError: 404 for a track the library does not hold, 409 ``starter_track`` for a
            starter track.
    """
    wanted = _track_uuid(track_id)
    async with project_tx(session, project):
        found = await tracks.get(session, project, wanted)
        if found is None:
            raise rejection(404, 'not_found', f'no music track {track_id!r} in this library')
        if music.starter_for_key(found.storage_key) is not None:
            raise rejection(
                409, 'starter_track', 'a starter track stays in the library; pick another to use'
            )
        await tracks.delete(session, found.music_track_key)
    store = _store()
    for key in (found.storage_key, found.beats_key):
        if key is not None:
            await asyncio.to_thread(store.delete_prefix, key)


async def file_of(session: AsyncSession, project: uuid.UUID, track_id: str) -> tuple[Path, str]:
    """``GET {L}/music/{track_id}/audio``: the local path of a track's file and its media type.

    A starter track whose file is not fetched yet (its analysis job fetches it) queues that job and is
    answered 409 ``playable_not_ready``; the player asks again later. Where slideshow videos are off
    nothing would fetch it: 409 ``feature_off``.

    Raises:
        RequestRejectedError: 404 for a track the library does not hold or whose file is not in the
            store, 409 ``playable_not_ready`` while a starter file is being fetched, 503 when the store is
            not configured.
    """
    wanted = _track_uuid(track_id)
    async with project_tx(session, project):
        found = await tracks.get(session, project, wanted)
    if found is None:
        raise rejection(404, 'not_found', f'no music track {track_id!r} in this library')
    path = _store().local_path_for(found.storage_key)
    if not await asyncio.to_thread(path.is_file):
        if music.starter_for_key(found.storage_key) is not None:
            if why := _analysis_off():
                raise rejection(409, 'feature_off', why)
            await ensure_starter(session, project, analyse=True)
            raise rejection(
                409, 'playable_not_ready', 'the starter track is being fetched; try again soon'
            )
        raise rejection(
            404, 'not_found', f'the file of music track {track_id!r} is not in the store'
        )
    extension = posixpath.splitext(found.storage_key)[1].lower()
    return path, MEDIA_TYPES.get(extension, 'application/octet-stream')


def _default_among(
    rows: Sequence[tracks.TrackRow], mood: str | None, length_s: float
) -> tracks.TrackRow | None:
    """The default track among the analysed ``rows`` (``pick_track``)."""
    analysed = [r for r in rows if r.analysed_at is not None]
    choice = pick_track(
        [TrackChoice(r.music_track_key, r.mood, r.duration_s) for r in analysed], mood, length_s
    )
    return next(
        (r for r in analysed if choice and r.music_track_key == choice.music_track_key), None
    )


async def pick_for(
    session: AsyncSession, project: uuid.UUID, mood: str | None, length_s: float
) -> tracks.TrackRow | None:
    """The default track for a memory of ``mood`` and ``length_s`` seconds among the analysed tracks
    (``pick_track``), after the starter set is in the library; ``None`` when none is analysed yet. The
    first call of a library starts the analysis of the starter tracks."""
    await ensure_starter(session, project, analyse=True)
    async with project_tx(session, project):
        return _default_among(await tracks.list_all(session, project), mood, length_s)


async def default_seed(
    session: AsyncSession, project: uuid.UUID, mood: str | None, length_s: float
) -> MusicSeed | None:
    """The default track of a memory as the builder takes it: its id, its analysed beat grid and the credit
    its licence asks for (``None``: no track is analysed). Reads only, so a timeline that is served starts
    no job; the caller is inside the project's transaction. A beats file that cannot be read gives a seed
    with no beats: the track still plays and the cuts are by duration."""
    row = _default_among(await tracks.list_all(session, project), mood, length_s)
    if row is None:
        return None
    grid = (
        music.BeatGrid([], [])
        if row.beats_key is None
        else await asyncio.to_thread(music.read_grid, row.beats_key)
    )
    return MusicSeed(
        str(row.track_id),
        tuple(grid.beats),
        tuple(grid.downbeats),
        0.0,
        music_credit(row.title, row.artist, row.licence, row.attribution),
    )
