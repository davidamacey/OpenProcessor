"""The body of job kind ``library_music_analyse``: find the beats of one track, once.

A track of the starter set whose file is not stored yet is fetched first (``music.fetch_starter``
checks it against the manifest). The result is a beats file next to the audio and three columns of the
track row (``bpm``, ``duration_s``, ``beats_key`` with ``analysed_at``).
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import music_tracks
from src.domain.job_failure import JobFailedError
from src.services.library.render import beats, music


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext

BEATS_SUFFIX: Final = '.beats.json'

#: The closed reasons a failed analysis stores; the text is for the job log.
SENTENCES: Final = {
    'starter_unavailable': 'the starter track could not be fetched',
    'source_unreadable': 'the music file could not be read',
    'unsupported_audio': 'the music file is not audio the server can read',
    'model_unavailable': 'the beat model is not in this image',
    'encoder_unavailable': 'the render service cannot decode audio here',
    'timeout': 'analyzing the music took too long',
}


def _failure(reason: str, detail: str = '') -> JobFailedError:
    return JobFailedError(reason, f'{SENTENCES[reason]}{": " + detail if detail else ""}')


def _beats_name(storage_key: str) -> str:
    stem = storage_key.rsplit('/', 1)[-1].rsplit('.', 1)[0]
    return f'{stem}{BEATS_SUFFIX}'


async def run(ctx: JobContext) -> dict[str, Any]:
    """Analyse the track named by ``params['track_id']`` in the job's project."""
    if ctx.project_id is None or ctx.project_slug is None:
        raise ValueError('a music track belongs to a project')
    track_id = uuid.UUID(str(ctx.params['track_id']))
    async with ctx.session() as session:
        track = await music_tracks.file_of(session, ctx.project_id, track_id)
        await music_tracks.mark_analysis_attempted(session, ctx.project_id, track_id)
    if track is None:
        return {'skipped': 'the track was deleted'}
    store = build_rooted_store(storage_root_paths())
    starter = music.starter_for_key(track.storage_key)
    try:
        if starter is not None and not store.exists(track.storage_key):
            await asyncio.to_thread(music.fetch_starter, starter, store, track.storage_key)
        path = store.local_path_for(track.storage_key)
    except music.StarterFetchError as exc:
        raise _failure('starter_unavailable', str(exc)) from None
    except (RootNotConfiguredError, ValueError, OSError):
        raise _failure('source_unreadable') from None
    if not path.is_file():
        raise _failure('source_unreadable')
    try:
        analysis = await asyncio.to_thread(beats.analyse, path, beats.beat_this_tracker())
    except beats.AnalysisError as exc:
        raise _failure(exc.reason, str(exc)) from None
    beats_key = music.music_key(ctx.project_slug, _beats_name(track.storage_key))
    body = json.dumps(analysis.document(), separators=(',', ':')).encode()
    await asyncio.to_thread(store.write_atomic, beats_key, body)
    async with ctx.session() as session:
        stored = await music_tracks.set_analysis(
            session,
            track.music_track_key,
            bpm=analysis.bpm,
            duration_s=analysis.duration_s,
            beats_key=beats_key,
        )
    if not stored:
        await asyncio.to_thread(store.delete_prefix, beats_key)
        return {'skipped': 'the track was deleted while it was analyzed'}
    return {'bpm': analysis.bpm, 'beats': len(analysis.beats), 'duration_s': analysis.duration_s}
