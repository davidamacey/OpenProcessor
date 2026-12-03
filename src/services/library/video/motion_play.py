"""``GET {L}/photos/{image_id}/motion/playback``: how to play the clip of a Live or motion photo.

The clip is a member file of the photo, never a video of its own, so it has no stored stream facts: they are
read from the file by the front's ``tracks`` call (ExifTool, no frame decoded), then asked of the same rules
as a video (:func:`src.services.library.video.playback.choose`, Jellyfin's direct play, direct stream and
transcode). A clip the browser opens as it is gets the member file route as its url. A clip that needs a
remux or a transcode is answered with that mode and the state ``not_started`` and no url: the prepared
versions are rows of ``video_playables`` keyed by a ``library_videos`` row, which a member clip has not, so
nothing here starts or serves one. The plan writes nothing and holds no database session across the front.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.config.project_context import project_api_base
from src.config.queue import TaskQueues
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_photo_reads as reads, worker_liveness
from src.db.session import project_tx
from src.domain import video_keys
from src.domain.gps_track import StreamFacts
from src.domain.video_codec import VideoFacts
from src.domain.video_playback import Decision, Workers, state_note, unavailable_note
from src.domain.video_words import MOTION_WORDS
from src.schemas.curation.library_video import MotionPlayback, PlaybackQuery
from src.services.curation.image_serving import find_photo
from src.services.library.video import lifecycle, playback
from src.services.library.video.files import media_type_of


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

MOTION_ROLE: Final = 'motion'


def stream_facts(streams: StreamFacts, size_bytes: int) -> VideoFacts:
    """The facts the codec rules read, from what ``tracks`` read of the clip (as the scan stores them for a video)."""
    video, audio = streams.video, streams.audio
    return VideoFacts(
        container=streams.container,
        codec=None if video is None else video.fourcc,
        codec_string=None if video is None else video.codec_string,
        audio_codec=None if audio is None else audio.codec_string or audio.fourcc,
        bit_depth=None if video is None else video.bit_depth,
        transfer=None if video is None else video.transfer,
        width=streams.width,
        height=streams.height,
        rotation_deg=streams.rotation_deg,
        frame_rate=streams.frame_rate,
        size_bytes=size_bytes,
        duration_s=streams.duration_s,
    )


def _none(image_id: str, facts: VideoFacts, note: str) -> MotionPlayback:
    return MotionPlayback(
        mode='none',
        state='unavailable',
        media=None,
        url=None,
        mime=None,
        ready_s=None,
        duration_s=facts.duration_s,
        retry_after_s=None,
        can_retry=False,
        note=note,
        image_id=image_id,
    )


def plan_of(decision: Decision, facts: VideoFacts, image_id: str, name: str) -> MotionPlayback:
    """The wire plan of a decision for the clip ``name`` of the photo ``image_id``."""
    if decision.mode == 'none':
        reason = decision.reason or 'browser_cannot_play'
        return _none(image_id, facts, unavailable_note(reason, facts))
    if decision.mode == 'direct':
        return MotionPlayback(
            mode='direct',
            state='ready',
            media='video',
            url=f'{project_api_base()}/library/photos/{image_id}/files/{MOTION_ROLE}',
            mime=media_type_of(name),
            ready_s=None,
            duration_s=facts.duration_s,
            retry_after_s=None,
            can_retry=False,
            note=state_note('direct', 'ready'),
            image_id=image_id,
        )
    return MotionPlayback(
        mode=decision.mode,
        state='not_started',
        media=None,
        url=None,
        mime=None,
        ready_s=None,
        duration_s=facts.duration_s,
        retry_after_s=None,
        can_retry=False,
        note=MOTION_WORDS['needs_copy'],
        image_id=image_id,
    )


async def _read(
    session: AsyncSession, project: uuid.UUID, image_id: str
) -> tuple[tuple[str, int] | None, Workers]:
    """The photo's first motion file with its size, and the worker facts, in one short transaction."""
    photo = await find_photo(session, project, image_id)
    async with project_tx(session, project):
        files = await reads.photo_member_files(session, project, photo.photo_key)
        workers = Workers(
            remux=await worker_liveness.live_consumers(session, TaskQueues.MEDIA_REMUX) > 0,
            nvenc=await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvenc'),
        )
    clips = [(key, size) for role, key, size in files if role == MOTION_ROLE]
    return (clips[0] if clips else None), workers


async def plan(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: str,
    query: PlaybackQuery,
) -> MotionPlayback:
    """How to play the photo's clip for what the browser answered yes to.

    Raises:
        RequestRejectedError: 404 for a photo this library does not hold or one with no clip.
        src.config.env.EnvError: a media setting is set to something unusable.
    """
    async with session_factory() as session:
        clip, workers = await _read(session, project, image_id)
    if clip is None:
        raise RequestRejectedError(status_code=404, detail='the photo has no motion clip')
    key, size = clip
    answer = await get_photo_path_client().tracks(key, size)
    views = dict.fromkeys(video_keys.PREPARED_MODES, lifecycle.PlayableView('none'))
    if isinstance(answer, PhotoPathError):
        empty = stream_facts(StreamFacts(None, None, None, None, None, None, None, None), size)
        if answer.kind != 'not_found':
            return _none(image_id, empty, MOTION_WORDS['unreadable'])
        decision = playback.choose(empty, False, query.supported, query.failed, workers, views)
        return plan_of(decision, empty, image_id, key)
    facts = stream_facts(answer.streams, size)
    decision = playback.choose(facts, True, query.supported, query.failed, workers, views)
    return plan_of(decision, facts, image_id, key)


__all__ = ['plan', 'plan_of', 'stream_facts']
