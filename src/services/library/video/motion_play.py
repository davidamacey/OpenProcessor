"""``GET`` and ``POST {L}/photos/{image_id}/motion/playback``: how to play the clip of a Live or motion photo, and
starting a copy of it.

The clip is a member file of the photo, never a video of its own. Its stream facts were stored when it became a
member (``motion_clips``), so the plan is asked of the same rules and the same lifecycle as a video's
(:mod:`src.services.library.video.playback`, ``source='motion'``: Jellyfin's direct play, direct stream and
transcode) without an ExifTool call per request. A clip the browser opens as it is gets the member file route as
its url. A clip that needs a remux or a transcode is made on request (``POST``) or ahead (the prepare-ahead pass,
today's Live photos) as a prepared copy keyed by the still, and served by the video routes. A clip with no stored
facts is answered unavailable. The GET writes nothing and holds no database session across anything else.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.exceptions import RequestRejectedError
from src.domain.wire_ids import WireIdError, to_uuid
from src.schemas.curation.library_video import (
    MotionPlayback,
    PlaybackPlan,
    PlaybackQuery,
    PlaybackRequest,
)
from src.services.library.video import playback
from src.services.library.video.detail import probe_type


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from src.domain.video_codec import ProbeSpec


def _wanted(image_id: str) -> uuid.UUID:
    try:
        return to_uuid(image_id)
    except WireIdError as exc:
        raise RequestRejectedError(status_code=404, detail=f'image not found: {image_id}') from exc


def _motion(found: tuple[PlaybackPlan, list[ProbeSpec]] | None, image_id: str) -> MotionPlayback:
    if found is None:
        raise RequestRejectedError(status_code=404, detail='the photo has no motion clip')
    plan, specs = found
    return MotionPlayback(
        **plan.model_dump(), image_id=image_id, probe_types=[probe_type(s) for s in specs]
    )


async def plan(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: str,
    query: PlaybackQuery,
    *,
    transcode_on: bool,
) -> MotionPlayback:
    """How to play the photo's clip for what the browser answered yes to.

    Raises:
        RequestRejectedError: 404 for a photo this library does not hold or one with no clip.
        src.config.env.EnvError: a media setting is set to something unusable.
    """
    found = await playback.plan_with_probes(
        session_factory,
        project,
        _wanted(image_id),
        query,
        source='motion',
        transcode_on=transcode_on,
    )
    return _motion(found, image_id)


async def prepare(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: str,
    request: PlaybackRequest,
    *,
    transcode_on: bool,
) -> MotionPlayback:
    """Start or join the preparation of ``request.mode`` for the photo's clip and answer its plan.

    Raises:
        RequestRejectedError: 404 as for :func:`plan`; 503 or 422 when the job queue refuses the start.
    """
    found = await playback.prepare(
        session_factory,
        project,
        _wanted(image_id),
        request,
        source='motion',
        transcode_on=transcode_on,
    )
    return _motion(None if found is None else (found, []), image_id)


__all__ = ['plan', 'prepare']
