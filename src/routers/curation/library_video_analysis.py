"""Curation router sub-module: what is in a video (``{L}`` is ``/library`` under the bound project).

Chapter 14 adds its routes here, each by the lane that builds it (``INTERFACE.md`` section 11):

- ``POST {L}/videos/analyse``                 re-analyse the chosen videos (``JobRefWire``)
- ``GET  {L}/videos/{image_id}/moments``      ``VideoMoments``
- ``GET  {L}/videos/{image_id}/people``       ``VideoPeople``
- ``PUT  {L}/videos/{image_id}/trim``         ``VideoTrimEdit`` in, ``VideoDetail`` out
- ``POST {L}/videos/{image_id}/clip``         ``VideoClipRequest`` in, ``JobRefWire`` out (202)
- ``GET  {L}/videos/{image_id}/clip``         ``VideoClipState``
- ``GET  {L}/photos/{image_id}/motion/playback``  ``MotionPlayback``: how to play a Live or motion photo's clip

Thin adapters over services; every route needs a library project (409 ``project_not_library``)
and checks the locked folder where it resolves the video (``INTERFACE.md`` fact 19).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Query

from src.config.project_context import current_project_id
from src.db.session import async_session_factory
from src.routers.curation._common import router
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_video import MotionPlayback, PlaybackQuery
from src.services.library.scope import require_library
from src.services.library.video import motion_play, reanalyse


TAG = 'Library video analysis'
LIBRARY = [Depends(require_library)]


@router.post(
    '/library/videos/analyse',
    response_model=JobRefWire,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def analyse_videos(body: LibrarySelection) -> JobRefWire:
    """Analyse the chosen videos again: their analysis starts over (a frame with a face a person confirmed is
    kept and written again in place), the dispatcher queues them, and the answer is the first one's job. A video
    whose analysis is running is left alone; 422 when the selection has no video or more than 1,000."""
    return await reanalyse.start(current_project_id(), body)


@router.get(
    '/library/photos/{image_id}/motion/playback',
    response_model=MotionPlayback,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_motion_playback(
    image_id: str, query: Annotated[PlaybackQuery, Query()]
) -> MotionPlayback:
    """How to play the clip of a Live or motion photo for what the browser can play: the clip as it is (its url
    is the member file route), or the mode a copy of it would need, with a served sentence. Writes nothing.
    404 for a photo this library does not hold, one in the locked folder while it is shut, and one with no clip."""
    return await motion_play.plan(async_session_factory(), current_project_id(), image_id, query)
