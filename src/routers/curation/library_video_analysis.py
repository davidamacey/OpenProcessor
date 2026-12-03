"""Curation router sub-module: what is in a video (``{L}`` is ``/library`` under the bound project).

Chapter 14 adds its routes here, each by the lane that builds it (``INTERFACE.md`` section 11):

- ``POST {L}/videos/analyse``                 re-analyse the chosen videos (``JobRefWire``)
- ``GET  {L}/videos/{image_id}/captions/{caption_id}.vtt``  one caption track as WebVTT
- ``GET  {L}/videos/{image_id}/moments``      ``VideoMoments``
- ``GET  {L}/videos/{image_id}/people``       ``VideoPeople``
- ``PUT  {L}/videos/{image_id}/trim``         ``VideoTrimEdit`` in, ``VideoDetail`` out
- ``POST {L}/videos/{image_id}/clip``         ``VideoClipRequest`` in, ``JobRefWire`` out (202)
- ``GET  {L}/videos/{image_id}/clip``         ``VideoClipState``

Thin adapters over services; every route needs a library project (409 ``project_not_library``)
and checks the locked folder where it resolves the video (``INTERFACE.md`` fact 19).
"""

from __future__ import annotations

from fastapi import Depends, Response

from src.config.project_context import current_project_id
from src.core.store_response import store_response
from src.db.session import async_session_factory
from src.routers.curation._common import router
from src.routers.curation._library_ids import missing, wire_uuid
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import LibrarySelection
from src.services.library.scope import require_library
from src.services.library.video import captions, reanalyse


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
    '/library/videos/{image_id}/captions/{caption_id}.vtt',
    response_class=Response,
    responses={
        200: {'content': {'text/vtt': {}}, 'description': 'The WebVTT file of one caption track.'}
    },
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_caption_track(image_id: str, caption_id: str) -> Response:
    """One caption track of a video as WebVTT (`text/vtt`), for the player's text track. 404 for a video this
    library does not hold, one in the trash or in the locked folder, and a track the video does not have."""
    stored = await captions.caption_file(
        async_session_factory(),
        current_project_id(),
        wire_uuid('video', image_id),
        wire_uuid('caption', caption_id),
    )
    if stored is None:
        raise missing('caption', caption_id)
    return store_response(stored)
