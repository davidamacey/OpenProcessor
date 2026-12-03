"""Curation router sub-module: what is in a video (``{L}`` is ``/library`` under the bound project).

Chapter 14 adds its routes here, each by the lane that builds it (``INTERFACE.md`` section 11):

- ``POST {L}/videos/analyse``                 re-analyse the chosen videos (``JobRefWire``)
- ``GET  {L}/videos/{image_id}/moments``      ``VideoMoments``
- ``GET  {L}/videos/{image_id}/people``       ``VideoPeople``
- ``PUT  {L}/videos/{image_id}/trim``         ``VideoTrimEdit`` in, ``VideoDetail`` out
- ``POST {L}/videos/{image_id}/clip``         ``VideoClipRequest`` in, ``JobRefWire`` out (202)
- ``GET  {L}/videos/{image_id}/clip``         ``VideoClipState``

Thin adapters over services; every route needs a library project (409 ``project_not_library``)
and checks the locked folder where it resolves the video (``INTERFACE.md`` fact 19).
"""

from __future__ import annotations

from fastapi import Depends

from src.config.project_context import current_project_id
from src.core.db_session import DbSessionDep
from src.db.session import project_tx
from src.routers.curation._common import router
from src.routers.curation._library_ids import missing, wire_uuid
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_video_analysis import VideoPeople
from src.services.library.scope import require_library
from src.services.library.video import reanalyse
from src.services.library.video.people import read_video_people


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
    '/library/videos/{image_id}/people',
    response_model=VideoPeople,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_people_route(image_id: str, session: DbSessionDep) -> VideoPeople:
    """The people of one video with the spans of their face tracks, a person a hide rule names left out. A video
    not yet analysed answers no one and says where its analysis stands; 404 for a video this library does not
    show (trashed, in the shut locked folder or unknown)."""
    project = current_project_id()
    async with project_tx(session, project):
        found = await read_video_people(session, project, wire_uuid('video', image_id))
    if found is None:
        raise missing('video', image_id)
    return found
