"""Curation router sub-module: what is in a video (``{L}`` is ``/library`` under the bound project).

Chapter 14 adds its routes here, each by the lane that builds it (``INTERFACE.md`` section 11):

- ``POST {L}/videos/analyse``                 re-analyze the chosen videos with the tasks asked (``VideoAnalyseRequest`` in,
  ``VideoAnalyseStarted`` out)
- ``POST {L}/videos/analyse/preview``         what that would do, nothing written (``VideoAnalysePreview``)
- ``GET  {L}/videos/{image_id}/captions/{caption_id}.vtt``  one caption track as WebVTT
- ``POST {L}/videos/{image_id}/transcript/refresh``  read a transcript again, or send a failed one again (``JobRefWire``)
- ``GET  {L}/videos/{image_id}/moments``      ``VideoMoments``
- ``GET  {L}/videos/{image_id}/people``       ``VideoPeople``
- ``GET  {L}/videos/{image_id}/face_tracks``  ``VideoFaceTracks``: every face track, a person's or not (keyset pages)
- ``GET  {L}/videos/{image_id}/plates``       ``VideoPlates``: the plates read in the video, by track
- ``GET  {L}/videos/{image_id}/still``        the kept still of one frame (``t_ms``) as a JPEG
- ``PUT  {L}/videos/{image_id}/trim``         ``VideoTrimEdit`` in, ``VideoDetail`` out
- ``DELETE {L}/videos/{image_id}/trim``       ``VideoDetail`` out: the video plays whole again
- ``POST {L}/videos/{image_id}/clip``         ``VideoClipRequest`` in, ``JobRefWire`` out (202)
- ``GET  {L}/videos/{image_id}/clip``         ``VideoClipState``
- ``GET  {L}/videos/{image_id}/clip/file``    the saved copy, as a download
- ``GET  {L}/photos/{image_id}/motion/playback``  ``MotionPlayback``: how to play a Live or motion photo's clip
- ``POST {L}/photos/{image_id}/motion/playback``  ``PlaybackRequest`` in, ``MotionPlayback`` out: start its copy

Thin adapters over services; every route needs a library project (409 ``project_not_library``)
and checks the locked folder where it resolves the video (``INTERFACE.md`` fact 19).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import Depends, HTTPException, Query, Request, Response

from src.config.media import transcode_on
from src.config.project_context import current_project_id, project_api_base
from src.core.db_session import DbSessionDep
from src.core.job_start_key import JobStartKey
from src.core.store_response import store_response
from src.db.session import async_session_factory, project_tx
from src.routers._read_only import READ_ONLY_POST
from src.routers.curation._common import router
from src.routers.curation._cursor_params import CursorQ, cursor_refused
from src.routers.curation._library_ids import missing, wire_uuid
from src.routers.curation._search_params import (
    ready_text_tower,
    require_search_enabled,
    search_executor,
)
from src.routers.curation._server_settings_dep import ServerSettingsDep
from src.schemas.curation.config_common import ApiErrorResponse, JobRefWire
from src.schemas.curation.library_video import (
    MotionPlayback,
    PlaybackQuery,
    PlaybackRequest,
    VideoAnalysePreview,
    VideoAnalyseRequest,
    VideoAnalyseSkipped,
    VideoAnalyseStarted,
    VideoDetail,
)
from src.schemas.curation.library_video_analysis import (
    MAX_FACE_TRACKS_PER_PAGE,
    VideoClipRequest,
    VideoClipState,
    VideoFaceTracks,
    VideoMoments,
    VideoPeople,
    VideoTrimEdit,
)
from src.schemas.curation.library_video_plates import VideoPlates
from src.services.curation.list_cursor import CursorError
from src.services.library import search
from src.services.library.scope import require_library
from src.services.library.video import (
    captions,
    clip_job,
    motion_play,
    reanalyse,
    transcript_link,
    trims,
)
from src.services.library.video.detail import read_detail_for_route
from src.services.library.video.face_track_list import read_video_face_tracks
from src.services.library.video.people import read_video_people
from src.services.library.video.plates_view import kept_still, plates_of_video
from src.services.library.video.stills import still_reader


TAG = 'Library video analysis'
LIBRARY = [Depends(require_library)]


_ANALYSE_ERRORS: dict[int | str, dict[str, Any]] = {
    409: {'model': ApiErrorResponse},
    422: {'model': ApiErrorResponse},
}


@router.post(
    '/library/videos/analyse',
    response_model=VideoAnalyseStarted | VideoAnalyseSkipped,
    status_code=202,
    tags=[TAG],
    responses=_ANALYSE_ERRORS,
    dependencies=LIBRARY,
)
async def analyse_videos(
    body: VideoAnalyseRequest, response: Response, _job_key: JobStartKey = None
) -> VideoAnalyseStarted | VideoAnalyseSkipped:
    """Analyze videos again with the tasks asked for: the selection's (`selection`), or the library's analyzed videos
    that lack a stage (`missing_stage`, the backfill a Processing write offers). A `choice` is kept as each video's
    own (`{library_default: true}` clears it). Nothing stored is dropped when this answers: the new run drops the old
    results when its first window is stored, and every run keeps the stages already stored. The answer is the first
    video's job. 422 when the selection has no video, every chosen video is already waiting or being analyzed (it says
    how many), there are more than 1,000, or the choice breaks the rules (`processing_invalid`); 409
    `reanalysis_drops_outputs` (with the losses) while a run would replace or drop stored results and
    `confirm_losses` is false. A backfill (`missing_stage`) reads one page of 1,000 videos (`more_remain`: send it
    again); when every video it read would lose something it starts no job and answers 200 with `videos: 0` and the
    `skipped` losses."""
    answer = await reanalyse.start(current_project_id(), body)
    if isinstance(answer, VideoAnalyseSkipped):
        response.status_code = 200  # no job was started
    return answer


@router.post(
    '/library/videos/analyse/preview',
    response_model=VideoAnalysePreview,
    tags=[TAG],
    responses=_ANALYSE_ERRORS,
    openapi_extra=READ_ONLY_POST,
    dependencies=LIBRARY,
)
async def preview_analyse_videos(body: VideoAnalyseRequest) -> VideoAnalysePreview:
    """What `POST .../videos/analyse` would do with this body, nothing written: how many videos it would open and the
    stored results a run would still replace or drop. Same 422s."""
    return await reanalyse.preview(current_project_id(), body)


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


@router.get(
    '/library/videos/{image_id}/moments',
    response_model=VideoMoments,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_moments(
    request: Request,
    image_id: str,
    session: DbSessionDep,
    q: Annotated[str, Query(min_length=1, max_length=500, description='The words to find.')],
) -> VideoMoments:
    """Every span of this video the search of `q` matches (the picture, words shown in it, words in its
    captions), each with the second to open the player at. 404 for a video this library does not show the
    person (trash, locked folder, a hide rule)."""
    await require_search_enabled()
    try:
        found = await search.video_moments(
            session,
            current_project_id(),
            wire_uuid('video', image_id),
            q,
            search.TextEncoder(
                lambda space: ready_text_tower(request, 'the library search', space),
                search_executor(),
            ),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/photos/{image_id}/motion/playback',
    response_model=MotionPlayback,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_motion_playback(
    image_id: str, query: Annotated[PlaybackQuery, Query()], server: ServerSettingsDep
) -> MotionPlayback:
    """How to play the clip of a Live or motion photo for what the browser can play: the clip as it is (its url
    is the member file route), or the mode a copy of it would need, with a served sentence. Writes nothing.
    The facts of the clip were stored when it became a member, so nothing is read from the file here.
    404 for a photo this library does not hold, one in the locked folder while it is shut, and one with no clip."""
    return await motion_play.plan(
        async_session_factory(),
        current_project_id(),
        image_id,
        query,
        transcode_on=transcode_on(server.videos),
    )


@router.post(
    '/library/photos/{image_id}/motion/playback',
    response_model=MotionPlayback,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_motion_playback(
    image_id: str, body: PlaybackRequest, server: ServerSettingsDep
) -> MotionPlayback:
    """Start the preparation of a copy of a Live or motion photo's clip (`remux` or `transcode`), or join the
    one that is running (a repeat starts nothing new). The copy is served by the video routes under the still's id
    and counts against the cache bound like a video's. A mode the rules refuse answers the `none` plan and starts
    nothing. 404 as for the GET."""
    return await motion_play.prepare(
        async_session_factory(),
        current_project_id(),
        image_id,
        body,
        transcode_on=transcode_on(server.videos),
    )


@router.get(
    '/library/videos/{image_id}/people',
    response_model=VideoPeople,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_people_route(image_id: str, session: DbSessionDep) -> VideoPeople:
    """The people of one video with the spans of their face tracks, a person a hide rule names left out. A video
    not yet analyzed answers no one and says where its analysis stands; 404 for a video this library does not
    show (trashed, in the shut locked folder or unknown)."""
    project = current_project_id()
    async with project_tx(session, project):
        found = await read_video_people(session, project, wire_uuid('video', image_id))
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/videos/{image_id}/face_tracks',
    response_model=VideoFaceTracks,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_face_tracks_route(
    image_id: str,
    session: DbSessionDep,
    cursor: CursorQ = None,
    limit: Annotated[int, Query(ge=1, le=MAX_FACE_TRACKS_PER_PAGE)] = 50,
) -> VideoFaceTracks:
    """The face tracks of one video, a person's or not, by track number, a page at a time (`next_cursor` is
    null on the last page). A track whose exemplar sits in a person a hide rule names, or in a hidden person, is
    left out, and a video the view leaves out is not found. A video not yet analyzed answers no track and says
    where its analysis stands; 404 for a video this library does not show (trashed, in the shut locked folder
    or unknown); 400 `cursor_invalid`."""
    project = current_project_id()
    try:
        async with project_tx(session, project):
            found = await read_video_face_tracks(
                session, project, wire_uuid('video', image_id), cursor=cursor, limit=limit
            )
    except CursorError as exc:
        raise cursor_refused(exc) from exc
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/videos/{image_id}/plates',
    response_model=VideoPlates,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_plates(image_id: str, session: DbSessionDep) -> VideoPlates:
    """The plates read in this video, one row per vehicle track and reading: the text, how sure the readers are, the
    second the vehicle came into view (seek the player there) and the kept still the plate was read on. 400
    `plate_text_off` while plate reading is off; 404 for a video this library does not show."""
    project = current_project_id()
    async with project_tx(session, project):
        found = await plates_of_video(session, project, wire_uuid('video', image_id))
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/videos/{image_id}/still',
    response_class=Response,
    responses={200: {'content': {'image/jpeg': {}}, 'description': 'The kept still of the frame.'}},
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_still(
    image_id: str,
    session: DbSessionDep,
    t_ms: Annotated[
        int,
        Query(
            ge=0,
            le=86_400_000,
            description='The time of the frame in whole milliseconds, as `still_url` gives it.',
        ),
    ],
) -> Response:
    """The kept still of the frame at `t_ms` as a JPEG: the picture a plate of the video was read on. 400
    `plate_text_off` while plate reading is off; 404 for a video this library does not show and for a frame that
    has no kept still."""
    project = current_project_id()
    async with project_tx(session, project):
        jpeg = await kept_still(
            session, project, wire_uuid('video', image_id), t_ms, still_reader()
        )
    if jpeg is None:
        raise missing('video', image_id)
    return Response(
        jpeg, media_type='image/jpeg', headers={'Cache-Control': 'private, max-age=300'}
    )


@router.post(
    '/library/videos/{image_id}/transcript/refresh',
    response_model=JobRefWire,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def refresh_transcript(image_id: str, _job_key: JobStartKey = None) -> JobRefWire:
    """Read the video's transcript from OpenTranscribe now (the speakers may have been named there since), send
    the sound of a video whose transcript failed again, or send that of an analyzed video that was never sent. The
    answer is the job. 404 for a video this library does not serve (one in the trash or in the locked folder too);
    409 `transcript_busy` while the sound is being sent or waits for its analysis, the connection or a free place,
    and 409 `transcript_off`, `transcript_not_connected` or `transcript_no_audio` (with the served words) when
    there is nothing to do."""
    return await transcript_link.refresh(current_project_id(), wire_uuid('video', image_id))


async def _detail_or_missing(
    session: DbSessionDep, server: ServerSettingsDep, image_id: str
) -> VideoDetail:
    found = await read_detail_for_route(
        session,
        current_project_id(),
        wire_uuid('video', image_id),
        transcode_on=transcode_on(server.videos),
    )
    if found is None:
        raise missing('video', image_id)
    return found


@router.put(
    '/library/videos/{image_id}/trim',
    response_model=VideoDetail,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_video_trim(
    image_id: str, body: VideoTrimEdit, session: DbSessionDep, server: ServerSettingsDep
) -> VideoDetail:
    """Keep this part of the video; the original is never changed. The answer is the video with its trim.
    404 for a video this library does not show; 422 `video_trim_range` for a part outside the video or under a
    second; 409 `revision_conflict` when the trim changed since it was read (`expected_revision` is `0` while
    the video has none)."""
    if not await trims.set_trim(current_project_id(), wire_uuid('video', image_id), body):
        raise missing('video', image_id)
    return await _detail_or_missing(session, server, image_id)


@router.delete(
    '/library/videos/{image_id}/trim',
    response_model=VideoDetail,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def delete_video_trim(
    image_id: str, session: DbSessionDep, server: ServerSettingsDep
) -> VideoDetail:
    """Take the trim off, so the video plays whole again; a video with no trim is answered as it is. 404 for a
    video this library does not show."""
    if not await trims.clear_trim(current_project_id(), wire_uuid('video', image_id)):
        raise missing('video', image_id)
    return await _detail_or_missing(session, server, image_id)


@router.post(
    '/library/videos/{image_id}/clip',
    response_model=JobRefWire,
    status_code=202,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def post_video_clip(
    image_id: str, body: VideoClipRequest, _job_key: JobStartKey = None
) -> JobRefWire:
    """Save a copy of the video's trim or of its highlight as a new file; the original is never changed. The
    answer is the job. 404 for a video this library does not show; 409 `clip_no_trim` or `clip_no_highlight`
    when there is nothing to copy, and `job_busy` while a copy of this video is being made."""
    started = await clip_job.request_copy(current_project_id(), wire_uuid('video', image_id), body)
    if started is None:
        raise missing('video', image_id)
    return started


@router.get(
    '/library/videos/{image_id}/clip',
    response_model=VideoClipState,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_clip(image_id: str) -> VideoClipState:
    """Where the video's saved copy stands: none asked for, waiting, running, done (with the `file_url` to
    download) or failed, in served words. 404 for a video this library does not show."""
    found = await clip_job.copy_state(
        current_project_id(),
        wire_uuid('video', image_id),
        f'{project_api_base()}/library/videos/{image_id}/clip/file',
    )
    if found is None:
        raise missing('video', image_id)
    return found


@router.get(
    '/library/videos/{image_id}/clip/file',
    response_class=Response,
    responses={
        200: {'content': {'video/mp4': {}}, 'description': 'The saved copy, as a download.'}
    },
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_video_clip_file(image_id: str) -> Response:
    """The saved copy as an MP4 download. 404 for a video this library does not show and for one whose copy is
    not done."""
    stored = await clip_job.copy_file(current_project_id(), wire_uuid('video', image_id))
    if stored is None:
        raise missing('video', image_id)
    return store_response(stored)
