"""Curation router sub-module: a library's "create" phase (``{L}`` is ``/library`` of a project).

The memories (list, one memory, edit, take photos out, build), the slideshow timeline of a memory, the
library's music and the renders of a slideshow. Thin adapters over :mod:`src.services.library.memories`,
:mod:`src.services.library.timelines`, :mod:`src.services.library.music_tracks` and
:mod:`src.services.library.renders`; every route needs a library project (409 ``project_not_library``).
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Annotated

from fastapi import Depends, File, Form, Query, Response, UploadFile

from src.config.project_context import current_project_id
from src.core.cache_headers import UNKEYED_PRIVATE
from src.core.db_session import DbSessionDep
from src.core.disk_space import DISK_GUARD
from src.core.job_start_key import JobStartKey
from src.routers.curation._api_error import api_error, revision_conflict_error
from src.routers.curation._common import router
from src.routers.curation._range_send import SingleRangeFileResponse
from src.schemas.curation.config_common import JobRefWire
from src.schemas.curation.library_create import (
    Featured,
    Memories,
    MemoriesBuildRequest,
    MemoriesQuery,
    Memory,
    MemoryFromPromptRequest,
    MemoryPatch,
    MemoryPhotosRemoveRequest,
    MemoryRenders,
    MusicSuggested,
    MusicTrack,
    MusicTracks,
    MusicTrackUpload,
    Render,
    RenderRequest,
    RenderStarted,
)
from src.schemas.curation.library_timeline import MemoryTimeline, MemoryTimelineWrite
from src.schemas.curation.library_today import (
    MemoryCandidates,
    MemoryCandidatesQuery,
    MemoryPhotosAddRequest,
)
from src.services.curation.list_cursor import CursorError
from src.services.library import memory_music, music_tracks, renders, timelines
from src.services.library.memories import detail, edits, featured, from_prompt, job, refresh
from src.services.library.scope import require_library
from src.services.phone import titles as title_drafts
from src.services.record.human import RevisionConflictError


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

TAG = 'Library memories'
MUSIC_TAG = 'Library music and renders'
LIBRARY = [Depends(require_library)]
UPLOAD_CHUNK_BYTES = 1024 * 1024


@router.get('/library/memories', response_model=Memories, tags=[TAG], dependencies=LIBRARY)
async def list_memories(session: DbSessionDep, q: Annotated[MemoriesQuery, Query()]) -> Memories:
    """The memories, newest period first; `state`, `kind` and `stage` narrow the list (`stage` left out
    means the ready ones; `draft` lists what still collects photos). Each count and cover is of
    the photos the library's rules let a memory show now, and `total` counts only the memories that have
    at least one such photo. A memory in the page is marked seen (`is_new` is what it was before this
    call) unless `mark_seen` is false. `q` keeps the memories whose title has a word beginning with each typed
    word; `total` follows it, `kinds` stays the kinds of the whole list."""
    try:
        return await detail.list_memories(session, current_project_id(), q)
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.post('/library/memories/build', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY)
async def build_memories(session: DbSessionDep, body: MemoriesBuildRequest) -> JobRefWire:
    """Queue the memories build for `kinds` (all kinds when left out). 409 `memories_disabled` while the
    library setting `memories_enabled` is off; 409 `job_busy` while a build runs."""
    job_id = await job.start_build(session, current_project_id(), body.kinds)
    return JobRefWire(kind=job.JOB_KIND, kind_label=job.JOB_LABEL, id=job_id, label=job.JOB_LABEL)


@router.get(
    '/library/memories/{memory_id}', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def get_memory(session: DbSessionDep, memory_id: str) -> Memory:
    """One memory with its chapters and photos (404 for an unknown one, or one with no photo the
    library's rules let it show)."""
    return await detail.get_memory(session, current_project_id(), memory_id)


@router.patch(
    '/library/memories/{memory_id}', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def patch_memory(memory_id: str, body: MemoryPatch) -> Memory:
    """Rename or describe a memory, save it or dismiss it (`state`), as one operation `memory_edit` that
    undo takes back. 409 `revision_conflict` when `expected_revision` is behind."""
    try:
        return await edits.patch_memory(current_project_id(), memory_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc


@router.post(
    '/library/memories/{memory_id}/title_draft/use',
    response_model=Memory,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def use_title_draft(memory_id: str) -> Memory:
    """Make the title a phone drafted the memory's title, as the person's own edit (`memory_edit`, which undo
    takes back). 404 for an unknown memory or no offered draft; 409 `title_facts_changed` when the memory
    changed since the phone read it, `revision_conflict` when it changed meanwhile."""
    try:
        return await title_drafts.use(current_project_id(), memory_id)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc


@router.post(
    '/library/memories/{memory_id}/title_draft/dismiss',
    response_model=Memory,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def dismiss_title_draft(memory_id: str) -> Memory:
    """Turn the offered title draft down; the title stays. 404 for an unknown memory or no offered draft."""
    return await title_drafts.dismiss(current_project_id(), memory_id)


@router.post(
    '/library/memories/{memory_id}/ready', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def finish_memory_now(session: DbSessionDep, memory_id: str) -> Memory:
    """ "Finish now": a memory that still collects photos (`stage` `draft`) is ready at once. It stays
    ready for good, and a later build keeps it. 404 for an unknown memory."""
    return await refresh.finish_now(session, current_project_id(), memory_id)


@router.post(
    '/library/memories/{memory_id}/refresh',
    response_model=JobRefWire,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def refresh_memory(session: DbSessionDep, memory_id: str) -> JobRefWire:
    """Queue the refresh of one memory: it takes the photos that arrived since it was built, and keeps the
    person's title, note, removed and added photos and state. 404 for an unknown memory; 409 `job_busy`
    while a build runs; 409 `invalid_transition` when no candidate makes the memory any more."""
    job_id = await refresh.start(session, current_project_id(), memory_id)
    return JobRefWire(
        kind=refresh.JOB_KIND, kind_label=refresh.JOB_LABEL, id=job_id, label=refresh.JOB_LABEL
    )


@router.post(
    '/library/memories/{memory_id}/photos/remove',
    response_model=Memory,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def remove_memory_photos(memory_id: str, body: MemoryPhotosRemoveRequest) -> Memory:
    """Take photos out of a memory, as one operation `memory_photos_remove` that undo takes back. A
    photo that is not in the memory is left alone; a rebuild never puts a removed photo back."""
    return await edits.remove_photos(current_project_id(), memory_id, body)


@router.post(
    '/library/memories/{memory_id}/photos', response_model=Memory, tags=[TAG], dependencies=LIBRARY
)
async def add_memory_photos(memory_id: str, body: MemoryPhotosAddRequest) -> Memory:
    """Put photos into a memory, as one operation `memory_photos_add` that undo takes back. A photo that is
    already in it is left alone; one taken out earlier comes back. A photo you add stays in the memory
    though it looks like a screenshot or a document, or is blurry; it is still never shown while it is in the
    trash, hidden, or left out by an exclusion rule."""
    return await edits.add_photos(current_project_id(), memory_id, body)


@router.get(
    '/library/memories/{memory_id}/candidates',
    response_model=MemoryCandidates,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_memory_candidates(
    session: DbSessionDep, memory_id: str, page: Annotated[MemoryCandidatesQuery, Query()]
) -> MemoryCandidates:
    """The photos of the memory's own period (the days of its photos, for a memory with no one period) that it
    does not hold, newest first, paged; a utility photo is listed with the served mark. 404 for an unknown
    memory."""
    try:
        return await detail.candidates(
            session, current_project_id(), memory_id, page.cursor, page.limit
        )
    except CursorError as exc:
        raise api_error(400, 'cursor_invalid', str(exc)) from exc


@router.get(
    '/library/memories/{memory_id}/timeline',
    response_model=MemoryTimeline,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def get_memory_timeline(session: DbSessionDep, memory_id: str) -> MemoryTimeline:
    """The slideshow timeline of a memory with the `revision` to edit against: the person's saved
    edit, or (revision 0) one built from the memory's photos. A shot whose photo a memory may not hold
    now (an exclusion rule, a utility photo, the trash, hidden, archived, not processed, too blurry, or
    under the top of a stack) is not served."""
    return await timelines.get_timeline(session, current_project_id(), memory_id)


@router.put(
    '/library/memories/{memory_id}/timeline',
    response_model=MemoryTimeline,
    tags=[TAG],
    dependencies=LIBRARY,
)
async def put_memory_timeline(memory_id: str, body: MemoryTimelineWrite) -> MemoryTimeline:
    """Save the person's timeline, as one operation `memory_timeline_edit` that undo takes back.
    409 `revision_conflict` when `expected_revision` is not the timeline's revision; 422 when a
    photo is not in the library or a memory may not hold it (the same rules as `GET`)."""
    try:
        return await timelines.put_timeline(current_project_id(), memory_id, body)
    except RevisionConflictError as exc:
        raise revision_conflict_error(memory_id, exc.actual) from exc


@router.get(
    '/library/memories/{memory_id}/music/suggested',
    response_model=MusicSuggested,
    tags=[MUSIC_TAG],
    dependencies=LIBRARY,
)
async def get_suggested_music(session: DbSessionDep, memory_id: str) -> MusicSuggested:
    """The track a render of the memory uses when none is chosen: the analyzed track whose mood is the
    memory's (else one with no mood) and whose length is closest to the timeline's. The first call of a
    library adds the starter tracks and starts their analysis, so `track` is null until one is analyzed.
    404 for a memory the library does not hold."""
    return await memory_music.suggested(session, current_project_id(), memory_id)


@router.get('/library/music', response_model=MusicTracks, tags=[MUSIC_TAG], dependencies=LIBRARY)
async def list_music(session: DbSessionDep) -> MusicTracks:
    """The library's music tracks, oldest first (at most 500), starter tracks included (added on first
    use). `analysed` is true once the beats are found."""
    return await music_tracks.list_tracks(session, current_project_id())


@router.post(
    '/library/music',
    response_model=MusicTrack,
    status_code=201,
    tags=[MUSIC_TAG],
    dependencies=[*LIBRARY, DISK_GUARD],
)
async def upload_music(
    session: DbSessionDep,
    file: Annotated[
        UploadFile, File(description='The audio file (mp3, m4a, aac, wav, flac, ogg, opus).')
    ],
    fields: Annotated[MusicTrackUpload, Form()],
) -> MusicTrack:
    """Add a track with its license (`own`, `public_domain`, `cc0`, `cc_by` or `other`; `cc_by` needs
    `attribution`, which goes on the end card). The file is stored at once and its beats are found by a
    job (`analysed` is false until it ends). Where slideshow videos are off the track is stored, no job
    runs and `analysis_off` says why. 413 `music_too_large` past 64 MiB, 409 `music_library_full`
    at 500 tracks, 422 for a license, a file type or an empty file the library refuses."""

    async def stream() -> AsyncIterator[bytes]:
        while chunk := await file.read(UPLOAD_CHUNK_BYTES):
            yield chunk

    return await music_tracks.upload(
        session, current_project_id(), fields, filename=file.filename, stream=stream()
    )


@router.get(
    '/library/music/{track_id}/audio',
    response_class=Response,
    tags=[MUSIC_TAG],
    dependencies=LIBRARY,
    responses={
        206: {'description': 'the bytes of the `Range` asked for'},
        409: {
            'description': 'a starter track is still being fetched (`playable_not_ready`), or cannot be '
            'because slideshow videos are off (`feature_off`)'
        },
    },
)
async def get_music_audio(session: DbSessionDep, track_id: str) -> Response:
    """The track's audio file with byte ranges (`206` for a `Range` request, `416` past the end), so a
    browser can seek and Safari can play it. No database session is open while the file streams. 404 for a
    track the library does not hold."""
    path, media_type = await music_tracks.file_of(session, current_project_id(), track_id)
    return SingleRangeFileResponse(
        path,
        media_type=media_type,
        content_disposition_type='inline',
        headers={'Cache-Control': UNKEYED_PRIVATE},
    )


@router.delete(
    '/library/music/{track_id}',
    status_code=204,
    response_class=Response,
    tags=[MUSIC_TAG],
    dependencies=LIBRARY,
)
async def delete_music(session: DbSessionDep, track_id: str) -> Response:
    """Delete a track and its files. A render already made keeps its file. 409 `starter_track` for a
    starter track; 404 for a track the library does not hold."""
    await music_tracks.delete_track(session, current_project_id(), track_id)
    return Response(status_code=204)


@router.post(
    '/library/memories/{memory_id}/renders',
    response_model=RenderStarted,
    status_code=202,
    tags=[MUSIC_TAG],
    dependencies=[*LIBRARY, DISK_GUARD],
)
async def start_render(
    session: DbSessionDep, memory_id: str, body: RenderRequest, _job_key: JobStartKey = None
) -> RenderStarted:
    """Render the memory's slideshow to an MP4 for `preset`. It starts from the timeline `GET .../timeline`
    serves now (the shots the rules leave out are dropped again when the job runs); with no track chosen it
    uses the suggested one (`length` stands in for the timeline's length when picking it), and a track whose
    license asks for a credit puts it on the end card. Answers the render and its job; poll `GET {L}/renders/{render_id}`.
    404 for a memory the library does not hold, 422 when none of its photos may be shown now, 409
    `feature_off` (the message says what to install) when slideshow videos are off on this server."""
    return await renders.start(session, current_project_id(), memory_id, body)


@router.get(
    '/library/memories/{memory_id}/renders',
    response_model=MemoryRenders,
    tags=[MUSIC_TAG],
    dependencies=LIBRARY,
)
async def list_memory_renders(session: DbSessionDep, memory_id: str) -> MemoryRenders:
    """The videos made of the memory, newest first (at most 20), so a finished one is found from any
    device. Each reads as `GET {L}/renders/{render_id}` serves it now, with its `preset` and the `job_id`
    that made it. 404 for a memory the library does not hold."""
    return await renders.of_memory(session, current_project_id(), memory_id)


@router.get(
    '/library/renders/{render_id}', response_model=Render, tags=[MUSIC_TAG], dependencies=LIBRARY
)
async def get_render(session: DbSessionDep, render_id: str) -> Render:
    """A render with its `status`, the `encoder` that ran (`hardware` or `cpu`; null until the job starts)
    and, once `done`, the `file_url`. The rules are applied as they stand now: a render that holds a photo
    that is no longer eligible reads `stale` with no `file_url`. 404 for a render the library does not hold."""
    return await renders.get(session, current_project_id(), render_id)


@router.get(
    '/library/renders/{render_id}/file',
    response_class=Response,
    tags=[MUSIC_TAG],
    dependencies=LIBRARY,
    responses={
        409: {'description': 'the render has not finished, or failed (`render_not_ready`)'},
        410: {
            'description': 'a photo of the render is no longer eligible, or its file was swept '
            '(`render_stale`); the sweep is queued'
        },
    },
)
async def get_render_file(session: DbSessionDep, render_id: str) -> Response:
    """The MP4 with byte ranges (`206` for a `Range` request, `416` past the end). No database session is
    open while the file streams. 410 `render_stale` when a photo of the render is no longer eligible: the
    file is not served and the sweep that deletes it is queued."""
    path = await renders.file_of(session, current_project_id(), render_id)
    if not await asyncio.to_thread(path.is_file):
        raise api_error(404, 'not_found', f'the file of render {render_id!r} is not in the store')
    return SingleRangeFileResponse(
        path,
        media_type='video/mp4',
        filename=f'{render_id}.mp4',
        content_disposition_type='inline',
        headers={'Cache-Control': 'private, no-store'},
    )


@router.post(
    '/library/memories/from_prompt', response_model=JobRefWire, tags=[TAG], dependencies=LIBRARY
)
async def memory_from_prompt(session: DbSessionDep, body: MemoryFromPromptRequest) -> JobRefWire:
    """Make a memory from a few words ("the beach in summer"): the job `library_memory_from_prompt` finds
    the photos whose meaning is nearest to the words, inside the library's rules, with `length` setting how
    many (`short`, `standard`, `long`). When the project has an active VLM endpoint it is also asked, with
    the words only and never a picture, for a filter rule; without one, or when its answer does not follow
    the rule schema, the meaning of the words alone is used. The job's result names the new memory
    (`memory_id`) or says why there is none (`skipped`). 409 `memories_disabled` while the library's
    memories are off."""
    job_id = await from_prompt.start(session, current_project_id(), body)
    return JobRefWire(
        kind=from_prompt.JOB_KIND,
        kind_label=from_prompt.JOB_LABEL,
        id=job_id,
        label=from_prompt.JOB_LABEL,
    )


@router.get('/library/featured', response_model=Featured, tags=[TAG], dependencies=LIBRARY)
async def get_featured(session: DbSessionDep) -> Featured:
    """The photos featured today: up to six from earlier years, none shown in the last 90 days. They are
    picked once a day by the job `library_featured_build` (after the nightly memories build) and checked
    against the library's rules again at every read, so a photo a rule now leaves out, a receipt or other
    utility photo, or one that was trashed, hidden or archived is not served. Empty until the first pick;
    `years_ago` is the whole years between the photo's year and this one."""
    return await featured.get_featured(session, current_project_id())
