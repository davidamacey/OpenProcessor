"""The renders of a slideshow as the routes serve them: start one, read one, find its file.

A render starts from the timeline ``GET {L}/memories/{memory_id}/timeline`` serves now, framed for the
requested preset. With no track chosen it gets the default one (``pick_track`` over the analysed tracks,
by the memory's mood and the requested or the timeline's length), and the end card carries the credit its
licence asks for. The timeline is frozen on the render row, and the job ``library_render`` drops again any
shot that is not eligible when it runs. A render obeys the rules when it is served too: ``status`` reads
``stale`` and ``file_url`` is null for a render that holds a photo the rules no longer allow, and the file
route answers ``410 render_stale`` and queues ``library_render_sweep``, which deletes the file.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.project_context import project_api_base
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import music_tracks, renders
from src.db.repos.entities import lock_entities
from src.db.session import async_session_factory, project_tx
from src.domain.memory_timeline import Timeline, music_credit
from src.domain.music_pick import LENGTH_S, with_credit, with_default_music
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import (
    MemoryRender,
    MemoryRenders,
    Render,
    RenderRequest,
    RenderStarted,
)
from src.services.jobs.service import start_job
from src.services.library import music_tracks as music_service, timelines
from src.services.library.memories.detail import not_found
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.served_row import served_row
from src.services.library.render import stale
from src.services.rejections import rejection
from src.services.system_capabilities import slideshow_render_status


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.jobs import JobRow

RENDER_KIND: Final = 'library_render'
SWEEP_KIND: Final = 'library_render_sweep'
MEMORY_RENDERS_MAX: Final = 20
STALE_MESSAGE: Final = 'A photo of this render is no longer eligible.'


def _render_uuid(render_id: str) -> uuid.UUID:
    parsed = parse_dashed(render_id)
    if parsed is None:
        raise rejection(404, 'not_found', f'no render {render_id!r} in this library')
    return parsed


async def _track_of(
    session: AsyncSession,
    project: uuid.UUID,
    timeline: Timeline,
    mood: str | None,
    length: str | None,
) -> music_tracks.TrackRow | None:
    """The track of the render: the one the timeline names, else the default pick (``None``: silent)."""
    if timeline.music is not None:
        wanted = parse_dashed(timeline.music.track_id)
        if wanted is None:
            return None
        async with project_tx(session, project):
            return await music_tracks.get(session, project, wanted)
    length_s = (
        LENGTH_S[length]
        if length
        else max((s.start_s + s.duration_s for s in timeline.items), default=0.0)
    )
    return await music_service.pick_for(session, project, mood, length_s)


async def start(
    session: AsyncSession, project: uuid.UUID, memory_id: str, body: RenderRequest
) -> RenderStarted:
    """``POST {L}/memories/{memory_id}/renders``: freeze the timeline and queue the render.

    Raises:
        RequestRejectedError: 409 ``feature_off`` when slideshow videos are off on this deployment, 404
            for a memory the library does not hold, 422 when no photo of the memory may be shown now.
    """
    renderer = slideshow_render_status()
    if not renderer.available:
        raise rejection(409, 'feature_off', renderer.words)
    timeline, entity_key = await timelines.timeline_for_render(
        session, project, memory_id, body.preset, body.length
    )
    if not timeline.items:
        raise rejection(
            422, 'validation_failed', 'no photo of this memory may be shown in a slideshow now'
        )
    memory = await served_row(session, project, uuid.UUID(memory_id))
    track = await _track_of(
        session, project, timeline, None if memory is None else memory.mood, body.length
    )
    if track is not None:
        chosen = timeline if timeline.music else with_default_music(timeline, str(track.track_id))
        timeline = with_credit(
            chosen, music_credit(track.title, track.artist, track.licence, track.attribution)
        )
    render_id = uuid.uuid4()
    frozen = json.dumps(timeline.as_document(), separators=(',', ':'))

    async def insert(rows: AsyncSession, job: JobRow) -> None:
        # the memory may have been cleaned since its timeline was read: hold it, or answer 404
        if not await lock_entities(rows, [entity_key]):
            raise not_found(memory_id)
        await renders.insert_queued(
            rows,
            project,
            render_id=render_id,
            memory_entity_key=entity_key,
            timeline=frozen,
            preset=body.preset,
            music_track_key=None if track is None else track.music_track_key,
            n_photos=len(timeline.items),
            job_id=job.id,
        )

    started = await start_job(
        session,
        RENDER_KIND,
        project,
        params={'render_id': str(render_id)},
        requested_by='api',
        with_rows=insert,
    )
    return RenderStarted(render_id=str(render_id), job_id=str(started.job.id))


async def _view(
    session: AsyncSession, project: uuid.UUID, render_id: str
) -> tuple[uuid.UUID, renders.RenderView]:
    wanted = _render_uuid(render_id)
    async with project_tx(session, project):
        view = await renders.view(session, project, wanted)
    if view is None:
        raise rejection(404, 'not_found', f'no render {render_id!r} in this library')
    return wanted, view


async def _stale_keys(
    session: AsyncSession, project: uuid.UUID, views: Sequence[renders.RenderView]
) -> set[int]:
    """The done renders among ``views`` that still have their file and hold a photo the rules no longer allow."""
    files = [
        renders.RenderFile(v.render_key, v.n_photos, v.output_key)
        for v in views
        if v.status == 'done' and v.file_deleted_at is None and v.output_key is not None
    ]
    if not files:
        return set()
    e = await eligibility(session, project)
    async with project_tx(session, project):
        return await stale.stale_render_keys(session, project, e, files)


def _fields(view: renders.RenderView, render_id: uuid.UUID, stale_keys: set[int]) -> dict[str, Any]:
    stale_now = view.render_key in stale_keys or view.file_deleted_at is not None
    status = 'stale' if stale_now else view.status
    url = f'{project_api_base()}/library/renders/{render_id}/file' if status == 'done' else None
    return {
        'render_id': str(render_id),
        'status': status,
        'duration_s': view.duration_s,
        'size_bytes': view.size_bytes,
        'file_url': url,
        'encoder': view.encoder,
        'created_at': view.created_at.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }


async def get(session: AsyncSession, project: uuid.UUID, render_id: str) -> Render:
    """``GET {L}/renders/{render_id}``: the render as the rules stand now.

    Raises:
        RequestRejectedError: 404 for a render the library does not hold.
    """
    wanted, view = await _view(session, project, render_id)
    return Render.model_validate(_fields(view, wanted, await _stale_keys(session, project, [view])))


async def of_memory(session: AsyncSession, project: uuid.UUID, memory_id: str) -> MemoryRenders:
    """``GET {L}/memories/{memory_id}/renders``: the memory's newest renders as the rules stand now.

    Raises:
        RequestRejectedError: 404 for a memory the library does not hold or may not serve.
    """
    wanted = parse_dashed(memory_id)
    memory = None if wanted is None else await served_row(session, project, wanted)
    if memory is None:
        raise not_found(memory_id)
    async with project_tx(session, project):
        found = await renders.of_memory(session, project, memory.entity_key, MEMORY_RENDERS_MAX)
    gone = await _stale_keys(session, project, [r.view for r in found])
    return MemoryRenders(
        renders=[
            MemoryRender.model_validate(
                {
                    **_fields(r.view, r.render_id, gone),
                    'preset': r.preset,
                    'job_id': None if r.job_id is None else str(r.job_id),
                }
            )
            for r in found
        ]
    )


async def _queue_sweep(project: uuid.UUID) -> None:
    """Start the sweep that deletes stale files; one already queued or running is enough."""
    async with async_session_factory()() as session:
        try:
            await start_job(session, SWEEP_KIND, project, requested_by='api')
        except RequestRejectedError as busy:
            if busy.status_code != 409:
                raise


async def file_of(session: AsyncSession, project: uuid.UUID, render_id: str) -> Path:
    """The local path of a render's file.

    A render that holds a photo the rules no longer allow queues the sweep (which deletes the file and
    records the status) and is refused.

    Raises:
        RequestRejectedError: 404 for a render the library does not hold, 409 ``render_not_ready`` while
            it has not finished or after it failed, 410 ``render_stale`` for a stale render or one whose
            file was swept.
    """
    _wanted, view = await _view(session, project, render_id)
    if view.status in ('queued', 'running', 'failed'):
        raise rejection(409, 'render_not_ready', f'the render is {view.status}: there is no file')
    if view.status == 'stale' or view.file_deleted_at is not None or view.output_key is None:
        raise rejection(410, 'render_stale', STALE_MESSAGE)
    if await _stale_keys(session, project, [view]):
        await _queue_sweep(project)
        raise rejection(410, 'render_stale', STALE_MESSAGE)
    try:
        path = build_rooted_store(storage_root_paths()).local_path_for(view.output_key)
    except (RootNotConfiguredError, ValueError):
        raise rejection(410, 'render_stale', 'the render file is gone') from None
    return path
