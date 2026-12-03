"""``GET`` and ``POST {L}/videos/{image_id}/playback``: how to play a video, and starting its preparation.

The decision is :func:`src.domain.video_playback.decide` (Jellyfin's direct play, direct stream and
transcode); this module reads what it needs in one short session, asks it, and maps the answer to
the wire plan. ``plan`` (the GET) writes nothing, so the read-only live tier can open a video page
and play a direct video. ``prepare`` (the POST) re-checks the same rules for the mode it was asked
for, starts or joins the preparation through ``lifecycle.prepare`` (idempotent: a repeat joins the
job) and records the play so the cache keeps what is being watched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.clients.storage.roots import build_rooted_store
from src.config.media import MediaSettings
from src.config.project_context import current_project_key, project_api_base
from src.config.queue import TaskQueues
from src.config.storage import storage_root_paths
from src.db.repos import library_video_reads as reads, worker_liveness
from src.db.session import project_tx
from src.domain import video_keys
from src.domain.video_codec import HLS_MIME, VideoFacts, probe_specs
from src.domain.video_playback import (
    PREFERENCE,
    Decision,
    Reason,
    Workers,
    decide,
    state_note,
    unavailable_note,
)
from src.schemas.curation.library_video import PlaybackPlan, PlaybackQuery, PlaybackRequest
from src.services.library.video import lifecycle
from src.services.library.video.detail import video_facts
from src.services.library.video.files import media_type_of
from src.services.library.video.transcode import INDEX_NAME


if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

KIND_OF: Final = {'remux': 'library_video_remux', 'transcode': 'library_video_transcode'}
REMUX_MIME: Final = 'video/mp4'
RETRY_AFTER_S: Final = 2
_STATE: Final = {
    'none': 'not_started',
    'preparing': 'preparing',
    'ready': 'ready',
    'failed': 'failed',
}


@dataclass(frozen=True)
class _World:
    """Everything one request reads: the video, a view of each prepared mode, the worker facts."""

    video: Mapping[str, Any]
    facts: VideoFacts
    views: Mapping[str, lifecycle.PlayableView]
    workers: Workers


async def _read(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, image_id: uuid.UUID
) -> _World | None:
    """Five statements, none per row: the video, its two prepared rows, the two worker facts
    (``worker_capabilities`` belongs to no project, so a project transaction reads it)."""
    async with session_factory() as session, project_tx(session, project):
        video = await reads.video_by_image_id(session, project, image_id)
        if video is None:
            return None
        views = {
            mode: await lifecycle.view(session, project, video['video_key'], mode)
            for mode in video_keys.PREPARED_MODES
        }
        workers = Workers(
            remux=await worker_liveness.live_consumers(session, TaskQueues.MEDIA_REMUX) > 0,
            nvenc=await worker_liveness.live_capable(session, TaskQueues.MEDIA_TRANSCODE, 'nvenc'),
        )
    return _World(video, video_facts(video), views, workers)


def choose(
    facts: VideoFacts,
    source_present: bool,
    supported: Collection[str],
    failed: Collection[str],
    workers: Workers,
    views: Mapping[str, lifecycle.PlayableView],
) -> Decision:
    """Ask the rules with what the server offers (a probe key it never served is ignored) and
    whether each prepared version fits the cache (one copy of the size rule, ``refuse_size``; a
    version that already exists is never refused for its size)."""
    transcode_on = MediaSettings.from_env().transcode == 'nvenc'
    offered = {spec.key for spec in probe_specs(facts, transcode_on)}
    cap = lifecycle.cache_cap_bytes()
    fits = {
        mode: view.state in ('preparing', 'ready') or not lifecycle.refuse_size(facts, mode, cap)
        for mode, view in views.items()
    }
    # A file with no stored container is offered no conversion, so a conversion the client names is
    # not a key the server never served: it is the refusal ``unsupported_input`` the rules give, in
    # the GET and the POST alike (the browser's inability would hide that the file is unreadable).
    unread = facts.container is None
    heard = [
        key
        for key in PREFERENCE
        if key in supported and (key in offered or (unread and key != 'original'))
    ]
    return decide(facts, source_present, heard, failed, workers, fits)


def _decision(world: _World, supported: Collection[str], failed: Collection[str]) -> Decision:
    return choose(
        world.facts,
        world.video['source_state'] == 'present',
        supported,
        failed,
        world.workers,
        world.views,
    )


def _url(image_id: uuid.UUID, tail: str) -> str:
    return f'{project_api_base()}/library/videos/{image_id}/{tail}'


def _unavailable(reason: Reason | None, world: _World) -> PlaybackPlan:
    return PlaybackPlan(
        mode='none',
        state='unavailable',
        media=None,
        url=None,
        mime=None,
        ready_s=None,
        duration_s=world.facts.duration_s,
        retry_after_s=None,
        can_retry=False,
        note=unavailable_note(reason or 'browser_cannot_play', world.facts),
    )


def _direct(world: _World, image_id: uuid.UUID) -> PlaybackPlan:
    return PlaybackPlan(
        mode='direct',
        state='ready',
        media='video',
        url=_url(image_id, 'file'),
        mime=media_type_of(str(world.video['path'])),
        ready_s=None,
        duration_s=world.facts.duration_s,
        retry_after_s=None,
        can_retry=False,
        note=state_note('direct', 'ready'),
    )


def _prepared(
    mode: str, view: lifecycle.PlayableView, world: _World, image_id: uuid.UUID
) -> PlaybackPlan:
    """The plan of a prepared mode from its row. A transcode is playable while it prepares once
    its first segment is ready (the playlist lists every segment from the first second)."""
    state = _STATE[view.state]
    if mode == 'remux':
        playable = state == 'ready'
        url, mime, media = _url(image_id, 'remux'), REMUX_MIME, 'video'
        ready_s = None
    else:
        playable = state == 'ready' or (state == 'preparing' and (view.ready_s or 0.0) > 0.0)
        url, mime, media = _url(image_id, f'hls/{INDEX_NAME}'), HLS_MIME, 'hls'
        ready_s = view.ready_s if state in ('preparing', 'ready') else None
    return PlaybackPlan(
        mode=mode,
        state=state,
        media=media,
        url=url if playable else None,
        mime=mime if playable else None,
        ready_s=ready_s,
        duration_s=world.facts.duration_s,
        retry_after_s=RETRY_AFTER_S if state == 'preparing' else None,
        can_retry=state == 'failed' and view.can_retry,
        note=state_note(
            mode,  # type: ignore[arg-type]
            state,  # type: ignore[arg-type]
            ready_s=view.ready_s,
            duration_s=world.facts.duration_s,
            failure=view.failure,
        ),
    )


def _plan_of(decision: Decision, world: _World, image_id: uuid.UUID) -> PlaybackPlan:
    if decision.mode == 'direct':
        return _direct(world, image_id)
    if decision.mode == 'none':
        return _unavailable(decision.reason, world)
    return _prepared(decision.mode, world.views[decision.mode], world, image_id)


async def plan(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    query: PlaybackQuery,
) -> PlaybackPlan | None:
    """The plan for what this browser can play, or ``None`` for a video this library does not hold.

    Raises:
        src.config.env.EnvError: a media setting is set to something unusable.
    """
    world = await _read(session_factory, project, image_id)
    if world is None:
        return None
    return _plan_of(_decision(world, query.supported, query.failed), world, image_id)


async def prepare(
    session_factory: async_sessionmaker[AsyncSession],
    project: uuid.UUID,
    image_id: uuid.UUID,
    request: PlaybackRequest,
) -> PlaybackPlan | None:
    """Start or join the preparation of ``request.mode`` and answer its plan; ``None`` for a video
    this library does not hold. A mode the rules refuse answers the ``none`` plan and starts nothing.

    Raises:
        src.core.exceptions.RequestRejectedError: the job queue refused the start (503, 422).
    """
    world = await _read(session_factory, project, image_id)
    if world is None:
        return None
    decision = _decision(world, [request.mode], [])
    if decision.mode != request.mode:
        return _plan_of(decision, world, image_id)
    source = lifecycle.PlayableSource(world.video['video_key'], image_id, world.facts)
    view = await lifecycle.prepare(
        session_factory,
        project,
        source,
        request.mode,
        KIND_OF[request.mode],
        project_key=current_project_key(),
        store=build_rooted_store(storage_root_paths()),
    )
    if view.refused:
        return _unavailable('too_large_for_cache', world)
    async with session_factory() as session, project_tx(session, project):
        await lifecycle.record_play(session, project, source.video_key, request.mode)
    return _prepared(request.mode, view, world, image_id)
