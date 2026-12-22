"""The slideshow timeline of a memory: served as the rules of the library stand, stored as a person's edit.

``GET`` answers the person's stored edit (``memory_timelines``, revision from the count of its
``memory_timeline_set`` claims), or, before any edit, a timeline built on read from the memory's photos
at revision 0 (pure code: :mod:`src.domain.memory_timeline` and :mod:`src.domain.framing`; no picture
is opened). The stored timeline is the person's and is not trusted: every read applies the one
eligibility of the memories engine as the library's rules stand now
(:func:`~src.services.library.memories.eligibility.eligibility`, INTERFACE sections 7 and 12), leaves out
a shot whose photo is no longer eligible (a rule covers it, it is a utility photo, in the trash, hidden,
archived, not processed, too blurry, under the top of its stack, or gone), and frames the rest again for
the shots the person has not set (``reframe_after_drop``); the stored row is not changed.

The motion of a timeline built on read, and of the shots a person has not set, is the motion plan
(``src.domain.motion_plan``) in the style of the memory's mood, seeded by the memory's id, so the same memory
is planned the same way on every read.

``PUT`` is one library operation (``memory_timeline_edit``) carrying one ``memory_timeline_set`` claim,
so the gallery's undo brings the previous timeline back. The revision is the timeline's own, compared
under the memory's row lock, never ``entity_state.revision``; a photo that is not eligible refuses the
whole write (422).

A timeline built on read has its track decided first: the default pick for the memory's mood and the
length it would run (``music_tracks.default_seed``, analysed tracks only, no job started by a read). The
track's beat grid goes into ``build_timeline``, so the cuts land on beats, and the timeline carries the
track and its credit. A person's stored edit keeps its own cuts and its own track.

``beats`` are the beat times of the timeline's track (the beats file of ``music_tracks.beats_key``, read
from the store); with no track, a track that is not analysed yet or a file that cannot be read there are
none, and cuts are placed by duration only, as the builder does with no beats.

The eligibility is read first, outside any transaction of the session (``eligibility`` opens its own),
and every statement here takes it.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.db.repos import (
    library_memory_reads,
    memory_timeline_reads as reads,
    music_tracks,
    photo_reads,
)
from src.db.repos.entities import lock_entities
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_advanced import memory_timeline_set
from src.domain.library_operations import MEMORY_TIMELINE_EDIT
from src.domain.memory_timeline import ShotSeed, Timeline, build_timeline
from src.domain.motion_plan import frame_timeline, reframe_after_drop
from src.domain.motion_style import MotionStyle, style_of
from src.domain.music_pick import LENGTH_S
from src.domain.wire_ids import WireIdError, parse_dashed, to_wire
from src.schemas.curation.library_timeline import (
    MAX_TIMELINE_SHOTS,
    MemoryTimeline,
    MemoryTimelineWrite,
    TimelineDocument,
)
from src.services.curation.image_facts import preview_url
from src.services.library import music_tracks as music_service
from src.services.library.memories import clips
from src.services.library.memories.eligibility import eligibility
from src.services.library.memories.shown_titles import shown_titles
from src.services.library.memory_subjects import photo_subjects
from src.services.library.render import music
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PictureRef
    from src.domain.framing import PhotoSubject
    from src.domain.memory_timeline import Preset
    from src.services.library.memories.eligibility import Eligibility

DEFAULT_PRESET: Final[Preset] = 'landscape_1080p'
"""The preset of a timeline built on read; a person's edit carries the preset they chose."""
REFUSED_SHOWN: Final = 10
"""Photos named in the message of a 422."""


async def _memory(
    session: AsyncSession, project: uuid.UUID, memory_id: str, e: Eligibility
) -> reads.MemoryRow:
    """The memory by its id: 404 for one that is unknown or about a person a rule keeps out."""
    wanted = parse_dashed(memory_id)
    found = (
        None
        if wanted is None
        else await reads.memory_row(session, project, wanted, e.excluded_persons)
    )
    if found is None:
        raise rejection(404, 'not_found', f'no memory {memory_id} in this library')
    return found


def _plan_of(memory: reads.MemoryRow) -> tuple[MotionStyle, str]:
    """The style of the memory's mood and the seed of its motion plan (its own key, so a replay is stable)."""
    return style_of(memory.mood), f'memory:{memory.entity_key}'


async def eligible_photo_keys(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    photo_keys: Sequence[int],
    memory_key: int | None = None,
) -> set[int]:
    """The photos of ``photo_keys`` a created output may hold: the ones a memory may hold now (``e`` is
    the memories engine's eligibility, read by the caller outside a transaction). Given the memory they
    belong to, a photo a person added passes the shorter rule of an added photo."""
    return await library_memory_reads.eligible_among(
        session,
        project,
        photo_keys,
        e.where if memory_key is None else e.member_where,
        e.params,
        memory_key=memory_key,
    )


async def _subjects(
    session: AsyncSession, project: uuid.UUID, keys: Mapping[str, int]
) -> dict[str, PhotoSubject]:
    """The framing subject of each photo by wire id (a photo with no stored size is absent)."""
    found = await photo_subjects(session, project, list(keys.values()), with_capture=True)
    return {image_id: found[key] for image_id, key in keys.items() if key in found}


def _stills(timeline: Timeline, keys: Mapping[str, int]) -> dict[str, int]:
    """``keys`` without the shots that play a clip: a video has no crop to frame, so it is not framed."""
    clipped = {s.image_id for s in timeline.items if s.clip is not None}
    return {image_id: key for image_id, key in keys.items() if image_id not in clipped}


async def _built_on_read(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    memory: reads.MemoryRow,
    length: str | None = None,
) -> Timeline:
    """The memory's eligible photos, in the generator's order, as a framed timeline cut on the beats of
    the default track. ``length`` (a render request's preset) stands in for the length the slideshow
    would run when the track is picked."""
    members = await reads.member_rows(session, project, memory.entity_key, MAX_TIMELINE_SHOTS)
    eligible = await eligible_photo_keys(
        session, project, e, [m.photo_key for m in members], memory.entity_key
    )
    kept = [m for m in members if m.photo_key in eligible]
    _videos, spans = await clips.video_spans(session, project, [m.photo_key for m in kept])
    titles = await shown_titles(session, project)
    name = titles.title(memory)
    only = len({m.chapter_idx for m in members if m.chapter_idx is not None}) == 1
    seeds: list[ShotSeed] = []
    previous: int | None = None
    for m in kept:
        title = m.chapter_title if m.chapter_idx != previous else None
        if title is not None:
            title = titles.chapter(memory, title, only=only)
        previous = m.chapter_idx
        wire = to_wire(m.image_id)
        span = spans.get(m.photo_key)
        seeds.append(ShotSeed(wire, title, m.caption, None if span is None else span.of(wire)))
    style, _seed = _plan_of(memory)
    timeline = build_timeline(
        seeds, preset=DEFAULT_PRESET, title=name, subtitle=memory.subtitle, style=style
    )
    length_s = LENGTH_S[length] if length else _runs_s(timeline)
    seed = await music_service.default_seed(session, project, memory.mood, length_s)
    if seed is not None:
        timeline = build_timeline(
            seeds,
            preset=DEFAULT_PRESET,
            title=name,
            subtitle=memory.subtitle,
            music=seed,
            style=style,
        )
    keys = {to_wire(m.image_id): m.photo_key for m in kept if m.photo_key not in spans}
    return frame_timeline(timeline, await _subjects(session, project, keys), *_plan_of(memory))


def _runs_s(timeline: Timeline) -> float:
    """The length the slideshow runs by duration alone, the one a default track is picked for."""
    return max((s.start_s + s.duration_s for s in timeline.items), default=0.0)


async def _as_eligible_now(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    stored: reads.StoredTimeline,
    memory: reads.MemoryRow,
) -> Timeline:
    """The person's timeline without the shots whose photo is gone or no longer eligible."""
    timeline = Timeline.from_document(stored.timeline)
    ids = [s.image_id for s in timeline.items]
    keys = await photo_keys_by_image_id(session, project, ids)
    eligible = await eligible_photo_keys(
        session, project, e, list(keys.values()), memory.entity_key
    )
    keep = [keys.get(i) in eligible for i in ids]
    if all(keep):
        return timeline
    return reframe_after_drop(
        timeline,
        keep,
        await _subjects(session, project, _stills(timeline, keys)),
        *_plan_of(memory),
    )


def _served(
    timeline: Timeline, revision: int, beats: list[float], pictures: Mapping[str, PictureRef]
) -> MemoryTimeline:
    base = project_api_base()
    return MemoryTimeline(
        timeline=TimelineDocument.model_validate(timeline.as_document()),
        beats=beats,
        preview_urls={
            s.image_id: preview_url(base, s.image_id, pictures[s.image_id].cache_key)
            for s in timeline.items
            if s.image_id in pictures
        },
        revision=revision,
    )


async def get_timeline(session: AsyncSession, project: uuid.UUID, memory_id: str) -> MemoryTimeline:
    """``GET {L}/memories/{memory_id}/timeline``.

    Raises:
        RequestRejectedError: 404 ``not_found`` for a memory the library does not hold.
    """
    e = await eligibility(session, project)
    async with project_tx(session, project):
        memory = await _memory(session, project, memory_id, e)
        stored = await reads.stored_timeline(session, project, memory.entity_key)
        if stored is None:
            timeline, revision = await _built_on_read(session, project, e, memory), 0
        else:
            timeline = await _as_eligible_now(session, project, e, stored, memory)
            revision = stored.revision
        beats_key = await _beats_key(session, project, timeline)
        pictures = await photo_reads.pictures_by_image_id(
            session, project, [s.image_id for s in timeline.items]
        )
    beats = [] if beats_key is None else (await asyncio.to_thread(music.read_grid, beats_key)).beats
    return _served(timeline, revision, beats, pictures)


async def timeline_for_render(
    session: AsyncSession,
    project: uuid.UUID,
    memory_id: str,
    preset: Preset,
    length: str | None = None,
) -> tuple[Timeline, int]:
    """The timeline a render of the memory starts from, as ``GET`` serves it now (the person's edit or the
    built one, without the shots a memory may not hold), framed again for ``preset`` when it is another
    than the timeline's; and the memory's entity key. A memory with no stored edit is built with the default
    track picked for ``length`` (the request's ``short``, ``standard`` or ``long``) when it names one.

    Raises:
        RequestRejectedError: 404 ``not_found`` for a memory the library does not hold.
    """
    e = await eligibility(session, project)
    async with project_tx(session, project):
        memory = await _memory(session, project, memory_id, e)
        stored = await reads.stored_timeline(session, project, memory.entity_key)
        if stored is None:
            timeline = await _built_on_read(session, project, e, memory, length)
        else:
            timeline = await _as_eligible_now(session, project, e, stored, memory)
        if timeline.preset != preset and timeline.items:
            keys = await photo_keys_by_image_id(
                session, project, [s.image_id for s in timeline.items]
            )
            timeline = frame_timeline(
                replace(timeline, preset=preset),
                await _subjects(session, project, _stills(timeline, keys)),
                *_plan_of(memory),
            )
    return replace(timeline, preset=preset), memory.entity_key


async def _beats_key(session: AsyncSession, project: uuid.UUID, timeline: Timeline) -> str | None:
    """The store key of the beats file of the timeline's track (``None``: no track, one that is gone or
    one that is not analysed yet)."""
    if timeline.music is None:
        return None
    track = parse_dashed(timeline.music.track_id)
    if track is None:
        return None
    return await music_tracks.beats_key_of(session, project, track)


async def _require_eligible(
    session: AsyncSession,
    project: uuid.UUID,
    e: Eligibility,
    document: TimelineDocument,
    memory_key: int,
) -> None:
    ids = [s.image_id for s in document.items]
    astray = sorted(
        {s.image_id for s in document.items if s.clip and s.clip.image_id != s.image_id}
    )
    if astray:
        raise rejection(
            422,
            'validation_failed',
            f'{len(astray)} clip(s) of the timeline play another video than the shot shows: '
            + ', '.join(astray[:REFUSED_SHOWN]),
        )
    try:
        keys = await photo_keys_by_image_id(session, project, ids)
    except WireIdError as exc:
        raise rejection(422, 'validation_failed', str(exc)) from exc
    eligible = await eligible_photo_keys(session, project, e, list(keys.values()), memory_key)
    refused = sorted({i for i in ids if keys.get(i) not in eligible})
    if refused:
        shown = ', '.join(refused[:REFUSED_SHOWN])
        raise rejection(
            422,
            'validation_failed',
            f'{len(refused)} photo(s) of the timeline are not in this library or are not allowed in a '
            f'created output (trashed, hidden, archived, a utility photo you did not add, not processed, too blurry, '
            f'under the top of a stack, or left out by an exclusion rule): {shown}',
        )


async def put_timeline(
    project: uuid.UUID, memory_id: str, body: MemoryTimelineWrite
) -> MemoryTimeline:
    """``PUT {L}/memories/{memory_id}/timeline``: the person's timeline, one operation
    ``memory_timeline_edit``; answers what ``GET`` now serves.

    Raises:
        RequestRejectedError: 404 ``not_found``; 422 ``validation_failed`` for a photo that is not
            eligible.
        RevisionConflictError: ``expected_revision`` is not the timeline's revision (409).
    """
    async with async_session_factory()() as session:
        e = await eligibility(session, project)
    async with async_session_factory()() as session, project_tx(session, project):
        memory = await _memory(session, project, memory_id, e)
    document = body.timeline.model_dump(mode='json', by_alias=True)

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        await lock_entities(session, [memory.entity_key])
        current = await reads.timeline_revision(session, project, memory.entity_key)
        if current != body.expected_revision:
            raise human.RevisionConflictError(
                'entity', memory.entity_key, body.expected_revision, current
            )
        await _require_eligible(session, project, e, body.timeline, memory.entity_key)
        drafts = [memory_timeline_set(memory.entity_key, timeline=document, op_id=op_id)]
        return lambda _seen: drafts

    done = await human.run_gallery_one(
        project,
        kind=MEMORY_TIMELINE_EDIT,
        params={'memory_id': memory_id},
        subjects=human.GallerySubjects(entity_keys=(memory.entity_key,)),
        build_for=make,
    )
    if done.status == 'missing':
        raise rejection(404, 'not_found', f'no memory {memory_id} in this library')
    async with async_session_factory()() as session:
        return await get_timeline(session, project, memory_id)
