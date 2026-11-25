"""The slideshow timeline of a memory: served as the rules of the library stand, stored as a person's edit.

``GET`` answers the person's stored edit (``memory_timelines``, revision from the count of its
``memory_timeline_set`` claims), or, before any edit, a timeline built on read from the memory's photos
at revision 0 (pure code: :mod:`src.domain.memory_timeline` and :mod:`src.domain.framing`; no picture
is opened). The stored timeline is the person's and is not trusted: every read applies the library's
exclusion rules as they are now (``created_photo_keys``, INTERFACE section 7), leaves out a shot whose
photo is no longer eligible (a rule covers it, it is in the trash or hidden, or it is gone; an archived
photo stays), and frames the rest again for the shots the person has not set
(``reframe_after_drop``); the stored row is not changed.

``PUT`` is one library operation (``memory_timeline_edit``) carrying one ``memory_timeline_set`` claim,
so the gallery's undo brings the previous timeline back. The revision is the timeline's own, compared
under the memory's row lock, never ``entity_state.revision``; a photo that is not eligible refuses the
whole write (422).

``beats`` is empty until the music lane fills ``music_tracks.beats_key``; cuts are then placed by
duration only, as the builder does with no beats.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.db.repos import memory_timeline_reads as reads
from src.db.repos.entities import lock_entities
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_library_advanced import memory_timeline_set
from src.domain.framing import frame_timeline, reframe_after_drop
from src.domain.library_operations import MEMORY_TIMELINE_EDIT
from src.domain.memory_timeline import ShotSeed, Timeline, build_timeline
from src.domain.wire_ids import WireIdError, to_wire
from src.schemas.curation.library_create import (
    MAX_TIMELINE_SHOTS,
    MemoryTimeline,
    MemoryTimelineWrite,
    TimelineDocument,
)
from src.services.library import query
from src.services.library.exclusion_filters import created_photo_keys
from src.services.library.memory_subjects import photo_subjects
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.framing import PhotoSubject
    from src.domain.memory_timeline import Preset

DEFAULT_PRESET: Final[Preset] = 'landscape_1080p'
"""The preset of a timeline built on read; a person's edit carries the preset they chose."""
REFUSED_SHOWN: Final = 10
"""Photos named in the message of a 422."""


async def _memory(session: AsyncSession, project: uuid.UUID, memory_id: str) -> reads.MemoryRow:
    try:
        found = await reads.memory_row(session, project, uuid.UUID(memory_id))
    except ValueError:
        found = None
    if found is None:
        raise rejection(404, 'not_found', f'no memory {memory_id} in this library')
    return found


async def eligible_photo_keys(
    session: AsyncSession, project: uuid.UUID, photo_keys: Sequence[int]
) -> set[int]:
    """The photos of ``photo_keys`` a created output may hold: the rules as they are now
    (``created_photo_keys``), and not a photo a person put in the trash or hid."""
    scope = await query.library_scope(session, project, positions=False)
    allowed = await created_photo_keys(session, scope, list(photo_keys))
    return set(await reads.shown_photo_keys(session, project, allowed))


async def _subjects(
    session: AsyncSession, project: uuid.UUID, keys: Mapping[str, int]
) -> dict[str, PhotoSubject]:
    """The framing subject of each photo by wire id (a photo with no stored size is absent)."""
    found = await photo_subjects(session, project, list(keys.values()))
    return {image_id: found[key] for image_id, key in keys.items() if key in found}


async def _built_on_read(
    session: AsyncSession, project: uuid.UUID, memory: reads.MemoryRow
) -> Timeline:
    """The memory's eligible photos, in the generator's order, as a framed timeline."""
    members = await reads.member_rows(session, project, memory.entity_key, MAX_TIMELINE_SHOTS)
    eligible = await eligible_photo_keys(session, project, [m.photo_key for m in members])
    kept = [m for m in members if m.photo_key in eligible]
    seeds: list[ShotSeed] = []
    previous: int | None = None
    for m in kept:
        title = m.chapter_title if m.chapter_idx != previous else None
        previous = m.chapter_idx
        seeds.append(ShotSeed(to_wire(m.image_id), title, m.caption))
    timeline = build_timeline(
        seeds, preset=DEFAULT_PRESET, title=memory.name, subtitle=memory.subtitle
    )
    keys = {to_wire(m.image_id): m.photo_key for m in kept}
    return frame_timeline(timeline, await _subjects(session, project, keys))


async def _as_eligible_now(
    session: AsyncSession, project: uuid.UUID, stored: reads.StoredTimeline
) -> Timeline:
    """The person's timeline without the shots whose photo is gone or no longer eligible."""
    timeline = Timeline.from_document(stored.timeline)
    ids = [s.image_id for s in timeline.items]
    keys = await photo_keys_by_image_id(session, project, ids)
    eligible = await eligible_photo_keys(session, project, list(keys.values()))
    keep = [keys.get(i) in eligible for i in ids]
    if all(keep):
        return timeline
    return reframe_after_drop(timeline, keep, await _subjects(session, project, keys))


def _served(timeline: Timeline, revision: int) -> MemoryTimeline:
    base = project_api_base()
    return MemoryTimeline(
        timeline=TimelineDocument.model_validate(timeline.as_document()),
        beats=[],
        preview_urls={
            s.image_id: f'{base}/library/photos/{s.image_id}/preview' for s in timeline.items
        },
        revision=revision,
    )


async def get_timeline(session: AsyncSession, project: uuid.UUID, memory_id: str) -> MemoryTimeline:
    """``GET {L}/memories/{memory_id}/timeline``.

    Raises:
        RequestRejectedError: 404 ``not_found`` for a memory the library does not hold.
    """
    async with project_tx(session, project):
        memory = await _memory(session, project, memory_id)
        stored = await reads.stored_timeline(session, project, memory.entity_key)
        if stored is None:
            return _served(await _built_on_read(session, project, memory), 0)
        return _served(await _as_eligible_now(session, project, stored), stored.revision)


async def _require_eligible(
    session: AsyncSession, project: uuid.UUID, document: TimelineDocument
) -> None:
    ids = [s.image_id for s in document.items]
    try:
        keys = await photo_keys_by_image_id(session, project, ids)
    except WireIdError as exc:
        raise rejection(422, 'validation_failed', str(exc)) from exc
    eligible = await eligible_photo_keys(session, project, list(keys.values()))
    refused = sorted({i for i in ids if keys.get(i) not in eligible})
    if refused:
        shown = ', '.join(refused[:REFUSED_SHOWN])
        raise rejection(
            422,
            'validation_failed',
            f'{len(refused)} photo(s) of the timeline are not in this library, are in the trash '
            f'or hidden, or are left out of created outputs by an exclusion rule: {shown}',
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
    async with async_session_factory()() as session, project_tx(session, project):
        memory = await _memory(session, project, memory_id)
    document = body.timeline.model_dump(mode='json', by_alias=True)

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        await lock_entities(session, [memory.entity_key])
        current = await reads.timeline_revision(session, project, memory.entity_key)
        if current != body.expected_revision:
            raise human.RevisionConflictError(
                'entity', memory.entity_key, body.expected_revision, current
            )
        await _require_eligible(session, project, body.timeline)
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
