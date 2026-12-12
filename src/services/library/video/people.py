"""``GET {L}/videos/{image_id}/people``: the people of one video with the spans of their tracks, eligibility applied.

A person is in a video when the exemplar of one of the video's face tracks is placed in them (``INTERFACE.md``
section 8). A person a hide rule names, or a hidden person, is left out as the people list leaves them out; a video
that is trashed or in the shut locked folder is not found. A video not yet analysed answers no one and the served
sentence of where its analysis stands (that no one was found only once it ended).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import (
    library_video_reads as reads,
    video_dispatch_reads as dispatch_reads,
    video_people_reads as people_reads,
)
from src.db.repos.photo_reads import pin_pictures
from src.domain import video_words
from src.domain.video_analysis import shown_span
from src.domain.video_words import span_words
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_video_analysis import (
    MAX_PEOPLE_PER_VIDEO,
    MAX_SPANS_PER_VIDEO,
    VideoPeople,
    VideoPerson,
    VideoPersonSpan,
)
from src.services.curation.image_facts import face_thumbnail_url
from src.services.library.exclusion_filters import people_filter
from src.services.library.people.listing import person_wire
from src.services.library.video.detail import build_analysis
from src.services.library.video.engine_state import analysis_running


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession


def _span(track: people_reads.TrackSpan) -> VideoPersonSpan:
    """A track's span as served (a face seen in one sample is seen for the sample's stretch)."""
    start_s, end_s = shown_span(track.start_s, track.end_s, track.step_s)
    return VideoPersonSpan(start_s=start_s, end_s=end_s, words=span_words(start_s, end_s))


def _cover_url(spans: list[people_reads.TrackSpan], key: str) -> str | None:
    """The face tile of a person in this video: the exemplar of their best track (the highest quality, the
    earliest track on a tie), cut from this video's still."""
    if not spans:
        return None
    best = min(spans, key=lambda s: (-(s.quality if s.quality is not None else -1.0), s.start_s))
    return face_thumbnail_url(project_api_base(), to_wire(best.exemplar_face_id), key)


async def analysis_note(session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID) -> str:
    """The served sentence of where the video's analysis stands while it is not done (what an empty list of the
    video's people or face tracks says), empty once it is."""
    row = await dispatch_reads.analysis_row(session, project, image_id)
    analysis = None if row is None else build_analysis(row, on=await analysis_running())
    return '' if analysis is None or analysis.state == 'done' else analysis.words


async def _people_note(session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID) -> str:
    """What the empty people list says, from where the video's analysis stands (empty for a video never queued)."""
    row = await dispatch_reads.analysis_row(session, project, image_id)
    if row is None:
        return ''
    analysis = build_analysis(row, on=await analysis_running())
    return video_words.people_note(analysis.state, analysis.words)


async def read_video_people(
    session: AsyncSession, project: uuid.UUID, image_id: uuid.UUID
) -> VideoPeople | None:
    """The people of the video, or ``None`` for a video this library does not show. The session is inside
    ``project_tx``."""
    video = await reads.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    spans = await people_reads.person_spans(
        session, video['photo_key'], cap=MAX_SPANS_PER_VIDEO * MAX_PEOPLE_PER_VIDEO
    )
    video_key = (await pin_pictures(session, [video['photo_key']]))[video['photo_key']].cache_key
    view = await people_filter(session, project)
    cards = {
        p.entity_key: p
        for p in await people_reads.persons_by_key(session, [s.person_key for s in spans])
        if not p.hidden and p.entity_key not in view.hidden_persons
    }
    people = [
        VideoPerson(
            person_id=person_wire(card.person_id),
            name=card.name,
            cover_url=_cover_url([s for s in spans if s.person_key == key], video_key),
            spans=[_span(s) for s in spans if s.person_key == key][:MAX_SPANS_PER_VIDEO],
        )
        for key, card in cards.items()
    ][:MAX_PEOPLE_PER_VIDEO]
    note = '' if people else await _people_note(session, project, image_id)
    return VideoPeople(image_id=to_wire(image_id), people=people, note=note)
