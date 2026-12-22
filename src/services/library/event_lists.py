"""``GET {L}/events`` and ``GET {L}/events/{event_id}``: the events and trips of the library.

What counts as a photo of an event is what the library filter keeps (``query.build``: the visible
list and, once lane L-B1 is in, the exclusion rules' view clauses), so an event of photos nobody can
see is not listed, and ``photo_count``, ``cover_url`` (the first visible photo by time) and each
chapter's ``photo_count`` come from one grouped read over the visible members, never from a stored
count. A chapter is one local calendar day of the event. The title is composed from the event's own
data in the library's language.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import (
    calendar_matches as match_reads,
    entity_words as words,
    library_event_reads as reads,
    photo_reads,
)
from src.db.session import project_tx
from src.domain.calendar_words import PRIVATE_SUMMARY, PRIVATE_VISIBILITIES
from src.domain.event_standout import listed_keys
from src.domain.library_event_titles import event_title
from src.domain.library_filter import LibraryFilterSpec
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_create import (
    CalendarMatchRef,
    Event,
    EventCard,
    EventChapter,
    Events,
    EventsQuery,
)
from src.schemas.curation.library_today import EventPatch
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import (
    event_places,
    event_standout,
    list_pages,
    notes,
    query,
    settings,
    timeline,
)
from src.services.library.graph.exclusion import persons_of
from src.services.library.meanings import answers as meaning_answers
from src.services.library.memories.profile import load_profile
from src.services.privacy.cover_redaction import cover_of, covers_by_key, served
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.photo_reads import PictureRef
    from src.schemas.curation.library_organise import TimelinePhotos
    from src.services.privacy.redact_boxes import PhotoRedaction

SORT_ID = 'events'


def _after(cursor: str | None) -> tuple[dt.datetime, int] | None:
    if cursor is None:
        return None
    start, key = decode_cursor(cursor, sort_id=SORT_ID)
    try:
        return dt.datetime.fromisoformat(str(start)), int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


def _iso(value: dt.datetime) -> str:
    return value.isoformat(timespec='seconds')


def _match_ref(ref: match_reads.MatchRef | None) -> CalendarMatchRef | None:
    if ref is None:
        return None
    private = ref.visibility in PRIVATE_VISIBILITIES
    return CalendarMatchRef(
        match_id=str(ref.match_id),
        calendar_event_id=str(ref.calendar_event_id),
        summary=PRIVATE_SUMMARY if private else ref.summary,
        state=ref.state,  # 'suggested' or 'accepted': a rejected one is never read
    )


def _card(
    row: reads.EventRow,
    summary: reads.MemberSummary,
    covers: Mapping[int, PictureRef],
    redactions: Mapping[int, PhotoRedaction],
    language: str,
    ref: match_reads.MatchRef | None = None,
    *,
    named: bool,
) -> EventCard:
    """``named``: whether the location policy lets the stored place label be said."""
    place = row.place_label if named else None
    cover = None if summary.cover_photo_key is None else covers.get(summary.cover_photo_key)
    return EventCard(
        event_id=str(row.entity_id),
        kind=row.kind,
        title=event_title(row.kind, row.start_local, row.end_local, place, language),
        start_local=_iso(row.start_local),
        end_local=_iso(row.end_local),
        photo_count=summary.n,
        cover_url=None if cover is None else picture_thumbnail_url(project_api_base(), cover),
        place_label=place,
        calendar_match=_match_ref(ref),
        **served(cover_of(redactions, summary.cover_photo_key)),
    )


async def cards_of(
    session: AsyncSession, project: uuid.UUID, entity_keys: Sequence[int]
) -> dict[int, EventCard]:
    """The cards of these events or trips (inside ``project_tx``), the ones with a visible photo only."""
    built = query.build(
        await timeline.scope_for(session, project, LibraryFilterSpec()),
        query.ListSpec(LibraryFilterSpec()),
    )
    rows = await match_reads.event_rows(session, project, entity_keys)
    summaries = await reads.member_summaries(session, list(rows), built.where, built.params)
    covers = await photo_reads.pin_pictures(
        session, [s.cover_photo_key for s in summaries.values()]
    )
    redactions = await covers_by_key(
        session, project, [s.cover_photo_key for s in summaries.values()]
    )
    refs = await match_reads.refs_of(session, list(rows))
    language = (await settings.read_values(session, project)).language
    named = (await event_places.names_now(session, project)).event_labels
    return {
        key: _card(rows[key], summary, covers, redactions, language, refs.get(key), named=named)
        for key, summary in summaries.items()
    }


async def _notable_keys(
    session: AsyncSession, project: uuid.UUID, excluded: Collection[int]
) -> list[int]:
    """The entity keys of the events and trips that stand out (the rule the memories use) and hold at least
    ``minimums.event_moments`` photos, by the library's memories profile."""
    profile = await load_profile(session, project)
    judged = await event_standout.standouts_of(session, project, profile, excluded)
    return listed_keys(judged.facts, judged.found, profile.minimums.event_moments)


async def list_events(session: AsyncSession, project: uuid.UUID, q: EventsQuery) -> Events:
    """One page of events and trips, newest first; by default only the ones that stand out
    (``q.notable``), not every routine day.

    Raises:
        CursorError, FilterNotMovedError, ValueError: a foreign cursor, a pending filter field or a
            malformed value (400).
    """
    f = timeline.filter_of(q)
    after = _after(q.cursor)
    async with project_tx(session, project):
        scope = await timeline.scope_for(session, project, f)
        built = query.build(scope, query.ListSpec(f))
        language = (await settings.read_values(session, project)).language
        named = (await event_places.names_now(session, project)).event_labels
        only = await _notable_keys(session, project, persons_of(scope)) if q.notable else None
        if only is not None and not only:
            return Events(events=[], next_cursor=None, total=0, total_capped=False)
        rows = await reads.event_page(
            session,
            project,
            built.where,
            built.params,
            kind=q.kind,
            after=after,
            limit=q.limit + 1,
            only=only,
        )
        page = rows[: q.limit]
        summaries = await reads.member_summaries(
            session, [r.entity_key for r in page], built.where, built.params
        )
        total, capped = await reads.event_total(
            session, project, built.where, built.params, kind=q.kind, only=only
        )
        covers = await photo_reads.pin_pictures(
            session, [s.cover_photo_key for s in summaries.values()]
        )
        redactions = await covers_by_key(
            session, project, [s.cover_photo_key for s in summaries.values()]
        )
        refs = await match_reads.refs_of(session, [r.entity_key for r in page])
    cards = [
        _card(
            r,
            summaries[r.entity_key],
            covers,
            redactions,
            language,
            refs.get(r.entity_key),
            named=named,
        )
        for r in page
        if r.entity_key in summaries
    ]
    more = len(rows) > q.limit
    last = page[-1] if more and page else None
    return Events(
        events=cards,
        next_cursor=(
            None
            if last is None
            else encode_cursor(SORT_ID, [_iso(last.start_local), last.entity_key])
        ),
        total=total,
        total_capped=capped,
    )


def _not_found(event_id: str) -> Exception:
    return rejection(404, 'not_found', f'no event or trip {event_id}')


async def list_event_photos(
    session: AsyncSession, project: uuid.UUID, event_id: str, *, cursor: str | None, limit: int
) -> TimelinePhotos:
    """One page of the visible photos of one event or trip, in the timeline's order, tiles included.
    ``bucket`` is empty: it is one list, whatever months the event spans.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id or another library's.
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    wanted = parse_dashed(event_id)
    if wanted is None:
        raise _not_found(event_id)
    async with project_tx(session, project):
        if await reads.event_row(session, project, wanted) is None:
            raise _not_found(event_id)
        asked = LibraryFilterSpec(event=(event_id,))
        scope = await timeline.scope_for(session, project, asked)
        return await list_pages.tile_page(
            session, scope, query.ListSpec(asked), bucket='', cursor=cursor, limit=limit
        )


async def get_event(session: AsyncSession, project: uuid.UUID, event_id: str) -> Event:
    """One event or trip with a chapter for each local day of its visible photos.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an unknown id, another library's, or an event
            with no visible photo.
    """
    wanted = parse_dashed(event_id)
    if wanted is None:
        raise _not_found(event_id)
    f = LibraryFilterSpec()
    async with project_tx(session, project):
        row = await reads.event_row(session, project, wanted)
        if row is None:
            raise _not_found(event_id)
        scope = await timeline.scope_for(session, project, f)
        built = query.build(scope, query.ListSpec(f))
        summary = (
            await reads.member_summaries(session, [row.entity_key], built.where, built.params)
        ).get(row.entity_key)
        if summary is None:
            raise _not_found(event_id)
        days = await reads.day_counts(session, row.entity_key, built.where, built.params)
        covers = await photo_reads.pin_pictures(session, [summary.cover_photo_key])
        redactions = await covers_by_key(session, project, [summary.cover_photo_key])
        values = await settings.read_values(session, project)
        named = (await event_places.names_now(session, project)).event_labels
        ref = (await match_reads.refs_of(session, [row.entity_key])).get(row.entity_key)
        state = (await words.notes_of(session, [row.entity_key]))[row.entity_key]
        suggestion = await _note_suggestion(
            session, row.entity_key, state.note, values.calendar_store_descriptions
        )
    card = _card(row, summary, covers, redactions, values.language, ref, named=named)
    meanings = await meaning_answers.of_event(session, project, row.entity_key)
    return Event(
        **card.model_dump(),
        note=state.note,
        note_suggestion=suggestion,
        revision=state.revision,
        chapters=[
            EventChapter(
                start_local=_iso(d.start_local), end_local=_iso(d.end_local), photo_count=d.n
            )
            for d in days
        ],
        meanings=meanings,
    )


async def _note_suggestion(
    session: AsyncSession, entity_key: int, note: str | None, stored: bool
) -> str | None:
    """The description of the entry of the event's accepted match, offered as the first words of a note:
    only while the library keeps descriptions, the entry is not private and the event has no note."""
    if note is not None or not stored:
        return None
    found = await words.accepted_description(session, entity_key)
    if found is None:
        return None
    description, visibility = found
    if visibility in PRIVATE_VISIBILITIES or description is None or not description.strip():
        return None
    return description.strip()


async def patch_event(
    session: AsyncSession, project: uuid.UUID, event_id: str, body: EventPatch
) -> Event:
    """Set, change or clear the note of an event or trip (one operation ``entity_note`` that undo takes
    back), then the event as it is now.

    Raises:
        RequestRejectedError: 404 ``not_found`` for an id that is no event or trip; 422 for a note over
            the limit.
        RevisionConflictError: ``expected_revision`` is not the event's (409).
    """
    await notes.set_note(project, 'event', event_id, body.note, body.expected_revision)
    return await get_event(session, project, event_id)
