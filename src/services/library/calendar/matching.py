"""Matching calendar entries to the library's events and trips, and the routes that list and decide the matches.

A match is only ever a suggestion (``suggested`` with its reasons) until a person accepts or rejects it; nothing
is applied silently, and an accepted or rejected pair is never rewritten by a later pass. Two directions share
one scorer: :func:`match_entries` for the entries a calendar sync changed, and :func:`match_events` for the events
a build of events touched. The photos of an event are the ones the library filter keeps in view
(``query.build``), the share inside the entry's window is read in one grouped statement, and the score is
``domain/calendar_matching.py``'s. Work is done in chunks of :data:`CHUNK` entries so every array is bounded.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from src.db.repos import calendar_matches as repo, library_calendar as calendar_repo
from src.db.session import project_tx
from src.domain.calendar_matching import place_agrees, score_of, window_of
from src.domain.library_filter import LibraryFilterSpec
from src.schemas.curation.library_calendar import (
    CalendarMatch,
    CalendarMatches,
    CalendarMatchesQuery,
    CalendarMatchResult,
)
from src.schemas.curation.library_create import ReasonItem
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import event_lists, query, timeline
from src.services.library.calendar.events import entry_row
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

CHUNK = 500
SORT_ID = 'calendar_matches'
TOTAL_CAP = 10_000


async def _scored(
    session: AsyncSession,
    project: uuid.UUID,
    windows: dict[int, tuple[dt.datetime, dt.datetime]],
    places: dict[int, str | None],
    pairs: Sequence[tuple[int, repo.Candidate]],
) -> list[repo.Suggestion]:
    """The rows to store for these ``(entry key, candidate event)`` pairs: the ones with enough photos inside."""
    scope = await timeline.scope_for(session, project, LibraryFilterSpec())
    built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    found = await repo.shares(
        session,
        [(key, c.entity_key, windows[key][0], windows[key][1]) for key, c in pairs],
        built.where,
        built.params,
    )
    label = {(key, c.entity_key): c.place_label for key, c in pairs}
    rows: list[repo.Suggestion] = []
    for share in found:
        pair = (share.key, share.entity_key)
        scored = score_of(
            share.inside, share.total, place_agrees(places.get(share.key), label[pair])
        )
        if scored is not None:
            rows.append(repo.Suggestion(share.key, share.entity_key, scored.score, scored.reasons))
    return rows


async def match_entries(
    session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]
) -> int:
    """Suggest the events of the library for these entries (inside ``project_tx``); the suggestions of an
    entry that no longer matches, or no longer can, are dropped. Returns the suggestions written."""
    written = 0
    for start in range(0, len(entry_keys), CHUNK):
        chunk = list(entry_keys[start : start + CHUNK])
        entries = await repo.entries_of(session, project, chunk)
        windows = {
            e.calendar_event_key: w
            for e in entries
            if (w := window_of(e.start_at, e.end_at, e.start_date, e.end_date, e.time_zone))
            is not None
        }
        places = {e.calendar_event_key: e.location_text for e in entries}
        candidates = await repo.candidate_events(session, project, windows)
        rows = await _scored(session, project, windows, places, [(c.key, c) for c in candidates])
        written += await repo.upsert_suggestions(session, project, rows)
        await repo.drop_stale(
            session,
            project,
            entry_keys=chunk,
            kept=[(r.calendar_event_key, r.event_entity_key) for r in rows],
        )
    return written


async def match_events(session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int]) -> int:
    """Suggest entries for these events or trips (inside ``project_tx``), the other direction of
    :func:`match_entries`: an event the build changed may have moved into or out of an entry's window."""
    written = 0
    for start in range(0, len(event_keys), CHUNK):
        chunk = list(event_keys[start : start + CHUNK])
        spans = await repo.event_spans(session, project, chunk)
        entry_keys = await repo.candidate_entries(
            session, project, [(s[0], s[1]) for s in spans.values()]
        )
        entries = await repo.entries_of(session, project, entry_keys)
        windows = {
            e.calendar_event_key: w
            for e in entries
            if (w := window_of(e.start_at, e.end_at, e.start_date, e.end_date, e.time_zone))
            is not None
        }
        places = {e.calendar_event_key: e.location_text for e in entries}
        pairs = [
            (key, repo.Candidate(key, event, span[2]))
            for event, span in spans.items()
            for key, (lo, hi) in windows.items()
            if lo < span[1] and hi > span[0]
        ]
        rows = await _scored(session, project, windows, places, pairs)
        written += await repo.upsert_suggestions(session, project, rows)
        await repo.drop_stale(
            session,
            project,
            event_keys=chunk,
            kept=[(r.calendar_event_key, r.event_entity_key) for r in rows],
        )
    return written


async def match_changed(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> int:
    """The tail of a calendar sync: match the entries of one calendar it wrote (by external id)."""
    return await match_entries(
        session, project, await repo.keys_of(session, project, source_key, external_ids)
    )


def _after(cursor: str | None) -> uuid.UUID | None:
    if cursor is None:
        return None
    (match_id,) = decode_cursor(cursor, sort_id=SORT_ID)[:1]
    try:
        return uuid.UUID(str(match_id))
    except ValueError as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


async def list_matches(
    session: AsyncSession, project: uuid.UUID, q: CalendarMatchesQuery
) -> CalendarMatches:
    """One page of matches of a state, newest first, each with its entry and event card.

    Raises:
        CursorError: a cursor this route did not serve (400 at the router).
    """
    after = _after(q.cursor)
    async with project_tx(session, project):
        found = await repo.matches_page(session, project, q.state, after, q.limit + 1)
        page = found[: q.limit]
        entries = await calendar_repo.entries_by_keys(
            session, project, [m.calendar_event_key for m in page]
        )
        cards = await event_lists.cards_of(session, project, [m.event_entity_key for m in page])
        total = await repo.matches_total(session, project, q.state, TOTAL_CAP)
    shown = [
        CalendarMatch(
            match_id=str(m.match_id),
            calendar_event=entry_row(entries[m.calendar_event_key]),
            library_event=cards[m.event_entity_key],
            score=m.score,
            reasons=[ReasonItem(**r) for r in m.reasons],
            decided_by=m.decided_by,
        )
        for m in page
        if m.calendar_event_key in entries and m.event_entity_key in cards
    ]
    more = len(found) > q.limit
    return CalendarMatches(
        matches=shown,
        next_cursor=encode_cursor(SORT_ID, [str(page[-1].match_id)]) if more and page else None,
        total=min(total, TOTAL_CAP),
        total_capped=total > TOTAL_CAP,
    )


async def decide(
    session: AsyncSession, project: uuid.UUID, match_id: str, state: str
) -> CalendarMatchResult:
    """A person's decision on a match: ``accepted`` or ``rejected`` (either can be changed later).

    Raises:
        RequestRejectedError: ``404 not_found`` for an unknown id or another library's.
    """
    try:
        wanted = uuid.UUID(match_id)
    except ValueError as exc:
        raise rejection(404, 'not_found', f'no calendar match {match_id}') from exc
    async with project_tx(session, project):
        if await repo.match_by_id(session, project, wanted) is None:
            raise rejection(404, 'not_found', f'no calendar match {match_id}')
        await repo.set_state(session, project, wanted, state)
    return CalendarMatchResult(state=state)
