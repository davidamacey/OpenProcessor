"""Matching calendar entries to the library's events and trips, and the routes that list and decide the matches.

A place reason names the event's place, so it is made, served and kept only as the location policy allows
(:mod:`src.services.library.event_places`): under a policy below towns a stored one stays only while the event's
label still holds its name.

A match is only ever a suggestion (``suggested`` with its reasons) until a person accepts or rejects it; nothing
is applied silently, and an accepted or rejected pair is never rewritten by a later pass. Two directions share
one scorer: :func:`match_entries` for the entries a calendar sync changed, and :func:`match_events` for the events
a build of events touched. The photos of an event are the ones the library filter keeps in view
(``query.build``), the share inside the entry's window is read in one grouped statement, and the score is
``domain/calendar_matching.py``'s. A person named in the entry's title who is on a photo of the event inside the
window raises it (one read of the named people, one statement for the pairs; the reason holds counts, never a
name; a private entry and a person under an exclusion rule never take part). Work is done in chunks of :data:`CHUNK` entries so every array is bounded.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.queries.library_filter.exclusions import rules_of
from src.db.repos import calendar_matches as repo, library_calendar as calendar_repo
from src.db.session import async_session_factory, project_tx
from src.domain.calendar_matching import (
    NameIndex,
    names_in,
    place_agrees,
    reasons_within,
    score_of,
    window_of,
)
from src.domain.calendar_words import PRIVATE_VISIBILITIES
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_visibility import PERSON_RULE
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_calendar import (
    CalendarMatch,
    CalendarMatches,
    CalendarMatchesQuery,
    CalendarMatchResult,
)
from src.schemas.curation.library_create import ReasonItem
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import event_lists, event_places, query, timeline
from src.services.library.calendar import albums
from src.services.library.calendar.events import entry_row
from src.services.rejections import rejection


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope

CHUNK = 500
SORT_ID = 'calendar_matches'
TOTAL_CAP = 10_000


async def _people_present(
    session: AsyncSession,
    project: uuid.UUID,
    scope: LibraryScope,
    where: Sequence[str],
    params: Mapping[str, Any],
    titles: Mapping[int, str],
    asked: Sequence[tuple[int, int, dt.datetime, dt.datetime]],
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """For the ``(entry, event, lo, hi)`` pairs that scored: how many of the people each entry's title names are
    on a photo of the event inside the window, and how many people each title names. The named people are the
    shown, live ones no exclusion rule names; a private entry has no title here."""
    if not titles:
        return {}, {}
    excluded = [
        r.person_key
        for r in rules_of(scope)
        if r.subject_kind == PERSON_RULE and r.person_key is not None
    ]
    index = NameIndex(await repo.named_people(session, project, excluded))
    named = {key: names_in(title, index) for key, title in titles.items()}
    wanted = [(k, ev, lo, hi, person) for k, ev, lo, hi in asked for person in named.get(k, ())]
    found = await repo.people_present(session, wanted, where, params)
    present: dict[tuple[int, int], int] = {}
    for key, event, _person in found:
        present[(key, event)] = present.get((key, event), 0) + 1
    return present, {k: len(v) for k, v in named.items()}


async def _scored(
    session: AsyncSession,
    project: uuid.UUID,
    windows: dict[int, tuple[dt.datetime, dt.datetime]],
    places: dict[int, str | None],
    titles: dict[int, str],
    pairs: Sequence[tuple[int, repo.Candidate]],
) -> list[repo.Suggestion]:
    """The rows to store for these ``(entry key, candidate event)`` pairs: the ones with enough photos inside.
    ``titles`` holds the title of each entry that may name a person (never a private one)."""
    scope = await timeline.scope_for(session, project, LibraryFilterSpec())
    built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    found = await repo.shares(
        session,
        [(key, c.entity_key, windows[key][0], windows[key][1]) for key, c in pairs],
        built.where,
        built.params,
    )
    labelled = (await event_places.names_now(session, project)).event_labels
    label = {(key, c.entity_key): c.place_label if labelled else None for key, c in pairs}
    kept = [
        (s, place_agrees(places.get(s.key), label[(s.key, s.entity_key)]))
        for s in found
        if score_of(s.inside, s.total, None) is not None
    ]
    present, named = await _people_present(
        session,
        project,
        scope,
        built.where,
        built.params,
        titles,
        [(s.key, s.entity_key, *windows[s.key]) for s, _ in kept],
    )
    rows: list[repo.Suggestion] = []
    for share, place in kept:
        scored = score_of(
            share.inside,
            share.total,
            place,
            present.get((share.key, share.entity_key), 0),
            named.get(share.key, 0),
        )
        if scored is not None:
            rows.append(repo.Suggestion(share.key, share.entity_key, scored.score, scored.reasons))
    return rows


def _titles(entries: Sequence[repo.EntryWindow]) -> dict[int, str]:
    return {
        e.calendar_event_key: e.summary
        for e in entries
        if e.summary and e.visibility not in PRIVATE_VISIBILITIES
    }


async def _albums_asked(
    session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]
) -> None:
    """The tail both matchers share: the albums of these entries are suggested (saved too, up to each calendar's
    ``auto_album_min_photos``) and the ``add_only`` ones pinned, so photos that arrive after their entry are seen
    with no new sync. One call each, over every entry of the run."""
    keys = sorted(set(entry_keys))
    if not keys:
        return
    limits = await repo.album_limits(session, project, keys)
    await albums.suggest_calendar_albums(session, project, keys, auto_min_photos=limits)
    await albums.pin_matches(session, project, keys)


async def match_entries(
    session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]
) -> int:
    """Suggest the events of the library for these entries (inside ``project_tx``); the suggestions of an
    entry that no longer matches, or no longer can, are dropped, the calendars that accept without asking
    accept what scores enough, and the albums of the entries are asked for. Returns the suggestions written."""
    written = 0
    asked: list[int] = []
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
        rows = await _scored(
            session, project, windows, places, _titles(entries), [(c.key, c) for c in candidates]
        )
        written += await repo.upsert_suggestions(session, project, rows)
        await repo.drop_stale(
            session,
            project,
            entry_keys=chunk,
            kept=[(r.calendar_event_key, r.event_entity_key) for r in rows],
        )
        await repo.auto_accept(session, project, chunk)
        asked.extend(e.calendar_event_key for e in entries)
    await _albums_asked(session, project, asked)
    return written


async def match_events(session: AsyncSession, project: uuid.UUID, event_keys: Sequence[int]) -> int:
    """Suggest entries for these events or trips (inside ``project_tx``), the other direction of
    :func:`match_entries`: an event the build changed may have moved into or out of an entry's window. It ends as
    :func:`match_entries` does, for the entries whose windows its events overlap."""
    written = 0
    asked: list[int] = []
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
        rows = await _scored(session, project, windows, places, _titles(entries), pairs)
        written += await repo.upsert_suggestions(session, project, rows)
        await repo.drop_stale(
            session,
            project,
            event_keys=chunk,
            kept=[(r.calendar_event_key, r.event_entity_key) for r in rows],
        )
        await repo.auto_accept(session, project, entry_keys)
        asked.extend(e.calendar_event_key for e in entries)
    await _albums_asked(session, project, asked)
    return written


async def match_changed(
    session: AsyncSession, project: uuid.UUID, source_key: int, external_ids: Sequence[str]
) -> int:
    """The tail of a calendar sync: match the entries of one calendar it wrote (by external id)."""
    return await match_entries(
        session, project, await repo.keys_of(session, project, source_key, external_ids)
    )


async def forget_places(project: uuid.UUID) -> int:
    """After the events were cut again under a tightened policy: remove from every stored match, a person's
    decided one too, the place reason its event no longer names, a page a transaction; how many matches lost
    one."""
    changed, after = 0, None
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await repo.place_reasons(session, project, after, CHUNK)
            kept = {
                m.match_id: within
                for m in page
                if (within := reasons_within(m.reasons, m.place_label)) != m.reasons
            }
            await repo.set_reasons(session, project, kept)
        changed += len(kept)
        if len(page) < CHUNK:
            return changed
        after = page[-1].match_id


def _after(cursor: str | None) -> uuid.UUID | None:
    if cursor is None:
        return None
    (match_id,) = decode_cursor(cursor, sort_id=SORT_ID)[:1]
    parsed = parse_dashed(str(match_id))
    if parsed is None:
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return parsed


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
        towns = (await event_places.names_now(session, project)).towns
    shown = [
        CalendarMatch(
            match_id=str(m.match_id),
            calendar_event=entry_row(entries[m.calendar_event_key]),
            library_event=cards[m.event_entity_key],
            score=m.score,
            reasons=[
                ReasonItem(**r)
                for r in (
                    m.reasons
                    if towns
                    else reasons_within(m.reasons, cards[m.event_entity_key].place_label)
                )
            ],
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
        RequestRejectedError: ``404 not_found`` for an unknown id or another library's, or for a match
            an events run or a sync deleted while the decision waited.
    """
    wanted = parse_dashed(match_id)
    if wanted is None:
        raise rejection(404, 'not_found', f'no calendar match {match_id}')
    async with project_tx(session, project):
        found = await repo.match_by_id(session, project, wanted)
        # the event is locked first, as every person's write does: an events run that deletes it cascades the
        # match away, and an update of the match row alone would answer for a row that is gone
        if (
            found is None
            or not await repo.lock_event(session, found.event_entity_key)
            or not await repo.set_state(session, project, wanted, state)
        ):
            raise rejection(404, 'not_found', f'no calendar match {match_id}')
    return CalendarMatchResult(state=state)
