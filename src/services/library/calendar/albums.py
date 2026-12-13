"""The albums of calendar entries: suggested when an entry holds photos, kept by the person, pinned on request.

An album is a stored rule (kind ``calendar_album``) over the entry's window, read when it is opened, so a photo
that arrives later is in it with no rebuild. Its photos are always read through the album's own test
(:func:`src.db.queries.library_filter.smart_album_clause`): an excluded person's photo and, unless the person
added it, a utility photo are never in it, and the count of a suggestion is taken through the same test. Nothing
is saved without the person unless they set a source's ``auto_album_min_photos``.

:func:`suggest_calendar_albums` and :func:`pin_matches` take a session inside the caller's ``project_tx``
(lane L-K2 calls them at both matching tails); every other function opens its own.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import uuid
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.db.queries.library_filter.collections import suggested_albums_page_sql
from src.db.queries.library_filter.objects import CalendarAlbumScope
from src.db.repos import calendar_albums as repo
from src.db.repos.photos import photo_keys_by_image_id
from src.db.repos.records import lock_label_operation_status, save_label_operation
from src.db.session import project_tx
from src.domain.calendar_albums import (
    MAX_SUGGESTED,
    album_window,
    count_cap,
    during_rule,
    has_started,
    state_for,
    title_of,
)
from src.domain.calendar_words import (
    PRIVATE_SUMMARY,
    PRIVATE_VISIBILITIES,
    TAKEN_OUT_MARK,
    UTILITY_MARK,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.library_operations import SMART_ALBUM_TAKE_OUT
from src.domain.wire_ids import parse_dashed
from src.schemas.curation.library_today import (
    CalendarAlbumCard,
    CalendarAlbums,
    MemoryCandidate,
    SmartAlbumCandidates,
    SmartAlbumTakeOut,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, smart_albums
from src.services.library.tiles import keyed_tiles_for
from src.services.record.human import LIBRARY_WRITER, open_operation
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.schemas.curation.library_organise import PageQuery
    from src.schemas.curation.library_rules import SmartAlbum
    from src.schemas.curation.library_today import (
        CalendarAlbumCreate,
        SmartAlbumModePatch,
        SmartAlbumPhotosRequest,
    )

CHUNK = 50
"""Entries whose photos are counted in one statement."""
SORT_ID = 'calendar_albums'
CANDIDATES_PREFIX = 'candidates:'
_PIN_PREFIX = 'pin'


def _stored(row: repo.Candidate, state: str, begins: dt.datetime) -> repo.NewAlbum:
    summary = PRIVATE_SUMMARY if row.visibility in PRIVATE_VISIBILITIES else row.summary
    return repo.NewAlbum(
        row.calendar_event_key,
        title_of(summary, begins),
        json.dumps(during_rule(str(row.calendar_event_id))),
        state,
    )


def _pseudo(entry_id: uuid.UUID) -> str:
    return f'entry:{entry_id}'


def _entry_scope(scope: LibraryScope, entries: Sequence[repo.Candidate], on: bool) -> LibraryScope:
    """``scope`` with each of ``entries`` as an album that does not exist yet (no overrides), named
    ``entry:<id>``, so its photos are counted through the one test of an album."""
    rules, albums = {}, {}
    for entry in entries:
        name, entry_id = _pseudo(entry.calendar_event_id), str(entry.calendar_event_id)
        window = album_window(entry)
        rules[name] = during_rule(entry_id)
        albums[name] = CalendarAlbumScope(None, {} if window is None else {entry_id: window}, on)
    return dataclasses.replace(
        scope,
        smart_album_rules={**scope.smart_album_rules, **rules},
        calendar_albums={**scope.calendar_albums, **albums},
    )


async def _counts(
    session: AsyncSession,
    scope: LibraryScope,
    entries: Sequence[repo.Candidate],
    auto_min_photos: Mapping[int, int | None],
) -> list[int]:
    """The photos each entry's window holds by the album's own test, each stopped at what its decision
    needs, in one statement."""
    wheres: list[tuple[str, ...]] = []
    params: dict[str, Any] = {}
    for i, entry in enumerate(entries):
        spec = query.ListSpec(LibraryFilterSpec(smart_album=_pseudo(entry.calendar_event_id)))
        built = query.build(scope, spec, prefix=f'ca{i}p')
        wheres.append(built.where)
        params.update(built.params)
    caps = [count_cap(auto_min_photos.get(e.source_key)) for e in entries]
    return await repo.photo_counts(session, wheres, caps, params)


async def suggest_calendar_albums(
    session: AsyncSession,
    project: uuid.UUID,
    entry_keys: Sequence[int],
    *,
    auto_min_photos: Mapping[int, int | None],
) -> list[int]:
    """Make the albums of these entries (``calendar_event_key``) and return their keys
    (``smart_album_key``).

    An entry that has started, is not private, cancelled or of a skipped type, belongs to an enabled source and
    has no album row yet gets a ``suggested`` album when its window holds at least ``MIN_ALBUM_PHOTOS`` photos
    by the album's own test. ``auto_min_photos`` maps a source (``source_key``) to its ``auto_album_min_photos``:
    a suggestion with at least that many photos is made ``saved``; ``None`` or a missing source never saves
    anything. At most ``MAX_SUGGESTED`` suggested albums exist at once, the newest entries first, the rest
    wait for a later call. Runs under the advisory lock ``LIBRARY_CALENDAR_ALBUMS`` so two callers never race
    the cap.
    """
    if not entry_keys:
        return []
    await repo.lock(session, project)
    now = dt.datetime.now(dt.UTC)
    found = await repo.candidates(session, project, list(dict.fromkeys(entry_keys)))
    begins = {c.calendar_event_key: w[0] for c in found if (w := album_window(c)) is not None}
    ordered = sorted(
        (c for c in found if c.calendar_event_key in begins and has_started(c, now)),
        key=lambda c: begins[c.calendar_event_key],
        reverse=True,
    )
    if not ordered:
        return []
    scope = await query.library_scope(session, project, positions=False)
    on = await query.meanings_switch(session, project)
    room = MAX_SUGGESTED - await repo.suggested_count(session, project)
    made: list[int] = []
    for start in range(0, len(ordered), CHUNK):
        chunk = [
            c
            for c in ordered[start : start + CHUNK]
            if room > 0 or auto_min_photos.get(c.source_key) is not None
        ]
        if not chunk:
            continue
        counts = await _counts(session, _entry_scope(scope, chunk, on), chunk, auto_min_photos)
        rows: list[repo.NewAlbum] = []
        for entry, n in zip(chunk, counts, strict=True):
            state = state_for(n, auto_min_photos.get(entry.source_key))
            if state == 'suggested':
                if room <= 0:
                    continue
                room -= 1
            if state is not None:
                rows.append(_stored(entry, state, begins[entry.calendar_event_key]))
        made += await repo.insert_albums(session, project, smart_albums.RULE_STORED_VERSION, rows)
    return made


async def _pin(
    session: AsyncSession, project: uuid.UUID, albums: Sequence[tuple[int, uuid.UUID]]
) -> int:
    """A ``pinned`` override of each of ``albums`` for every photo its own test keeps now."""
    if not albums:
        return 0
    scope = await query.library_scope(
        session, project, smart_albums=[str(i) for _, i in albums], positions=False
    )
    written = 0
    for key, album_id in albums:
        spec = query.ListSpec(LibraryFilterSpec(smart_album=str(album_id)))
        built = query.build(scope, spec, prefix=_PIN_PREFIX)
        written += await repo.pin_photos(session, project, key, built.where, built.params)
    return written


async def pin_matches(session: AsyncSession, project: uuid.UUID, entry_keys: Sequence[int]) -> int:
    """For each saved ``add_only`` album of these entries (``calendar_event_key``), record a ``pinned``
    override for every photo its test matches now, so a photo once in never leaves unless it turns out to be a
    utility photo (a pin is the machine's, not the person's add). A photo the person took out stays out.
    Returns the overrides written."""
    return await _pin(
        session, project, await repo.add_only_albums(session, project, list(entry_keys))
    )


def _not_found(album_id: str) -> Exception:
    return rejection(404, 'not_found', f'calendar album {album_id!r} is not in this library')


def _no_entry(entry_id: str) -> Exception:
    return rejection(404, 'not_found', f'calendar entry {entry_id!r} is not in this library')


def _album_id(album_id: str) -> uuid.UUID:
    parsed = parse_dashed(album_id)
    if parsed is None:
        raise _not_found(album_id)
    return parsed


async def _calendar_album(
    session: AsyncSession, project: uuid.UUID, album_id: str
) -> tuple[uuid.UUID, repo.AlbumRef]:
    wanted = _album_id(album_id)
    ref = await repo.album_ref(session, project, wanted)
    if ref is None:
        raise _not_found(album_id)
    if ref.kind != 'calendar_album':
        raise rejection(
            409,
            'invalid_transition',
            f'smart album {album_id!r} is not an album of a calendar entry',
        )
    return wanted, ref


async def make_album(
    session: AsyncSession, project: uuid.UUID, body: CalendarAlbumCreate
) -> SmartAlbum:
    """The saved album of an entry, made at once; a second call for the same entry answers the album that
    exists (a suggested or dismissed one becomes saved, in ``body.mode``). Runs under the advisory lock
    ``LIBRARY_CALENDAR_ALBUMS``, so a sync that deletes the entry never misses the album.

    Raises:
        RequestRejectedError: ``404 not_found`` for an entry the library does not hold, ``422`` for an entry
            with no start.
    """
    entry_id = parse_dashed(body.calendar_event_id)
    if entry_id is None:
        raise _no_entry(body.calendar_event_id)
    async with project_tx(session, project):
        await repo.lock(session, project)
        entry = await repo.entry_by_id(session, project, entry_id)
        if entry is None:
            raise _no_entry(body.calendar_event_id)
        window = album_window(entry)
        if window is None:
            raise rejection(422, 'validation_failed', 'a calendar entry with no start has no album')
        key, album_id = await repo.make_saved(
            session,
            project,
            smart_albums.RULE_STORED_VERSION,
            _stored(entry, 'saved', window[0]),
            body.mode,
        )
        if body.mode == 'add_only':
            await _pin(session, project, [(key, album_id)])
        return await smart_albums.answer_of(session, project, album_id)


async def _move(
    session: AsyncSession, project: uuid.UUID, album_id: str, state: str, allowed: Sequence[str]
) -> SmartAlbum:
    async with project_tx(session, project):
        wanted, ref = await _calendar_album(session, project, album_id)
        if ref.state != state:
            if not await repo.set_state(session, project, ref.smart_album_key, state, allowed):
                raise rejection(
                    409,
                    'invalid_transition',
                    f'a {ref.state} calendar album cannot become {state}',
                )
            if state == 'saved' and ref.mode == 'add_only':
                await _pin(session, project, [(ref.smart_album_key, wanted)])
        return await smart_albums.answer_of(session, project, wanted)


async def save(session: AsyncSession, project: uuid.UUID, album_id: str) -> SmartAlbum:
    """Keep a suggested (or dismissed) calendar album; a saved one is answered as it is. An album in
    ``add_only`` mode pins the photos it holds now.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for an album that is not a
            calendar album.
    """
    return await _move(session, project, album_id, 'saved', ('suggested', 'dismissed'))


async def dismiss(session: AsyncSession, project: uuid.UUID, album_id: str) -> SmartAlbum:
    """Dismiss a suggestion for good: the row stays, so the entry is never suggested again ("Make album" on
    the entry brings it back as saved). A saved album cannot be dismissed.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for a saved album or one that is
            not a calendar album.
    """
    return await _move(session, project, album_id, 'dismissed', ('suggested',))


def _after(cursor: str | None) -> int | None:
    if cursor is None:
        return None
    (key,) = decode_cursor(cursor, sort_id=SORT_ID)[:1]
    try:
        return int(key)
    except (TypeError, ValueError) as exc:
        msg = 'cursor is not one this route served'
        raise CursorError(msg) from exc


async def list_calendar_albums(
    session: AsyncSession, project: uuid.UUID, q: PageQuery
) -> CalendarAlbums:
    """One page of the suggested albums, newest first, each with its entry and, through the album's own
    test, its photo count and cover.

    Raises:
        CursorError: a cursor this list did not serve (400).
    """
    after = _after(q.cursor)
    params: dict[str, Any] = {'project': project, 'lim': q.limit + 1, 'after': after}
    async with project_tx(session, project):
        found = await session.execute(
            text(suggested_albums_page_sql(after=after is not None)), params
        )
        rows = [dict(r) for r in found.mappings()]
        total = await repo.suggested_count(session, project)
        kept = rows[: q.limit]
        albums = await smart_albums.counted(session, project, kept)
    return CalendarAlbums(
        albums=[
            CalendarAlbumCard(
                smart_album_id=a.smart_album_id,
                title=a.title,
                state=a.state,
                mode=a.mode,
                calendar_event=a.calendar_event,
                photo_count=a.count,
                photo_count_capped=a.count_capped,
                count_unknown=a.count_unknown,
                cover_url=a.cover_url,
                redact=a.redact,
                redact_pending=a.redact_pending,
            )
            for a in albums
        ],
        next_cursor=(
            encode_cursor(SORT_ID, [int(kept[-1]['smart_album_key'])])
            if len(rows) > q.limit
            else None
        ),
        total=total,
    )


async def _override(
    session: AsyncSession,
    project: uuid.UUID,
    album_id: str,
    body: SmartAlbumPhotosRequest,
    decision: str,
) -> SmartAlbum:
    async with project_tx(session, project):
        wanted, ref = await _calendar_album(session, project, album_id)
        keys = list((await photo_keys_by_image_id(session, project, body.image_ids)).values())
        await repo.set_overrides(session, project, ref.smart_album_key, keys, decision)
        return await smart_albums.answer_of(session, project, wanted)


async def add_photos(
    session: AsyncSession, project: uuid.UUID, album_id: str, body: SmartAlbumPhotosRequest
) -> SmartAlbum:
    """Add photos to a calendar album by hand (a photo taken out flips back in). A photo the rules keep out
    of anything the library makes stays out. The opposite call is :func:`remove_photos`.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for an album that is not a
            calendar album.
        WireIdError: an id that is not a photo id (400).
    """
    return await _override(session, project, album_id, body, 'added')


async def remove_photos(
    session: AsyncSession, project: uuid.UUID, album_id: str, body: SmartAlbumPhotosRequest
) -> SmartAlbumTakeOut:
    """Take photos out of a calendar album by hand (a photo added flips out), as one operation
    ``smart_album_take_out`` that :func:`undo_take_out` puts back exactly: the photos that were added come back
    added and the ones that had no decision lose theirs. ``op_id`` is ``None`` when no photo changed.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for an album that is not a
            calendar album.
        WireIdError: an id that is not a photo id (400).
    """
    async with project_tx(session, project):
        wanted, ref = await _calendar_album(session, project, album_id)
        found = await photo_keys_by_image_id(session, project, body.image_ids)
        keys = sorted(set(found.values()))
        before = await repo.overrides_of(session, ref.smart_album_key, keys)
        changed = [k for k in keys if before.get(k) != 'removed']
        op_id = None
        if changed:
            params = {
                'smart_album': str(wanted),
                'n_photos': len(changed),
                'added': [k for k in changed if before.get(k) == 'added'],
                'cleared': [k for k in changed if k not in before],
            }
            op_id = await open_operation(
                session,
                project,
                kind=SMART_ALBUM_TAKE_OUT,
                created_by=LIBRARY_WRITER,
                params=params,
            )
            await repo.set_overrides(session, project, ref.smart_album_key, changed, 'removed')
            await save_label_operation(session, project, op_id, status='written', params=params)
        return SmartAlbumTakeOut(
            album=await smart_albums.answer_of(session, project, wanted),
            n_photos=len(changed),
            op_id=None if op_id is None else str(op_id),
        )


def _as_candidates(scope: LibraryScope, album_id: str) -> tuple[LibraryScope, str]:
    """``scope`` with the album ``album_id`` read as the photos it could take, under a name of its own."""
    name = f'{CANDIDATES_PREFIX}{album_id}'
    return (
        dataclasses.replace(
            scope,
            smart_album_rules={**scope.smart_album_rules, name: scope.smart_album_rules[album_id]},
            calendar_albums={
                **scope.calendar_albums,
                name: dataclasses.replace(scope.calendar_albums[album_id], candidates=True),
            },
        ),
        name,
    )


def _mark(utility: bool, taken_out: bool) -> str | None:
    if taken_out:
        return TAKEN_OUT_MARK
    return UTILITY_MARK if utility else None


async def candidates(
    session: AsyncSession, project: uuid.UUID, album_id: str, q: PageQuery
) -> SmartAlbumCandidates:
    """One page of the photos the album of a calendar entry could take: those of its window that the
    created-output rules allow and the album does not hold, a utility photo (served mark) or one the person
    took out (served mark), in the timeline's order.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for an album that is not a
            calendar album.
        CursorError: a cursor this list did not serve (400).
    """
    async with project_tx(session, project):
        wanted, ref = await _calendar_album(session, project, album_id)
        scope = await query.library_scope(session, project, smart_albums=[str(wanted)])
        meanings_on = scope.calendar_albums[str(wanted)].meanings_on
        scope, name = _as_candidates(scope, str(wanted))
        page = await query.page_keys(
            session,
            scope,
            query.ListSpec(LibraryFilterSpec(smart_album=name)),
            cursor=q.cursor,
            limit=q.limit,
        )
        tiles = await keyed_tiles_for(session, scope, page.photo_keys)
        marks = await repo.candidate_marks(
            session,
            project,
            ref.smart_album_key,
            [k for k, _ in tiles],
            meanings_on=meanings_on,
        )
    return SmartAlbumCandidates(
        smart_album_id=str(wanted),
        photos=[
            MemoryCandidate(**tile.model_dump(), mark=_mark(*marks.get(key, (False, False))))
            for key, tile in tiles
        ],
        next_cursor=page.next_cursor,
    )


async def undo_take_out(
    session: AsyncSession, project: uuid.UUID, op_id: uuid.UUID, params: Mapping[str, Any]
) -> int:
    """Undo a ``smart_album_take_out``: the overrides as they were before, for the photos the person has not
    decided on again; an album deleted since has nothing to put back. The operation is marked undone. Returns
    the photos put back.

    Raises:
        RequestRejectedError: ``409 already_undone`` when a request undid it first (the status is read again
            under a row lock).
    """
    async with project_tx(session, project):
        if await lock_label_operation_status(session, project, op_id) != 'written':
            raise rejection(409, 'already_undone', f'{op_id} was already undone')
        ref = await repo.album_ref(session, project, uuid.UUID(params['smart_album']))
        put_back = (
            0
            if ref is None
            else await repo.restore_overrides(
                session, ref.smart_album_key, added=params['added'], cleared=params['cleared']
            )
        )
        await save_label_operation(
            session,
            project,
            op_id,
            status='undone',
            params=params,
            undone_at=dt.datetime.now(dt.UTC),
        )
    return put_back


async def set_mode(
    session: AsyncSession, project: uuid.UUID, album_id: str, body: SmartAlbumModePatch
) -> SmartAlbum:
    """Set a calendar album's mode. Switching a saved album to ``add_only`` pins the photos it holds now;
    switching back to ``sync`` keeps the pins.

    Raises:
        RequestRejectedError: ``404 not_found``; ``409 invalid_transition`` for an album that is not a
            calendar album.
    """
    async with project_tx(session, project):
        wanted, ref = await _calendar_album(session, project, album_id)
        await repo.set_mode(session, project, ref.smart_album_key, body.mode)
        if body.mode == 'add_only' and ref.state == 'saved':
            await _pin(session, project, [(ref.smart_album_key, wanted)])
        return await smart_albums.answer_of(session, project, wanted)
