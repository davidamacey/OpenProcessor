"""The phone's change feed: ``POST {L}/phone/sync/stream`` as JSON lines (chapter 16 INTERFACE section 5).

A stream is opened in one short transaction (:func:`open_stream`): the device, its checkpoints, the
library's floor and the horizon ``pg_snapshot_xmin(pg_current_snapshot())``, read once. Every refusal
happens there, before a byte is sent (404 ``device_not_found``, 422 ``sync_type_unknown``, a busy pool's
503). Then :func:`lines` reads each requested kind in the order asked, a page of
``OP_PHONE_SYNC_PAGE`` marks at a time, each page in its own ``project_tx`` with a session opened for it
and closed before its lines are written, so no pooled connection is held while the client reads (the rule
of ``src/routers/curation/_event_streams.py``).

What a line carries is decided at read, under the rules in force when the page is read
(:func:`decide_photo`, :func:`decide_album`, :func:`decide_member`): a mark of a photo the phone may not
see (:func:`~src.services.phone.view.phone_view_keys`), or that is gone, is ``photo.delete.v2``; an album
member whose photo the phone may not see, or whose album is hidden, named by a hide rule or gone, is
``album_member.delete.v1``; such an album is ``album.delete.v1``. So a rule written a moment ago already
applies, before the marking job has run.

The stream ends with ``sync.complete.v1``, whose acks are ``(horizon, 0, 0)`` for every kind: a completed
device's checkpoint is the horizon itself, never the last row's position, so a later prune's floor (at most
a horizon) never resets it, and a row of a transaction still running at the horizon sorts after the ack.
A stream starts with ``sync.reset.v1`` and nothing else when the request asks, when a checkpoint is ahead
of this cluster's counter, below the library's floor, or of a kind no longer served; the device's
checkpoints are dropped with that answer, so the app's next stream starts from the beginning and is not a
reset again. ``photo.v1`` is no longer served (a request that names it is 422): a checkpoint of mark kind 1
is the same row for v1 and v2, so the server cannot tell a v1 device's from a v2 one's; an app that
stored ``photo.v1`` rows asks for ``reset`` on its first ``photo.v2`` stream. The design is Immich's Sync v2 (https://immich.app/blog/sync-v2); the cursor is the events
table's (``src/db/repos/events.py``). FastAPI streams the generator route as ``application/jsonl``
(https://fastapi.tiangolo.com/tutorial/stream-json-lines/).
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config import phone as settings
from src.db.models.phone import MARK_ALBUM, MARK_ALBUM_MEMBER, MARK_PHOTO
from src.db.repos import library_albums, phone_sync
from src.db.session import async_session_factory, project_tx
from src.domain import phone_words
from src.domain.wire_ids import to_wire
from src.schemas.curation.phone import (
    AlbumDeleteLine,
    AlbumGone,
    AlbumLine,
    AlbumMemberDeleteLine,
    AlbumMemberGone,
    AlbumMemberLine,
    AlbumMemberRow,
    AlbumRow,
    CompleteData,
    CompleteLine,
    Media,
    PhotoGone,
    PhotoRow,
    PhotoV2DeleteLine,
    PhotoV2Line,
    ResetData,
    ResetLine,
)
from src.services.library import albums, query
from src.services.library.exclusion_filters import view_filter_of
from src.services.library.tiles import keyed_tiles_for
from src.services.phone import acks, shared
from src.services.phone.view import IN_VIEW, PHONE_VIEW_PREFIX, phone_view_keys
from src.services.phone.wire_time import instant
from src.services.rejections import rejection
from src.services.sharing import credentials


if TYPE_CHECKING:
    import datetime as dt
    import uuid
    from collections.abc import AsyncIterator, Collection, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.schemas.curation.library_organise import PhotoTile
    from src.schemas.curation.phone import FeedKind, ResetReason, SyncStreamRequest

logger = logging.getLogger(__name__)

START: Final = (0, 0, 0)
"""The position before every mark: a kind the device has no checkpoint of starts here."""

type Line = (
    PhotoV2Line
    | PhotoV2DeleteLine
    | AlbumLine
    | AlbumDeleteLine
    | AlbumMemberLine
    | AlbumMemberDeleteLine
    | shared.SharedLine
    | ResetLine
    | CompleteLine
)


@dataclass(frozen=True)
class Opened:
    """A stream that passed every check: where each kind starts and the horizon it reads up to."""

    project: uuid.UUID
    kinds: tuple[FeedKind, ...]
    starts: Mapping[FeedKind, tuple[int, int, int]]
    horizon: int
    reset: ResetReason | None
    page_size: int
    person: int | None = None
    """The signed-in person: the shared kinds are read for them."""


def reset_reason(
    requested: bool,
    stored: Sequence[phone_sync.Checkpoint],
    horizon: phone_sync.Horizon,
    floor: int,
) -> ResetReason | None:
    """Why the device must clear its store and start again, or ``None``: the app asked; a checkpoint
    names a transaction this cluster has not assigned (a restore into another cluster); a checkpoint is
    below the floor and its chain began under a lower one (tombstones it had not read may be pruned, or a
    restore settled the library; a device that started over at the floor missed none); a checkpoint is of a
    kind no longer served."""
    if requested:
        return 'requested'
    if any(c.position[0] >= horizon.xmax for c in stored):
        return 'ahead'
    if any(c.position[0] < floor and c.chain_floor < floor for c in stored):
        return 'pruned'
    if any(c.kind not in acks.NAMES for c in stored):
        return 'kind_changed'
    return None


async def open_stream(
    project: uuid.UUID,
    request: SyncStreamRequest,
    credential: uuid.UUID | None,
    person: int | None = None,
) -> Opened:
    """Check the request and read where the stream starts, in one short transaction.

    Raises:
        RequestRejectedError: 422 ``sync_type_unknown``, 404 ``device_not_found``, 401
            ``credential_refused`` for a shared kind asked with no person to read it for.
        sqlalchemy.exc.TimeoutError: the pool has no connection (the app answers 503)."""
    kinds = tuple(acks.kind_names(request.kinds))
    numbers = {kind: acks.kind_number(kind) for kind in kinds}
    if person is None and any(shared.is_shared(kind) for kind in kinds):
        raise rejection(401, 'credential_refused', phone_words.REFUSAL_WORDS['credential_refused'])
    async with async_session_factory()() as session, project_tx(session, project):
        device_key = await acks.device_key(session, project, request.device_id, credential)
        horizon = await phone_sync.horizon(session)
        stored = await phone_sync.checkpoints(session, device_key)
        floor = await phone_sync.floor(session, project)
        reason = reset_reason(request.reset, stored, horizon, floor)
        if reason is not None:
            await phone_sync.drop_checkpoints(session, device_key)
    held = {c.kind: c.position for c in stored}
    starts = {kind: held.get(number, START) for kind, number in numbers.items()}
    return Opened(project, kinds, starts, horizon.horizon, reason, settings.sync_page(), person)


async def lines(opened: Opened) -> AsyncIterator[Line]:
    """The stream's lines. A page's session is closed before its lines are yielded; a client that
    hangs up ends the stream, which is not an error. When a shared kind is asked, the snapshot of the
    shares readable now is the first line (:mod:`src.services.phone.shared`)."""
    if opened.reset is not None:
        yield ResetLine(type='sync.reset.v1', data=ResetData(reason=opened.reset))
        return
    try:
        readable: shared.Readable = {}
        if opened.person is not None and any(shared.is_shared(k) for k in opened.kinds):
            readable = await shared.readable_shares(opened.person)
            yield shared.snapshot_line(readable)
        for kind in opened.kinds:
            pages = (
                _shared_pages(opened, kind, readable)
                if shared.is_shared(kind)
                else _library_pages(opened, kind)
            )
            async for line in pages:
                yield line
        yield complete_line(opened.kinds, opened.horizon, shared.fingerprint(readable))
    except (asyncio.CancelledError, GeneratorExit):
        logger.debug('phone feed stream closed by the client project=%s', opened.project)
        raise


async def _library_pages(opened: Opened, kind: FeedKind) -> AsyncIterator[Line]:
    after = opened.starts[kind]
    while True:
        async with async_session_factory()() as session, project_tx(session, opened.project):
            marks = await phone_sync.page(
                session, opened.project, acks.KINDS[kind], after, opened.horizon, opened.page_size
            )
            built = await _page_lines(session, opened.project, kind, marks)
        for line in built:
            yield line
        if len(marks) < opened.page_size:
            return
        after = marks[-1].position


async def _shared_pages(
    opened: Opened, kind: FeedKind, readable: shared.Readable
) -> AsyncIterator[Line]:
    """The marks of the albums shared with the person, across libraries: a page holds the marks of both
    shared kinds, so a page with no line of this kind is still a page (the cursor moves by the marks read)."""
    person = opened.person
    assert person is not None  # open_stream refuses a shared kind without one
    after = shared.start_after(opened.starts[kind], shared.fingerprint(readable))
    while True:
        marks = await credentials.shared_marks(person, after, opened.horizon, opened.page_size)
        for line in await shared.page_lines(person, kind, marks, readable, opened.horizon):
            yield line
        if len(marks) < opened.page_size:
            return
        after = marks[-1].position


def complete_line(
    kinds: Sequence[FeedKind], horizon: int, shares: int | None = None
) -> CompleteLine:
    """The last line: every kind acked at ``(horizon, 0, 0)``; a shared kind carries the fingerprint of
    the shares read, ``(horizon, shares, 0)`` (:func:`src.services.phone.shared.fingerprint`)."""
    each = [
        shared.complete_ack(kind, horizon, shares)
        if shares is not None and shared.is_shared(kind)
        else acks.format_ack(kind, (horizon, 0, 0))
        for kind in kinds
    ]
    return CompleteLine(
        type='sync.complete.v1',
        data=CompleteData(horizon=str(horizon), acks=each),
        ack=each[0],
    )


# --- a page: its rows read by set, each mark decided --------------------------------------------------


async def _page_lines(
    session: AsyncSession, project: uuid.UUID, kind: str, marks: Sequence[phone_sync.Mark]
) -> list[Line]:
    if not marks:
        return []
    scope = await query.library_scope(session, project)
    number = acks.KINDS[kind]
    if number == MARK_PHOTO:
        return await _photo_lines(session, project, scope, kind, marks)
    if number == MARK_ALBUM:
        return await _album_lines(session, scope, kind, marks)
    if number == MARK_ALBUM_MEMBER:
        return await _member_lines(session, scope, kind, marks)
    raise acks.unknown_kind()


async def _photo_lines(
    session: AsyncSession,
    project: uuid.UUID,
    scope: LibraryScope,
    kind: str,
    marks: Sequence[phone_sync.Mark],
) -> list[Line]:
    live = [m.key1 for m in marks if not m.deleted]
    kept = await phone_view_keys(session, scope, live)
    tiles = dict(await keyed_tiles_for(session, scope, sorted(kept)))
    extras = await phone_sync.photo_extras(session, project, sorted(tiles), scope.stack_run_id)
    return [decide_photo(kind, m, kept, tiles, extras) for m in marks]


def decide_photo(
    kind: str,
    mark: phone_sync.Mark,
    kept: Collection[int],
    tiles: Mapping[int, PhotoTile],
    extras: Mapping[int, phone_sync.PhotoExtras],
) -> PhotoV2Line | PhotoV2DeleteLine:
    """A photo mark on the wire: its row when the phone may see it, else a delete line that carries
    only the wire id the mark kept."""
    ack = acks.format_ack(kind, mark.position)
    tile = tiles.get(mark.key1)
    extra = extras.get(mark.key1)
    if mark.deleted or mark.key1 not in kept or tile is None or extra is None:
        return PhotoV2DeleteLine(
            type='photo.delete.v2', data=PhotoGone(image_id=to_wire(mark.wire1)), ack=ack
        )
    return PhotoV2Line(type='photo.v2', data=photo_row(tile, extra), ack=ack)


def photo_row(tile: PhotoTile, extra: phone_sync.PhotoExtras) -> PhotoRow:
    """A ``photo.v2`` row: the tile reader's fields (one meaning on the web and on the phone) and what
    the tile does not carry. A video's kind and length come from the tile (chapter 14); ``hdr_kind`` is
    null, "not read yet", until the capture reader has read the file."""
    return PhotoRow(
        image_id=tile.image_id,
        aspect=tile.aspect,
        thumbhash=tile.thumbhash,
        taken_local=tile.taken_local,
        taken_utc=instant(extra.taken_utc),
        favourite=tile.favourite,
        in_timeline='archived' not in tile.badges,
        media=_media(tile),
        duration_s=tile.duration_s,
        stack_id=None if extra.stack_id is None else to_wire(extra.stack_id),
        stack_pick=tile.pick,
        badges=tile.badges,
        alt=tile.alt,
        hdr_kind=extra.hdr_kind,
        content_etag=extra.content_etag,
        updated=instant(extra.updated_at) or '',
    )


def _media(tile: PhotoTile) -> Media:
    if tile.media_kind == 'video':
        return 'video'
    return 'live' if 'live' in tile.badges else 'photo'


@dataclass(frozen=True)
class _Albums:
    rows: Mapping[int, library_albums.AlbumRow]
    hidden_ids: frozenset[str]
    counts: Mapping[int, int]
    updated: Mapping[int, dt.datetime]

    def shown(self, album_key: int) -> library_albums.AlbumRow | None:
        row = self.rows.get(album_key)
        if row is None or not row.visible or row.entity_id in self.hidden_ids:
            return None
        return row


async def _albums(session: AsyncSession, scope: LibraryScope, keys: Sequence[int]) -> _Albums:
    """The albums of ``keys`` as a phone sees them: the cover among the photos in the phone's view, the
    count of those photos, and the ids of the albums a hide rule names."""
    view = view_filter_of(scope, prefix=PHONE_VIEW_PREFIX)
    where = [IN_VIEW, *view.where]
    wanted = sorted(set(keys))
    rows = await library_albums.album_rows(session, wanted, where, view.params)
    counts = await library_albums.visible_member_counts(session, wanted, where, view.params)
    updated = await phone_sync.album_updated(session, wanted)
    return _Albums(rows, view.hidden_albums, counts, updated)


async def _album_lines(
    session: AsyncSession, scope: LibraryScope, kind: str, marks: Sequence[phone_sync.Mark]
) -> list[Line]:
    found = await _albums(session, scope, [m.key1 for m in marks if not m.deleted])
    return [decide_album(kind, m, found) for m in marks]


def decide_album(kind: str, mark: phone_sync.Mark, found: _Albums) -> AlbumLine | AlbumDeleteLine:
    ack = acks.format_ack(kind, mark.position)
    row = None if mark.deleted else found.shown(mark.key1)
    if row is None:
        return AlbumDeleteLine(
            type='album.delete.v1', data=AlbumGone(album_id=str(mark.wire1)), ack=ack
        )
    updated = found.updated.get(mark.key1)
    return AlbumLine(
        type='album.v1',
        data=AlbumRow(
            album_id=row.entity_id,
            name=row.name or '',
            cover_image_id=row.cover,
            count=found.counts.get(mark.key1, 0),
            sort=albums.wire_of(row).sort,
            updated=instant(updated) or '',
        ),
        ack=ack,
    )


async def _member_lines(
    session: AsyncSession, scope: LibraryScope, kind: str, marks: Sequence[phone_sync.Mark]
) -> list[Line]:
    live = [(m.key1, m.key2) for m in marks if not m.deleted]
    held = await phone_sync.members(session, live)
    found = await _albums(session, scope, sorted({a for a, _ in held}))
    kept = await phone_view_keys(session, scope, [p for _, p in held])
    shown = {a for a in found.rows if found.shown(a) is not None}
    return [decide_member(kind, m, held, shown, kept) for m in marks]


def decide_member(
    kind: str,
    mark: phone_sync.Mark,
    held: Mapping[tuple[int, int], phone_sync.Member],
    shown_albums: Collection[int],
    kept: Collection[int],
) -> AlbumMemberLine | AlbumMemberDeleteLine:
    """An album member mark on the wire: the membership when it exists, its album is shown and its
    photo is in the phone's view; else a delete line from the mark's wire ids."""
    ack = acks.format_ack(kind, mark.position)
    member = held.get((mark.key1, mark.key2))
    if (
        mark.deleted
        or member is None
        or mark.key1 not in shown_albums
        or mark.key2 not in kept
        or mark.wire2 is None
    ):
        return AlbumMemberDeleteLine(
            type='album_member.delete.v1',
            data=AlbumMemberGone(
                album_id=str(mark.wire1),
                image_id='' if mark.wire2 is None else to_wire(mark.wire2),
            ),
            ack=ack,
        )
    return AlbumMemberLine(
        type='album_member.v1',
        data=AlbumMemberRow(
            album_id=str(mark.wire1),
            image_id=to_wire(mark.wire2),
            position=0.0 if member.position is None else member.position,
        ),
        ack=ack,
    )


__all__ = [
    'START',
    'Opened',
    'complete_line',
    'decide_album',
    'decide_member',
    'decide_photo',
    'lines',
    'open_stream',
    'photo_row',
    'reset_reason',
]
