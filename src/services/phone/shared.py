"""Albums other people share with the person, as the phone feed carries them (chapter 17 INTERFACE section 8).

Two feed kinds, ``shared_album.v1`` and ``shared_album_member.v1``, and the snapshot line
``shared_album.set.v1`` sent first on every stream that asks for either. Everything is read through
chapter 15's share path and nothing here writes a rule of its own:

* *which* albums: S3 (:func:`~src.services.sharing.credentials.shares_of_person`, the grant rule is the
  database's ``op_share_role``);
* *which marks*: the ``SECURITY DEFINER`` function ``op_phone_shared_marks`` through
  :func:`~src.services.sharing.credentials.shared_marks` (row security by library keeps one transaction from
  reading the marks of several libraries), ordered ``(sync_xid, key1, key2)`` across libraries;
* *what a photo shows*: the owning library read under :func:`~src.services.sharing.guard.album_binding`
  (``share_actor`` binds the library; the database refuses a share that is not live) in a read-only
  transaction, the photos by ``where_shared`` (shown, processed, no block or hide rule: an archived photo is
  not shared), the fields by the share's ``details`` choice (:mod:`src.domain.share_details`).

A mark is decided when it is read, as in the owner's feed: a photo the owner hides, archives, trashes or
covers by a rule, an album unshared, and a share that is no longer live are delete lines. Unsharing, a left
group, a revoked grant and a disabled person leave no mark the person may read, so the snapshot
(:func:`snapshot_line`) is how the phone hears of them: it drops every shared album, member and cached file
whose ``share_id`` is not in it.

Backfill. A cursor over marks cannot see an album that became readable after its marks were written (a new
share, a new grant, a joined group). Immich's sync v2 handles a newly added partner or album as a backfill
that runs entity by entity, its checkpoint holding the entity's creation id and the last item sent or
``complete`` (``PartnerAssetBackfillV2`` and ``AlbumAssetBackfillV2``, ``server/src/services/sync.service.ts``,
https://github.com/immich-app/immich/blob/main/server/src/services/sync.service.ts; the design is in
https://immich.app/blog/sync-v2). Here the checkpoint of each shared kind is ``(horizon, fingerprint, 0)``,
where ``fingerprint`` names the set of shares readable when the stream was read (:func:`fingerprint`): when the
stored one is not today's, the stream reads the marks of every readable share from the beginning and only its
final line stores the new fingerprint, so an interrupted backfill is repeated, never half counted. Within the
existing checkpoint table there is no room for one marker per share (that is Immich's per-entity ``createId``),
so a change of the set backfills the whole set; the lines are upserts, so a repeat changes nothing.
"""

from __future__ import annotations

import hashlib
import uuid
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.core.exceptions import RequestRejectedError
from src.db.models.phone import (
    CHECKPOINT_SHARED_ALBUM,
    CHECKPOINT_SHARED_ALBUM_MEMBER,
    MARK_ALBUM,
    MARK_ALBUM_MEMBER,
)
from src.db.repos import library_albums, phone_sync, settings as settings_repo, share_reads
from src.domain.share_details import (
    PlaceLevel,
    place_level,
    serves_date,
    serves_file_name,
    shared_alt,
)
from src.domain.wire_ids import to_wire
from src.schemas.curation.phone import (
    SharedAlbumDeleteLine,
    SharedAlbumLine,
    SharedAlbumMemberDeleteLine,
    SharedAlbumMemberLine,
    SharedAlbumSetLine,
)
from src.schemas.curation.phone_shared import (
    MAX_SHARED_ALBUMS,
    SharedAlbumGone,
    SharedAlbumMemberGone,
    SharedAlbumMemberRow,
    SharedAlbumRow,
    SharedAlbumSet,
)
from src.services.curation.image_facts import stored_file_name
from src.services.library import albums, query
from src.services.library.tiles import keyed_tiles_for
from src.services.phone import acks
from src.services.phone.wire_time import instant
from src.services.sharing import credentials, guard, views


if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.share_directory import SharedWithPerson
    from src.schemas.curation.library_organise import PhotoTile

SHARED_KINDS: Final = {
    'shared_album.v1': (CHECKPOINT_SHARED_ALBUM, MARK_ALBUM),
    'shared_album_member.v1': (CHECKPOINT_SHARED_ALBUM_MEMBER, MARK_ALBUM_MEMBER),
}
"""Each shared feed kind with its checkpoint position and the kind of mark it reads."""
SHARES_PAGE: Final = 200
_MASK: Final = 2**63 - 1

type SharedLine = (
    SharedAlbumLine
    | SharedAlbumDeleteLine
    | SharedAlbumMemberLine
    | SharedAlbumMemberDeleteLine
    | SharedAlbumSetLine
)
type Readable = Mapping[tuple[uuid.UUID, int], SharedWithPerson]
"""The shares the person may read now, by ``(owning library, album key)``."""


def is_shared(kind: str) -> bool:
    return kind in SHARED_KINDS


# --- which albums ------------------------------------------------------------------------------------


async def readable_shares(person: int) -> Readable:
    """Every album share the person may read now (S3, newest first, keyset pages), at most
    :data:`~src.schemas.curation.phone_shared.MAX_SHARED_ALBUMS`."""
    found: dict[tuple[uuid.UUID, int], SharedWithPerson] = {}
    after: int | None = None
    while len(found) < MAX_SHARED_ALBUMS:
        page = await credentials.shares_of_person(person, after=after, limit=SHARES_PAGE)
        for entry in page:
            found[(entry.share.project_id, entry.share.album_entity_key)] = entry
        if len(page) < SHARES_PAGE:
            break
        after = page[-1].share.share_key
    return found


def fingerprint(readable: Readable) -> int:
    """A positive 63-bit number that names the set of shares readable now (order does not matter).

    It rides in the second number of the shared kinds' final ack: ``(horizon, fingerprint, 0)``. A stream
    whose stored fingerprint is not the current one is a backfill (see the module docstring)."""
    names = ''.join(sorted(str(e.share.share_id) for e in readable.values()))
    digest = hashlib.blake2b(names.encode(), digest_size=8).digest()
    return (int.from_bytes(digest) & _MASK) or 1


def line_ack(kind: str, horizon: int) -> str:
    """The ack every shared line carries: the horizon with no fingerprint, so a stream cut short never
    counts as a finished backfill; only the final line (:func:`complete_ack`) carries the fingerprint."""
    return acks.format_ack(kind, (horizon, 0, 0))


def complete_ack(kind: str, horizon: int, readable_fingerprint: int) -> str:
    return acks.format_ack(kind, (horizon, readable_fingerprint, 0))


def start_after(start: tuple[int, int, int], readable_fingerprint: int) -> tuple[int, int, int]:
    """Where the marks are read from: after the stored horizon when the stored fingerprint is today's, else
    from the beginning (a backfill: a share the device has not seen, or one it lost, is read in full)."""
    return (start[0], 0, 0) if start[1] == readable_fingerprint else (0, 0, 0)


def snapshot_line(readable: Readable) -> SharedAlbumSetLine:
    """Sent first: the wire ids of every shared album readable now (no ack: it is a snapshot)."""
    ids = sorted(str(e.share.share_id) for e in readable.values())[:MAX_SHARED_ALBUMS]
    return SharedAlbumSetLine(type='shared_album.set.v1', data=SharedAlbumSet(share_ids=ids))


# --- the decisions: marks and what the share's library says now -----------------------------------------


def decide_album(
    ack: str,
    share: SharedWithPerson,
    mark: phone_sync.Mark,
    row: library_albums.AlbumRow | None,
    count: int,
    updated: dt.datetime | None,
    shared_by: str | None,
) -> SharedAlbumLine | SharedAlbumDeleteLine:
    """An album mark on the wire: the album when it is shown under the share's rule, else a delete line."""
    share_id = str(share.share.share_id)
    if mark.deleted or row is None or not row.visible:
        return SharedAlbumDeleteLine(
            type='shared_album.delete.v1',
            data=SharedAlbumGone(share_id=share_id, album_id=str(mark.wire1)),
            ack=ack,
        )
    return SharedAlbumLine(
        type='shared_album.v1',
        data=SharedAlbumRow(
            share_id=share_id,
            album_id=row.entity_id,
            name=row.name or '',
            cover_image_id=row.cover,
            count=count,
            sort=albums.album_sort(row),
            shared_by=shared_by,
            details=share.share.details,
            allow_download=share.share.allow_download,
            updated=instant(updated) or '',
        ),
        ack=ack,
    )


@dataclass(frozen=True)
class MemberFacts:
    """What the share's library says of the photos of one page, read once for the page."""

    held: Mapping[tuple[int, int], phone_sync.Member]
    album_shown: bool
    kept: frozenset[int]
    tiles: Mapping[int, share_reads.TileRow]
    looks: Mapping[int, PhotoTile]
    taken_utc: Mapping[int, str | None]
    file_names: Mapping[int, str]
    level: PlaceLevel


NOTHING = MemberFacts({}, False, frozenset(), {}, {}, {}, {}, 'none')
"""Facts of a share that cannot be read: every member mark of it is a delete line."""


def decide_member(
    ack: str, share: SharedWithPerson, mark: phone_sync.Mark, facts: MemberFacts
) -> SharedAlbumMemberLine | SharedAlbumMemberDeleteLine:
    """A member mark on the wire: the photo with the fields of the share's details choice when the membership
    exists, the album is shown and the photo passes ``where_shared``; else a delete line."""
    share_id = str(share.share.share_id)
    member = facts.held.get((mark.key1, mark.key2))
    tile = facts.tiles.get(mark.key2)
    look = facts.looks.get(mark.key2)
    if (
        mark.deleted
        or member is None
        or not facts.album_shown
        or mark.key2 not in facts.kept
        or tile is None
        or look is None
        or mark.wire2 is None
    ):
        return SharedAlbumMemberDeleteLine(
            type='shared_album_member.delete.v1',
            data=SharedAlbumMemberGone(
                share_id=share_id,
                album_id=str(mark.wire1),
                image_id='' if mark.wire2 is None else to_wire(mark.wire2),
            ),
            ack=ack,
        )
    details = share.share.details
    dated = serves_date(details)
    town = tile.town if facts.level != 'none' else None
    return SharedAlbumMemberLine(
        type='shared_album_member.v1',
        data=SharedAlbumMemberRow(
            share_id=share_id,
            album_id=str(mark.wire1),
            image_id=to_wire(mark.wire2),
            position=0.0 if member.position is None else member.position,
            aspect=look.aspect,
            thumbhash=look.thumbhash,
            taken_local=look.taken_local if dated else None,
            taken_utc=facts.taken_utc.get(mark.key2) if dated else None,
            place=town,
            file_name=facts.file_names.get(mark.key2) if serves_file_name(details) else None,
            alt=shared_alt(details, tile.taken, tile.town, facts.level),
        ),
        ack=ack,
    )


# --- a page: its marks grouped by share, each library read once ---------------------------------------------


async def page_lines(
    person: int,
    kind: str,
    marks: Sequence[phone_sync.SharedMark],
    readable: Readable,
    horizon: int,
) -> list[SharedLine]:
    """The lines of one page of the shared marks for ``kind``, in mark order. A mark of an album that is not
    in ``readable`` (unshared since the snapshot) gives no line: the snapshot already drops it."""
    mark_kind = SHARED_KINDS[kind][1]
    ack = line_ack(kind, horizon)
    mine = [m for m in marks if m.kind == mark_kind and (m.project_id, m.key1) in readable]
    by_share: dict[tuple[uuid.UUID, int], list[phone_sync.SharedMark]] = defaultdict(list)
    for mark in mine:
        by_share[(mark.project_id, mark.key1)].append(mark)
    decided: dict[tuple[uuid.UUID, int, int], SharedLine] = {}
    for key, group in by_share.items():
        for mark, line in zip(
            group, await _share_lines(person, kind, ack, readable[key], group), strict=True
        ):
            decided[(mark.project_id, mark.key1, mark.key2)] = line
    return [decided[(m.project_id, m.key1, m.key2)] for m in mine]


async def _share_lines(
    person: int, kind: str, ack: str, share: SharedWithPerson, marks: Sequence[phone_sync.Mark]
) -> list[SharedLine]:
    """One share's marks of one kind, decided against its library bound as the share (the database refuses a
    share that is not live: then every mark is a delete line)."""
    is_album = SHARED_KINDS[kind][1] == MARK_ALBUM
    try:
        async with (
            guard.album_binding(str(share.share.share_id), user_key=person, method='GET') as scope,
            views.share_read(scope) as session,
        ):
            if is_album:
                return await _album_lines(session, scope, ack, share, marks)
            facts = await _member_facts(session, scope, share, marks)
    except RequestRejectedError:
        facts = NOTHING
        if is_album:
            return [decide_album(ack, share, m, None, 0, None, None) for m in marks]
    return [decide_member(ack, share, m, facts) for m in marks]


async def _album_lines(
    session: AsyncSession,
    scope: guard.ShareScope,
    ack: str,
    share: SharedWithPerson,
    marks: Sequence[phone_sync.Mark],
) -> list[SharedLine]:
    keys = [m.key1 for m in marks if not m.deleted]
    rows = await library_albums.album_rows(
        session, keys, scope.rule.where_shared, scope.rule.params
    )
    counts = await library_albums.visible_member_counts(
        session, keys, scope.rule.where_shared, scope.rule.params
    )
    updated = await phone_sync.album_updated(session, keys)
    _owner, shared_by = await views.owner_of(session, scope)
    return [
        decide_album(
            ack,
            share,
            m,
            rows.get(m.key1),
            counts.get(m.key1, 0),
            updated.get(m.key1),
            shared_by or None,
        )
        for m in marks
    ]


async def _member_facts(
    session: AsyncSession,
    scope: guard.ShareScope,
    share: SharedWithPerson,
    marks: Sequence[phone_sync.Mark],
) -> MemberFacts:
    project, album = scope.project_id, share.share.album_entity_key
    live = [(m.key1, m.key2) for m in marks if not m.deleted]
    held = await phone_sync.members(session, live)
    rows = await library_albums.album_rows(
        session, [album], scope.rule.where_shared, scope.rule.params
    )
    shown = album in rows and rows[album].visible
    kept = await share_reads.photos_in_album(
        session, project, album, [p for _a, p in held], scope.rule.where_shared, scope.rule.params
    )
    keys = sorted(kept)
    library = await query.library_scope(session, project)
    extras = await phone_sync.photo_extras(session, project, keys, library.stack_run_id)
    names = (
        await phone_sync.file_name_parts(session, project, keys)
        if serves_file_name(scope.details)
        else {}
    )
    return MemberFacts(
        held=held,
        album_shown=shown,
        kept=frozenset(kept),
        tiles=await share_reads.tiles(session, project, keys, None),
        looks=dict(await keyed_tiles_for(session, library, keys)),
        taken_utc={k: instant(e.taken_utc) for k, e in extras.items()},
        file_names={k: stored_file_name(*parts) for k, parts in names.items()},
        level=place_level(
            scope.details, await settings_repo.location_policy_in(session, scope.project_id)
        ),
    )


__all__ = [
    'NOTHING',
    'SHARED_KINDS',
    'MemberFacts',
    'Readable',
    'SharedLine',
    'decide_album',
    'decide_member',
    'is_shared',
    'page_lines',
    'readable_shares',
    'snapshot_line',
]
