"""The one share read path (chapter 15 INTERFACE section 6): what an album share, a link and a partner share
let a person read of a library, through one set of functions over a :class:`~src.services.sharing.guard.ShareScope`.

A page of photos, one photo's detail, the counts and the cover of an album, a partner's months and what an
album share leaves out all pass the same rule, ``scope.rule`` (``where_media``), read at that request: a photo
hidden, archived, trashed, kept out by a rule, not processed or erased a second ago is not in the next answer.
Pages come from the one query builder (``ListSpec.also`` carries the rule into it) or, for a link's chosen
photos, from the statement of S7. Every read runs in a read-only transaction. Every picture URL of an answer is
under the share's own prefix (``base``, the route lane's ``<prefix>/shared/albums/<share_id>``,
``<prefix>/shared/partners/<partner_id>`` or ``<prefix>/s/<link_id>``): the owner's URLs never leave. A share
answer has no text line, face box, favourite, pick or note, and a photo's date, place and camera
facts are the details choice's, joined with the library's location policy (``src.domain.share_details``).
A share holds photos and videos (``scope.rule.where_media``): a video item says so (``media_kind``, ``duration_s``),
its thumbnail and preview are its poster, and an item whose burned picture is not ready says ``picture_pending``
(plan 15 section 4.12). A photo's
plate text is served, in the detail only, when the share's owner turned plate text on for that share and the
library's mode of plate text is not ``off``.
"""

from __future__ import annotations

import dataclasses
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final

from sqlalchemy import text

from src.db.queries.totals import rows_in_budget
from src.db.repos import (
    library_albums,
    library_photo_reads as reads,
    person_links,
    privacy_policies,
    settings as settings_repo,
    share_reads,
)
from src.db.repos.project_members import owner_key_of
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import UNDATED_BUCKET, LibraryFilterSpec
from src.domain.list_totals import TOTAL_CAP, Total
from src.domain.location_policy import DEFAULT_LOCATION_POLICY
from src.domain.privacy_display import PrivacyValues, effective_action, text_served
from src.domain.share_details import (
    PlaceLevel,
    place_level,
    served_position,
    serves_camera,
    serves_date,
    serves_file_name,
    shared_alt,
)
from src.domain.share_roles import role_allows
from src.domain.share_words import (
    COMMENTS_OFF_WORDS,
    CONTRIBUTOR,
    EDITOR,
    GUEST_NAME,
    NOT_SHARED_BUDGET_MS,
    NOT_SHARED_REASONS,
    PERSON_LEFT_NAME,
    not_shared_sentence,
    role_label,
)
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.sharing import MAX_COMMENT, NotShared, NotSharedReason
from src.schemas.curation.sharing_reads import (
    AddedBy,
    PartnerMonth,
    SharedAlbum,
    SharedPerson,
    SharedPhoto,
    SharedPhotoDetail,
    SharedPhotos,
)
from src.services.curation.image_facts import shared_picture_url, stored_file_name
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.curation.plate_text_mode import project_mode, text_admitted
from src.services.library import albums, query
from src.services.library.memories.eligibility import shown_clauses
from src.services.library.photo_detail import place_of
from src.services.privacy import outbound
from src.services.sharing import credentials
from src.services.sharing.guard import (
    AlbumSource,
    LinkAlbum,
    LinkPhotos,
    PartnerLibrary,
    ShareScope,
)
from src.services.sharing.people import linked_names
from src.services.sharing.refusals import not_found


if TYPE_CHECKING:
    import uuid
    from collections.abc import AsyncIterator, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.repos.share_reads import TileRow

LINK_SORT_ID: Final = 'share_link'
READ_ONLY: Final = text('SET TRANSACTION READ ONLY')
_OWNING: Final = ('assigned', 'confirmed')
_COUNT_CAP: Final = TOTAL_CAP


@asynccontextmanager
async def share_read(scope: ShareScope) -> AsyncIterator[AsyncSession]:
    """A transaction of the share's library that can read and nothing else (``SET TRANSACTION READ ONLY``: the
    database refuses a write, whatever a statement says)."""
    async with async_session_factory()() as session, project_tx(session, scope.project_id):
        await session.execute(READ_ONLY)
        yield session


async def policy_of(session: AsyncSession, scope: ShareScope) -> str:
    """The library's location policy, read in the share's own transaction (the cached reader of the owner's
    routes binds the library by a deployment lookup, which a share actor may not make)."""
    row = await settings_repo.get_settings(session, scope.project_id)
    return DEFAULT_LOCATION_POLICY if row is None else row.location_policy


async def location_policy(scope: ShareScope) -> str:
    async with share_read(scope) as session:
        return await policy_of(session, scope)


def _source_kind(scope: ShareScope) -> tuple[str, dict[str, int]]:
    """The kind of source S9 reads and the keys it binds."""
    match scope.source:
        case AlbumSource(_, album):
            return 'album', {'album': album}
        case LinkPhotos(link):
            return 'link', {'link': link}
        case LinkAlbum(_, share):
            return 'link_album', {'share': share}
        case PartnerLibrary():
            return 'library', {}
    raise AssertionError(scope.source)  # pragma: no cover  every source is one of the four


def _contribution_share(scope: ShareScope) -> int | None:
    return scope.source.share_key if isinstance(scope.source, AlbumSource) else None


async def _album_key(session: AsyncSession, scope: ShareScope) -> int:
    match scope.source:
        case AlbumSource(_, album):
            return album
        case LinkAlbum(_, share):
            found = await share_reads.album_of_share(session, share)
            if found is not None:
                return found
    raise not_found('no_album')


# --- people's names ------------------------------------------------------------------------------------


_LEFT: Final = AddedBy(name=PERSON_LEFT_NAME, kind='left')


def _author(
    scope: ShareScope, owner: int | None, owner_name: str, row: TileRow, names: dict[int, str]
) -> AddedBy | None:
    """Who added the photo to an album share: the owner (no contribution row), a person, a link's guest, or a
    person who left. A link or a partner share names nobody."""
    if not isinstance(scope.source, AlbumSource):
        return None
    if row.contributed and row.contributor is None:
        return AddedBy(name=row.guest_name or GUEST_NAME, kind='guest') if row.guest_name else _LEFT
    if not row.contributed or row.contributor == owner:
        return AddedBy(name=owner_name, kind='owner')
    assert row.contributor is not None
    return AddedBy(name=names.get(row.contributor) or PERSON_LEFT_NAME, kind='person')


async def owner_of(session: AsyncSession, scope: ShareScope) -> tuple[int | None, str]:
    owner = await owner_key_of(session, scope.project_id)
    if owner is None:
        return None, ''
    return owner, (await credentials.display_names([owner])).get(owner, '')


# --- a page ----------------------------------------------------------------------------------------------


def _also(scope: ShareScope) -> query.Also:
    return query.Also(scope.rule.where_media, scope.rule.params)


async def _query_page(
    session: AsyncSession, scope: ShareScope, cursor: str | None, limit: int
) -> tuple[list[int], str | None, Total]:
    """An album in its own sort, or a partner's library in the taken order (newest first, undated last), by the one
    query builder with the share rule appended."""
    lib = await query.library_scope(session, scope.project_id)
    if isinstance(scope.source, PartnerLibrary):
        listed = counted = query.ListSpec(LibraryFilterSpec(), 'taken', also=_also(scope))
    else:
        row = await _album_row(session, scope, await _album_key(session, scope))
        listed, counted = (
            dataclasses.replace(spec, also=_also(scope))
            for spec in albums.album_specs(row.entity_id, row, favourites=False)
        )
    total = query.carried_total(cursor, query.build(lib, listed).sort.sort_id)
    if total is None:
        total = await query.count(session, lib, counted)
    page = await query.page_keys(
        session, lib, listed, cursor=cursor, limit=limit, carry=total.as_wire()
    )
    return page.photo_keys, page.next_cursor, total


async def _album_row(
    session: AsyncSession, scope: ShareScope, album: int
) -> library_albums.AlbumRow:
    """The live album, its cover the first photo the share rule lets through when the picked one fails it."""
    rows = await library_albums.album_rows(
        session, [album], scope.rule.where_media, scope.rule.params
    )
    row = rows.get(album)
    if row is None or not row.visible:
        raise not_found('album_gone')
    return row


async def _link_page(
    session: AsyncSession, scope: ShareScope, link: int, cursor: str | None, limit: int
) -> tuple[list[int], str | None, Total]:
    rule, params = scope.rule.where_media, scope.rule.params
    after = None
    if cursor is not None:
        position, key = decode_cursor(cursor, sort_id=LINK_SORT_ID)[:2]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (position, key)):
            msg = 'cursor is not one the link served'
            raise CursorError(msg)
        after = (int(position), int(key))
    rows = await share_reads.link_page(
        session, scope.project_id, link, rule, params, after, limit + 1
    )
    kept = rows[:limit]
    more = len(rows) > limit
    next_cursor = encode_cursor(LINK_SORT_ID, [kept[-1][1], kept[-1][0]]) if more else None
    n = await share_reads.link_count(session, scope.project_id, link, rule, params, _COUNT_CAP + 1)
    return [key for key, _position in kept], next_cursor, Total.of_count(n, _COUNT_CAP)


async def _tiles(
    session: AsyncSession, scope: ShareScope, keys: Sequence[int], base: str, policy: str
) -> list[tuple[int, SharedPhoto]]:
    """The page's items by photo key, in the page's order. ``picture_pending`` is false here: whether a burned
    picture is ready is read after the read-only transaction (:func:`_with_pending`)."""
    rows = await share_reads.tiles(session, scope.project_id, keys, _contribution_share(scope))
    owner, owner_name = (
        await owner_of(session, scope) if isinstance(scope.source, AlbumSource) else (None, '')
    )
    contributors = {r.contributor for r in rows.values() if r.contributor is not None}
    names = await credentials.display_names(sorted(contributors)) if contributors else {}
    level = place_level(scope.details, policy)
    out = []
    for key in keys:
        row = rows.get(key)
        if row is not None:
            out.append(
                (
                    key,
                    _photo(row, scope, base, level, _author(scope, owner, owner_name, row, names)),
                )
            )
    return out


async def _with_pending(
    scope: ShareScope, tiles: Sequence[tuple[int, SharedPhoto]]
) -> list[SharedPhoto]:
    """The items with ``picture_pending`` set: true while the burned copy of the picture a redaction needs is not
    ready, or its analysis has not settled (plan 15 section 4.10). The copies the page lacks are asked for in one job."""
    sent = await outbound.page_for(scope.project_id, [key for key, _photo in tiles], 'share')
    return [
        photo.model_copy(update={'picture_pending': isinstance(sent.get(key), outbound.WAITING)})
        for key, photo in tiles
    ]


def _can_remove(scope: ShareScope, row: TileRow) -> bool:
    if not isinstance(scope.source, AlbumSource):
        return False
    return role_allows(scope.role, EDITOR) or (role_allows(scope.role, CONTRIBUTOR) and row.mine)


def _photo(
    row: TileRow, scope: ShareScope, base: str, level: PlaceLevel, added_by: AddedBy | None
) -> SharedPhoto:
    image_id = to_wire(row.image_id)
    dated = serves_date(scope.details)
    video = row.media_kind == 'video'
    return SharedPhoto(
        image_id=image_id,
        width=row.width,
        height=row.height,
        alt=shared_alt(scope.details, row.taken, row.town, level),
        thumbnail_url=shared_picture_url(base, image_id, 'thumbnail', row.cache_key),
        preview_url=shared_picture_url(base, image_id, 'preview', row.cache_key),
        full_url=shared_picture_url(base, image_id, 'full', row.cache_key),
        download_url=(
            f'{base}/videos/{image_id}/download'
            if video
            else shared_picture_url(base, image_id, 'download', row.cache_key)
        )
        if scope.allow_download
        else None,
        media_kind='video' if video else 'photo',
        duration_s=row.duration_s if video else None,
        playback_url=f'{base}/videos/{image_id}/playback' if video else None,
        picture_pending=False,
        taken=row.taken.isoformat() if dated and row.taken is not None else None,
        added_by=added_by,
        can_remove=_can_remove(scope, row),
    )


async def photo_page(
    scope: ShareScope, cursor: str | None, limit: int, *, base: str
) -> SharedPhotos:
    """One page of the share's photos: an album in its own sort, a link's photos by position, a partner's
    library in the taken order. Every photo passes ``where_media`` now; the totals are counted under it.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
        RequestRejectedError: the album is gone (the one 404).
    """
    async with share_read(scope) as session:
        policy = await policy_of(session, scope)
        if isinstance(scope.source, LinkPhotos):
            keys, next_cursor, total = await _link_page(
                session, scope, scope.source.link_key, cursor, limit
            )
        else:
            keys, next_cursor, total = await _query_page(session, scope, cursor, limit)
        tiles = await _tiles(session, scope, keys, base, policy)
    return SharedPhotos(
        photos=await _with_pending(scope, tiles), next_cursor=next_cursor, **total.as_wire()
    )


# --- one photo ---------------------------------------------------------------------------------------------


async def shared_photo_key(session: AsyncSession, scope: ShareScope, image_id: str) -> int:
    """S9: the key of the photo ``image_id`` when it is in the share and shared now. Anything else (a photo of
    the library outside the share, one hidden, archived, trashed, erased, kept out since, a malformed id) is
    the one 404."""
    try:
        wanted = to_uuid(image_id)
    except WireIdError:
        raise not_found('malformed_image_id') from None
    source, refs = _source_kind(scope)
    key = await share_reads.photo_in_share(
        session,
        scope.project_id,
        source,
        refs,
        scope.rule.where_media,
        scope.rule.params,
        wanted,
    )
    if key is None:
        raise not_found('photo_not_shared')
    return key


async def photo_key_of(scope: ShareScope, image_id: str) -> int:
    """:func:`shared_photo_key` in a transaction of its own (a picture needs no more than the check)."""
    async with share_read(scope) as session:
        return await shared_photo_key(session, scope, image_id)


def _camera(base: dict[str, Any] | Any) -> str | None:
    make, model = (base['camera_make'] or '').strip(), (base['camera_model'] or '').strip()
    if model.lower().startswith(make.lower()):
        make = ''
    return ' '.join(p for p in (make, model) if p) or None


def _focal_words(base: Any) -> str | None:
    """The only exposure fact a library stores is the focal length (no shutter, aperture or ISO)."""
    focal, equal = base['focal_length_mm'], base['focal_length_35mm']
    if focal is None:
        return None
    words = f'{focal:g} mm'
    return f'{words} ({equal:g} mm equivalent)' if equal is not None and equal != focal else words


async def _place_words(session: AsyncSession, key: int, level: PlaceLevel) -> str | None:
    if level == 'none':
        return None
    place = await place_of(session, key)
    if place is None:
        return None
    if level == 'full':
        return place.label or None
    kept = (place.locality or place.admin1, place.country)
    return ', '.join(p.name for p in kept if p is not None) or None


async def _share_actions(session: AsyncSession, scope: ShareScope) -> PrivacyValues:
    """The library's display actions, read in the share's own transaction (a library with no privacy row reads as
    all ``show``; a row that does not parse raises, so no text is served on a guess)."""
    row = await privacy_policies.read_policy(session, scope.project_id)
    return PrivacyValues() if row is None else row.actions


async def _linked_people(session: AsyncSession, scope: ShareScope, key: int) -> list[SharedPerson]:
    """The recipient's own names for the owner's persons in the photo: nothing for a visitor or a partner,
    nothing for a person with no library of their own or no accepted link, and no name while the library blurs
    or covers faces on shares (a name of a covered face is the subject's text)."""
    if scope.principal_kind != 'user' or scope.recipient_project_id is None:
        return []
    actions = await _share_actions(session, scope)
    if not text_served(effective_action(actions, 'face', 'shares'), None):
        return []
    faces = await reads.photo_faces(session, scope.project_id, key)
    owned = [
        f['person_entity_key']
        for f in faces
        if f['person_state'] in _OWNING and f['person_entity_key'] is not None
    ]
    ends = await reads.merged_person_ends(session, scope.project_id, owned)
    person_keys = await person_links.person_keys(
        session, scope.project_id, [wire for wire, _name in ends.values()]
    )
    return [
        SharedPerson(name=name) for name in await _names_of(scope, sorted(person_keys.values()))
    ]


async def _names_of(scope: ShareScope, person_keys: list[int]) -> list[str]:
    assert scope.recipient_project_id is not None
    names = await linked_names(scope.recipient_project_id, scope.project_id, person_keys)
    return sorted(set(names.values()))


async def shared_plate_text(session: AsyncSession, scope: ShareScope, key: int) -> list[str]:
    """The photo's readings a share serves: none unless the share's owner turned plate text on and the
    library's effective mode is not ``off`` (its row or the deployment ceiling: readings stored before
    stay until a purge, and ``off`` shows them nowhere) and the library's ``shares`` action for plates is
    ``show`` (``blur`` and ``hide`` cover the plate, so its text goes with it). A share's project is a library,
    whose region text is always plate text."""
    if not scope.include_plate_text:
        return []
    if not text_admitted(await project_mode(session, scope.project_id), marked=True):
        return []
    actions = await _share_actions(session, scope)
    if not text_served(effective_action(actions, 'plate', 'shares'), scope.include_plate_text):
        return []
    return await share_reads.plate_texts(session, key)


async def photo_detail(scope: ShareScope, image_id: str, *, base: str) -> SharedPhotoDetail:
    """One photo with exactly the fields the share's details choice allows and the library's location policy
    permits, who added it (an album share), the recipient's own names of the linked people, and what the person
    may do with it.

    Raises:
        RequestRejectedError: the photo is not in the share or not shared now (the one 404).
    """
    async with share_read(scope) as session:
        policy = await policy_of(session, scope)
        level = place_level(scope.details, policy)
        key = await shared_photo_key(session, scope, image_id)
        tiles = await _tiles(session, scope, [key], base, policy)
        facts = await reads.photo_base(session, scope.project_id, key)
        if facts is None:
            raise not_found('photo_gone')
        position = served_position(facts['lat'], facts['lon'], level)
        place = await _place_words(session, key, level)
        people = await _linked_people(session, scope, key)
        liked = await _liked(session, scope, key)
        readings = await shared_plate_text(session, scope, key)
    (tile,) = await _with_pending(scope, tiles)
    cameras = serves_camera(scope.details)
    return SharedPhotoDetail(
        **tile.model_dump(),
        place=place,
        position=None if position is None else [position[0], position[1]],
        camera=_camera(facts) if cameras else None,
        lens=(facts['lens_model'] or None) if cameras else None,
        exposure=_focal_words(facts) if cameras else None,
        file_name=(
            stored_file_name(
                facts['source_identifier'],
                facts['storage_key'],
                client_name=facts['client_name'],
                taken=facts['taken_local'],
            )
            if serves_file_name(scope.details)
            else None
        ),
        people=people,
        plate_text=readings,
        can_download=scope.allow_download,
        can_comment=_can_comment(scope),
        liked_by_me=liked,
        comment_max_length=MAX_COMMENT,
    )


def _can_comment(scope: ShareScope) -> bool:
    return scope.comments_enabled and isinstance(scope.source, AlbumSource)


async def _liked(session: AsyncSession, scope: ShareScope, key: int) -> bool:
    if not isinstance(scope.source, AlbumSource):
        return False
    return await share_reads.liked_by_me(session, scope.source.share_key, key)


# --- counts and covers --------------------------------------------------------------------------------------


async def shared_count(scope: ShareScope) -> Total:
    """How many photos the share holds, counted by the page statement's own rule (never a summary row)."""
    async with share_read(scope) as session:
        if isinstance(scope.source, LinkPhotos):
            n = await share_reads.link_count(
                session,
                scope.project_id,
                scope.source.link_key,
                scope.rule.where_media,
                scope.rule.params,
                _COUNT_CAP + 1,
            )
            return Total.of_count(n, _COUNT_CAP)
        lib = await query.library_scope(session, scope.project_id)
        if isinstance(scope.source, PartnerLibrary):
            counted = query.ListSpec(LibraryFilterSpec(), 'taken', also=_also(scope))
        else:
            row = await _album_row(session, scope, await _album_key(session, scope))
            counted = dataclasses.replace(
                albums.album_specs(row.entity_id, row, favourites=False)[1], also=_also(scope)
            )
        return await query.count(session, lib, counted)


async def shared_album(scope: ShareScope, share_id: str, *, base: str) -> SharedAlbum:
    """The album of an album share as the person sees it: title, owner, cover and count under the share rule,
    their role and every permission as a served flag."""
    async with share_read(scope) as session:
        row = await _album_row(session, scope, await _album_key(session, scope))
        owner, owner_name = await owner_of(session, scope)
    count = await shared_count(scope)
    del owner
    editor = role_allows(scope.role, EDITOR)
    return SharedAlbum(
        share_id=share_id,
        title=row.name or '',
        description=row.description,
        owner_name=owner_name,
        role=scope.role,
        role_label=role_label(scope.role),
        cover_url=(
            None
            if row.cover is None or row.cover_key is None
            else shared_picture_url(base, row.cover, 'thumbnail', row.cover_key)
        ),
        photo_count=count.n,
        sort=albums.album_sort(row),
        revision=row.revision,
        details=scope.details,
        allow_download=scope.allow_download,
        comments_enabled=scope.comments_enabled,
        can_add=role_allows(scope.role, CONTRIBUTOR),
        can_remove_any=editor,
        can_edit=editor,
        can_comment=_can_comment(scope),
        can_leave=isinstance(scope.source, AlbumSource),
        comments_off_sentence=None if scope.comments_enabled else COMMENTS_OFF_WORDS,
        comment_max_length=MAX_COMMENT,
    )


async def partner_months(scope: ShareScope) -> tuple[list[PartnerMonth], int]:
    """A partner's shared photos by month of capture (newest first) and how many have no date: the library's
    month summary less the shown photos the share rule leaves out (read from the photos the rule may cover, so
    the cost follows those and not the library)."""
    async with share_read(scope) as session:
        lib = await query.library_scope(session, scope.project_id)
        found = await share_reads.months(
            session, scope.project_id, lib, scope.rule.where_media, scope.rule.params
        )
    months = [
        PartnerMonth(year=m.year, month=m.month, count=n)
        for m, n in found.items()
        if m != UNDATED_BUCKET
    ]
    return months, found.get(UNDATED_BUCKET, 0)


# --- what an album share leaves out ---------------------------------------------------------------------------


async def not_shared(project: uuid.UUID, album: int) -> NotShared:
    """What an album share leaves out of its album, counted by the first reason each photo fails the share rule
    for (hidden, archived or trashed; kept out by a rule; not processed yet; not a photo), in a budget. The
    owner's dialog calls it inside their own library, so it reads under their binding."""
    async with async_session_factory()() as session:
        shown = await shown_clauses(session, project)
    statement = share_reads.not_shared_stmt(
        shown.visible, shown.kept, shown.processed, shown.shared
    )
    async with async_session_factory()() as session, project_tx(session, project):
        await session.execute(READ_ONLY)
        rows = await rows_in_budget(
            session,
            statement,
            {**shown.binder.params, 'album': album, 'p': project},
            NOT_SHARED_BUDGET_MS,
        )
    if rows is None:
        return NotShared(
            reasons=[], total=0, unknown=True, sentence=not_shared_sentence({}, unknown=True)
        )
    counts = {r.reason: int(r.n) for r in rows}
    reasons = [
        NotSharedReason(kind=kind, label=label, count=counts[kind])
        for kind, label in NOT_SHARED_REASONS
        if counts.get(kind)
    ]
    return NotShared(
        reasons=reasons,
        total=sum(counts.values()),
        unknown=False,
        sentence=not_shared_sentence(counts, unknown=False),
    )
