"""Albums of a library: the list, one album, its photos and the acts on the album itself.

An album is an entity of kind ``album`` (lane GF). A person's act on one album (create, rename, describe,
cover, sort, reorder) is one operation written by ``human.run_gallery_one``: the claims, the folds and the
``expected_revision`` check commit together, and undoing the operation withdraws its claims. Adding and
removing photos and deleting an album touch many photos: :mod:`src.services.library.album_members`.

The Favourites album is not stored. It is the library's ``favourites`` list under one id derived from the
project (:func:`favourites_album_id`), so it follows a heart at once and every act on it is refused
(``409 read_only``).

An album's photos are one ``query.build()`` list: in the person's order the order ``album_position`` (the
album's members read off ``ix_membership_state_position``), by date the ``album`` filter over the
timeline index. The list of albums pages on ``ix_entity_state_list``: the Favourites album first, then
the albums with the most photos, oldest first among equals.
"""

from __future__ import annotations

import dataclasses
import uuid
from typing import TYPE_CHECKING

from src.config.project_context import project_api_base
from src.db.repos import library_albums as repo, library_photo_reads as reads
from src.db.repos.entities import create_entity, entity_id_for, entity_keys_by_id, lock_entities
from src.db.repos.photo_reads import pin_image_ids, pin_pictures
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import async_session_factory, project_tx
from src.domain.claim_builders_entity import (
    entity_cover_set,
    entity_created,
    entity_described,
    entity_named,
    entity_sort_set,
    member_added,
)
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import Total
from src.domain.title_words import title_matches, title_prefix_query
from src.domain.wire_ids import to_uuid, to_wire
from src.schemas.curation.library_browse import Album, AlbumCreate, AlbumPatch, Albums, AlbumSort
from src.schemas.curation.library_organise import TimelinePhotos
from src.services.curation.image_facts import picture_thumbnail_url, thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import album_order, query, summary
from src.services.library.exclusion_filters import ViewFilter, view_filter
from src.services.library.tiles import tiles_for
from src.services.privacy.cover_redaction import cover_of, covers_by_image_id, covers_by_key, served
from src.services.privacy.redact_boxes import PhotoRedaction
from src.services.record import human
from src.services.rejections import rejection


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.domain.claims import ClaimDraft

FAVOURITES_NAMESPACE = uuid.UUID('b3a9c1e4-6d27-5f08-8a41-9e2d7c5b0f13')
"""The namespace of the one id each project's Favourites album is served under."""
FAVOURITES_TITLE = 'Favorites'
"""The served title of the Favourites album (US spelling; the kind stays ``favourites``)."""
ALBUM_SORT_ID = 'albums'


def favourites_album_id(project: uuid.UUID) -> str:
    """The id the project's Favourites album is served under (the same every time)."""
    return str(uuid.uuid5(FAVOURITES_NAMESPACE, f'{project}/favourites'))


def is_favourites(project: uuid.UUID, album_id: str) -> bool:
    return album_id == favourites_album_id(project)


def read_only_album() -> Exception:
    return rejection(
        409, 'read_only', 'the Favorites album is the hearted photos: it cannot be changed'
    )


def not_found(album_id: str) -> Exception:
    return rejection(404, 'not_found', f'no album {album_id}')


def _wire_id(image_id: str) -> str:
    return to_wire(to_uuid(image_id))


def _title(title: str) -> str:
    cleaned = ' '.join(title.split())
    if not cleaned:
        raise rejection(422, 'validation_failed', 'an album needs a title')
    return cleaned


def wire_of(row: repo.AlbumRow, covers: Mapping[str, PhotoRedaction]) -> Album:
    """The album of a row; ``covers`` holds the redaction of the cover photo (:func:`covers_by_image_id`)."""
    return Album(
        album_id=row.entity_id,
        kind='manual',
        title=row.name or '',
        description=row.description,
        cover_url=(
            None
            if row.cover is None or row.cover_key is None
            else thumbnail_url(project_api_base(), row.cover, row.cover_key)
        ),
        sort=album_sort(row),
        member_count=row.member_count,
        revision=row.revision,
        **served(cover_of(covers, row.cover)),
    )


def album_sort(row: repo.AlbumRow) -> AlbumSort:
    return (
        'taken_asc'
        if row.sort == 'taken_asc'
        else ('taken_desc' if row.sort == 'taken_desc' else 'position')
    )


async def album_row(session: AsyncSession, project: uuid.UUID, album_id: str) -> repo.AlbumRow:
    """The live album ``album_id`` of the project (the session is inside its ``project_tx``).

    Raises:
        RequestRejectedError: no such album, a deleted or merged one, or another kind of entity (404).
    """
    try:
        keys = await entity_keys_by_id(session, project, [album_id])
    except ValueError as exc:
        raise not_found(album_id) from exc
    view = await view_filter(session, project)
    rows = await repo.album_rows(session, list(keys.values()), view.where, view.params)
    row = rows.get(keys.get(album_id, -1))
    if row is None or not row.visible:
        raise not_found(album_id)
    (viewed,) = await _viewed(session, view, [row])
    return viewed


async def _viewed(
    session: AsyncSession, view: ViewFilter, rows: list[repo.AlbumRow]
) -> list[repo.AlbumRow]:
    """The rows with each member count over the members the exclusion rules keep in view (one
    grouped read), while a hide rule is enabled; else unchanged."""
    if not view.applies or not rows:
        return rows
    counts = await repo.visible_member_counts(
        session, [r.entity_key for r in rows], view.where, view.params
    )
    return [dataclasses.replace(r, member_count=counts.get(r.entity_key, 0)) for r in rows]


async def _favourites(session: AsyncSession, project: uuid.UUID) -> Album:
    scope = await query.library_scope(session, project, positions=False)
    spec = query.ListSpec(LibraryFilterSpec(visibility='favourites'))
    page = await query.page_keys(session, scope, spec, cursor=None, limit=1)
    cover = await pin_pictures(session, page.photo_keys)
    first = next(iter(cover.values()), None)
    covers = await covers_by_key(session, project, cover)
    return Album(
        album_id=favourites_album_id(project),
        kind='favourites',
        title=FAVOURITES_TITLE,
        description=None,
        cover_url=None if first is None else picture_thumbnail_url(project_api_base(), first),
        sort='taken_desc',
        member_count=await summary.count_favourites(session, scope),
        revision=0,
        **served(PhotoRedaction() if first is None else covers[next(iter(cover))]),
    )


async def get_album(session: AsyncSession, project: uuid.UUID, album_id: str) -> Album:
    """One album as the person sees it; the Favourites album answers like any other."""
    async with project_tx(session, project):
        if is_favourites(project, album_id):
            return await _favourites(session, project)
        row = await album_row(session, project, album_id)
        return wire_of(row, await covers_by_image_id(session, project, [row.cover]))


def _after(cursor: str | None) -> tuple[int, int] | None:
    if cursor is None:
        return None
    count, key = decode_cursor(cursor, sort_id=ALBUM_SORT_ID)
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (count, key)):
        msg = 'cursor is not one the album list served'
        raise CursorError(msg)
    return int(count), int(key)


async def list_albums(
    session: AsyncSession,
    project: uuid.UUID,
    cursor: str | None,
    limit: int,
    q: str | None = None,
) -> Albums:
    """One page of the albums: on the first page the Favourites album comes first, besides ``limit``
    albums; the total counts it. While a hide rule is enabled an album it names and an album whose
    members it all hides leave the page and the total, as a person with no photo in view leaves the
    people list (audit L2); the order stays the stored member count (``repo.album_page``). ``q`` keeps the
    albums whose title has a word beginning with each typed word, read through the word index; the
    Favourites album stays on the first page only when its title matches too.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    title_q = title_prefix_query(q)
    async with project_tx(session, project):
        view = await view_filter(session, project)
        hidden = sorted(view.hidden_albums)
        rows = await repo.album_page(
            session, project, after, limit + 1, view.where, view.params, hidden, title_q
        )
        if view.applies or title_q is not None:
            total = await repo.album_total(
                session, project, view.where, view.params, hidden, title_q
            )
        else:
            total = Total.exact(await reads.album_count(session, project))
        listed_favourites = title_matches(q, FAVOURITES_TITLE)
        favourites = (
            [await _favourites(session, project)] if cursor is None and listed_favourites else []
        )
        page = await _viewed(session, view, rows[:limit])
        covers = await covers_by_image_id(session, project, [r.cover for r in page])
    last = rows[limit - 1] if len(rows) > limit else None
    return Albums(
        albums=[*favourites, *(wire_of(r, covers) for r in page)],
        next_cursor=None
        if last is None
        else encode_cursor(ALBUM_SORT_ID, [last.member_count, last.entity_key]),
        total=total.n + (0 if total.unknown or not listed_favourites else 1),
        total_capped=total.capped,
        total_unknown=total.unknown,
    )


# --- one album's acts -------------------------------------------------------------------------


async def read_album(project: uuid.UUID, album_id: str) -> Album:
    async with async_session_factory()() as session:
        return await get_album(session, project, album_id)


async def create_album(project: uuid.UUID, body: AlbumCreate) -> Album:
    """A new album: its title, description and sort, one operation ``album_edit``."""
    title = _title(body.title)

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        ref = await create_entity(session, project, 'album', op_id=op_id)

        def build(_seen: human.GallerySeen) -> list[ClaimDraft]:
            drafts = [
                entity_created(ref.entity_key, kind='album', name=title, op_id=op_id),
                entity_named(ref.entity_key, name=title, op_id=op_id),
                entity_sort_set(ref.entity_key, sort=body.sort, op_id=op_id),
            ]
            if body.description:
                drafts.append(
                    entity_described(ref.entity_key, description=body.description, op_id=op_id)
                )
            return drafts

        return build

    made = await human.run_gallery_one(
        project,
        kind='album_edit',
        params={'create': True, 'title': title, 'sort': body.sort},
        subjects=human.GallerySubjects(),
        build_for=make,
    )
    if made.op_id is None:
        msg = 'the album create wrote nothing'
        raise RuntimeError(msg)
    return await read_album(project, str(entity_id_for(str(made.op_id))))


async def patch_album(project: uuid.UUID, album_id: str, body: AlbumPatch) -> Album:
    """Rename, describe, set the cover or the sort of an album, as one operation ``album_edit``.

    Raises:
        RequestRejectedError: the Favourites album (409 ``read_only``), no such album (404), a cover
            that is not one of its photos (422).
        RevisionConflictError: ``expected_revision`` is not the album's (409).
    """
    if is_favourites(project, album_id):
        raise read_only_album()
    async with async_session_factory()() as session, project_tx(session, project):
        row = await album_row(session, project, album_id)
    asked = body.model_dump(exclude={'expected_revision'}, exclude_none=True)

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        cover = None
        if body.cover_image_id is not None:
            cover = await _cover(session, project, row.entity_key, body.cover_image_id)
        key = row.entity_key

        def build(_seen: human.GallerySeen) -> list[ClaimDraft]:
            drafts: list[ClaimDraft] = []
            if body.title is not None:
                drafts.append(entity_named(key, name=_title(body.title), op_id=op_id))
            if body.description is not None:
                drafts.append(entity_described(key, description=body.description, op_id=op_id))
            if cover is not None:
                drafts.append(
                    entity_cover_set(key, photo_key=cover[0], photo_id=cover[1], op_id=op_id)
                )
            if body.sort is not None:
                drafts.append(entity_sort_set(key, sort=body.sort, op_id=op_id))
            return drafts

        return build

    done = await human.run_gallery_one(
        project,
        kind='album_edit',
        params={'album': album_id, **asked},
        subjects=human.GallerySubjects(entity_keys=(row.entity_key,)),
        build_for=make,
        expected_revision=body.expected_revision,
    )
    if done.status == 'missing':
        raise not_found(album_id)
    return await read_album(project, album_id)


async def _cover(
    session: AsyncSession, project: uuid.UUID, album: int, image_id: str
) -> tuple[int, str]:
    try:
        found = await photo_keys_by_image_id(session, project, [image_id])
    except ValueError as exc:
        raise rejection(422, 'validation_failed', f'{image_id!r} is not a photo id') from exc
    if not found:
        raise rejection(422, 'validation_failed', f'no photo {image_id} in this library')
    ((wire, key),) = found.items()
    if key not in await repo.member_positions(session, album, [key]):
        raise rejection(422, 'validation_failed', 'the cover must be a photo of the album')
    return key, wire


# --- the album's photos -----------------------------------------------------------------------


def album_specs(
    album_id: str, row: repo.AlbumRow | None, *, favourites: bool
) -> tuple[query.ListSpec, query.ListSpec]:
    """``(the list, the list that counts it)`` of the album's photos in its sort."""
    if favourites:
        hearted = query.ListSpec(LibraryFilterSpec(visibility='favourites'))
        return hearted, hearted
    members = LibraryFilterSpec(album=album_id)
    if row is None:
        return query.ListSpec(members), query.ListSpec(members)
    match album_sort(row):
        case 'position':
            listed = query.ListSpec(LibraryFilterSpec(), 'album_position', order_key=row.entity_key)
            return listed, query.ListSpec(members)
        case 'taken_asc':
            return query.ListSpec(members, 'taken_asc'), query.ListSpec(members)
    return query.ListSpec(members), query.ListSpec(members)


async def neighbour_list(
    session: AsyncSession, project: uuid.UUID, album_id: str
) -> query.ListSpec:
    """The list the album's page shows, for the viewer to walk in the same order.

    Raises:
        RequestRejectedError: no such album (404).
    """
    favourites = is_favourites(project, album_id)
    async with project_tx(session, project):
        row = None if favourites else await album_row(session, project, album_id)
    return album_specs(album_id, row, favourites=favourites)[0]


async def list_album_photos(
    session: AsyncSession, project: uuid.UUID, album_id: str, *, cursor: str | None, limit: int
) -> TimelinePhotos:
    """One page of the album's photos in its sort (the library's default visibility), tiles included.
    The totals rule applies and is carried through the cursor.

    Raises:
        RequestRejectedError: no such album (404).
        CursorError: the cursor is garbage or belongs to another sort (400).
    """
    favourites = is_favourites(project, album_id)
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        # the first page counts the album's photos by the album filter, which needs no read of the album
        total = None
        if cursor is None:
            total = await query.count(
                session, scope, album_specs(album_id, None, favourites=favourites)[1]
            )
        row = None if favourites else await album_row(session, project, album_id)
        listed, counted = album_specs(album_id, row, favourites=favourites)
        if total is None:
            total = query.carried_total(cursor, query.build(scope, listed).sort.sort_id)
        if total is None:
            total = await query.count(session, scope, counted)
        page = await query.page_keys(
            session, scope, listed, cursor=cursor, limit=limit, carry=total.as_wire()
        )
        photos = await tiles_for(session, scope, page.photo_keys)
    return TimelinePhotos(bucket='', photos=photos, next_cursor=page.next_cursor, **total.as_wire())


# --- order by hand ----------------------------------------------------------------------------


async def reorder(
    project: uuid.UUID,
    album_id: str,
    image_ids: Sequence[str],
    after_image_id: str | None,
    expected_revision: int,
) -> Album:
    """Move photos of the album to just after ``after_image_id`` (``None``: to the front), keeping
    their order among themselves. Each moved photo gets a position between its new neighbours: one
    ``member_added`` claim per moved photo. When the space between those neighbours is used up the
    album is renumbered in the same operation (one more claim per member whose position changes),
    so a reorder is never refused for lack of room and one undo reverts both.

    Raises:
        RequestRejectedError: the Favourites album (409 ``read_only``), no such album (404), a photo
            that is not in the album or that is its own anchor (422).
        RevisionConflictError: ``expected_revision`` is not the album's (409).
    """
    if is_favourites(project, album_id):
        raise read_only_album()
    async with async_session_factory()() as session, project_tx(session, project):
        row = await album_row(session, project, album_id)
        moved_ids = list(dict.fromkeys(image_ids))
        named, _anchor = await _resolve_move(
            session, project, row.entity_key, moved_ids, after_image_id
        )

    async def make(session: AsyncSession, op_id: str) -> human.GalleryBuilder:
        # the neighbours are read under the album's lock (rank 4, before the photos), so two
        # reorders of one album never place photos from the same stale neighbours
        await lock_entities(session, [row.entity_key])
        moved, anchor = await _resolve_move(
            session, project, row.entity_key, moved_ids, after_image_id
        )
        placement = await album_order.placement_of(session, row.entity_key, moved, anchor)
        try:
            spots = dict(
                zip(moved, album_order.positions_between(placement, len(moved)), strict=True)
            )
        except ValueError:
            # the gap is used up: give the whole album whole gaps again, in this operation
            spots = await album_order.renumbering(
                session, row.entity_key, list(moved), None if anchor is None else anchor[0]
            )
        wires = {**moved, **await pin_image_ids(session, [k for k in spots if k not in moved])}

        def build(_seen: human.GallerySeen) -> list[ClaimDraft]:
            return [
                member_added(
                    row.entity_key, photo_key=key, photo_id=wires[key], position=spot, op_id=op_id
                )
                for key, spot in spots.items()
            ]

        return build

    done = await human.run_gallery_one(
        project,
        kind='album_edit',
        params={'album': album_id, 'reorder': moved_ids, 'after': after_image_id},
        subjects=human.GallerySubjects(
            photo_keys=tuple(sorted(named)), entity_keys=(row.entity_key,)
        ),
        build_for=make,
        expected_revision=expected_revision,
    )
    if done.status == 'missing':
        raise not_found(album_id)
    return await read_album(project, album_id)


async def _resolve_move(
    session: AsyncSession,
    project: uuid.UUID,
    album: int,
    moved_ids: Sequence[str],
    after_image_id: str | None,
) -> tuple[dict[int, str], tuple[int, str] | None]:
    """``({key: wire id} of the moved photos in the asked order, (key, wire id) of the anchor)``."""
    wanted = [*moved_ids, *([] if after_image_id is None else [after_image_id])]
    try:
        keys = await photo_keys_by_image_id(session, project, wanted)
    except ValueError as exc:
        raise rejection(422, 'validation_failed', str(exc)) from exc
    members = await repo.member_positions(session, album, list(keys.values()))
    for image_id in wanted:
        if keys.get(_wire_id(image_id), -1) not in members:
            raise rejection(422, 'validation_failed', f'photo {image_id} is not in the album')
    if after_image_id is not None and after_image_id in moved_ids:
        raise rejection(422, 'validation_failed', 'a photo cannot be placed after itself')
    moved = {keys[_wire_id(i)]: _wire_id(i) for i in moved_ids}
    anchor = (
        None
        if after_image_id is None
        else (keys[_wire_id(after_image_id)], _wire_id(after_image_id))
    )
    return moved, anchor
