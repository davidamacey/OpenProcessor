"""Browsing the library's things: the page with counts, one thing, and the things of one photo.

The page is the readers R1 (the list, most photos first, by keyset) and, while a hide rule applies, R2
(the counts of the page's keys over the filtered photos, capped); otherwise a count is the entity's
``member_count``. Wire ids leave here, keys never. Every word served (a label, a heading) comes from the
document in the library's language, else English.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from src.config.project_context import project_api_base
from src.db.repos import meaning_reads as reads, photo_reads
from src.db.repos.photos import photo_keys_by_image_id
from src.db.session import project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.wire_ids import WireIdError, to_uuid, to_wire
from src.schemas.curation.library_create import MeaningKind, PhotoMeaning
from src.schemas.curation.library_meanings import (
    MeaningGroup,
    MeaningItem,
    MeaningPage,
    PhotoMeanings,
)
from src.services.curation.image_facts import picture_thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import list_pages, query
from src.services.library.meanings import document, status
from src.services.privacy.cover_redaction import covers_by_key, served
from src.services.privacy.redact_boxes import PhotoRedaction
from src.services.rejections import rejection


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.item_filter.scope import FilterScope
    from src.domain.meanings import Limits
    from src.schemas.curation.library_organise import TimelinePhotos

SORT_ID: Final = 'meanings'
DEFAULT_KINDS: Final[tuple[MeaningKind, ...]] = ('theme', 'setting', 'utility')
ALL_KINDS: Final[tuple[MeaningKind, ...]] = ('theme', 'event_kind', 'utility', 'setting')


def not_found(meaning_id: str) -> Exception:
    return rejection(404, 'not_found', f'no thing {meaning_id}')


def _after(cursor: str | None) -> tuple[int, int] | None:
    if cursor is None:
        return None
    count, key = decode_cursor(cursor, sort_id=SORT_ID)
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in (count, key)):
        msg = 'cursor is not one the list of things served'
        raise CursorError(msg)
    return int(count), int(key)


def _view_applies(scope: FilterScope) -> bool:
    """Whether a hide rule changes what the library shows (then the stored count is not the number of
    photos a person sees)."""
    return query.summary_vis_of(scope, query.ListSpec(LibraryFilterSpec())) is None


async def _counts(
    session: AsyncSession, project: uuid.UUID, scope: FilterScope, rows: Sequence[reads.MeaningRow]
) -> dict[int, tuple[int, bool]]:
    """``{key: (count, capped)}``: the stored count, or the capped count over the filtered photos."""
    if not _view_applies(scope):
        return {r.entity_key: (r.member_count, False) for r in rows}
    built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    counted = await reads.counts_under_rules(
        session, project, [r.entity_key for r in rows], built.where, built.params
    )
    return {
        r.entity_key: (
            min(counted.get(r.entity_key, 0), reads.COUNT_CAP),
            counted.get(r.entity_key, 0) > reads.COUNT_CAP,
        )
        for r in rows
    }


async def _covers(
    session: AsyncSession, project: uuid.UUID, scope: FilterScope, rows: Sequence[reads.MeaningRow]
) -> dict[int, tuple[str, PhotoRedaction]]:
    """``{key: (thumbnail url, what is drawn over it)}`` of the best visible photo of each thing, in set reads."""
    built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
    best = await reads.cover_photos(
        session, project, [r.entity_key for r in rows], built.where, built.params
    )
    ids = await photo_reads.pin_pictures(session, list(best.values()))
    redactions = await covers_by_key(session, project, ids)
    return {
        k: (picture_thumbnail_url(project_api_base(), ids[p]), redactions[p])
        for k, p in best.items()
        if p in ids
    }


def _item(
    row: reads.MeaningRow,
    cur: status.Current,
    limits: Limits,
    count: tuple[int, bool],
    cover: tuple[str, PhotoRedaction] | None,
) -> MeaningItem:
    assert cur.loaded is not None
    return MeaningItem(
        meaning_id=row.entity_id,
        name=row.name,
        label=document.label_of(cur.loaded.entry(row.name), row.name, cur.language),
        kind=row.meaning_kind,
        group=row.meaning_kind,
        count=count[0],
        count_capped=count[1],
        threshold=limits.source,
        cover_url=None if cover is None else cover[0],
        **served(PhotoRedaction() if cover is None else cover[1]),
    )


async def list_meanings(
    session: AsyncSession,
    project: uuid.UUID,
    *,
    kinds: Sequence[MeaningKind] | None,
    cursor: str | None,
    limit: int,
) -> MeaningPage:
    """One page of the things that hold photos. A thing the model cannot score (no entry of its own and
    no phrase floor) is left out.

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    asked = list(kinds or DEFAULT_KINDS)
    after = _after(cursor)
    loaded = await document.load_set()
    async with project_tx(session, project):
        cur = await status.current(session, project, loaded)
        if not cur.on or loaded is None:
            return MeaningPage(items=[], groups=[], next_cursor=None)
        rows = await reads.list_meanings_page(session, project, asked, after, limit + 1)
        page = rows[:limit]
        scope = await query.library_scope(session, project)
        counts = await _counts(session, project, scope, page)
        covers = await _covers(session, project, scope, page)
    scored = [(r, cur.limits.get(r.name)) for r in page]
    items = [
        _item(r, cur, lim, counts[r.entity_key], covers.get(r.entity_key))
        for r, lim in scored
        if lim is not None
    ]
    last = page[-1] if len(rows) > limit else None
    return MeaningPage(
        items=items,
        groups=[
            MeaningGroup(group=k, label=document.heading_of(loaded.body, k, cur.language))
            for k in asked
        ],
        next_cursor=None
        if last is None
        else encode_cursor(SORT_ID, [last.member_count, last.entity_key]),
    )


async def read_meaning(session: AsyncSession, project: uuid.UUID, meaning_id: str) -> MeaningItem:
    """One thing as the list serves it (its label is what a thing's page is titled with).

    Raises:
        RequestRejectedError: no such thing, or it is not scored for this library's model (404).
    """
    loaded = await document.load_set()
    async with project_tx(session, project):
        cur = await status.current(session, project, loaded)
        row = await _row(session, project, meaning_id)
        limits = cur.limits.get(row.name)
        if not cur.on or limits is None:
            raise not_found(meaning_id)
        scope = await query.library_scope(session, project)
        counts = await _counts(session, project, scope, [row])
        covers = await _covers(session, project, scope, [row])
    return _item(row, cur, limits, counts[row.entity_key], covers.get(row.entity_key))


async def _row(session: AsyncSession, project: uuid.UUID, meaning_id: str) -> reads.MeaningRow:
    try:
        row = await reads.meaning_row(session, project, meaning_id)
    except ValueError as exc:
        raise not_found(meaning_id) from exc
    if row is None:
        raise not_found(meaning_id)
    return row


async def meanings_of_photo(
    session: AsyncSession,
    project: uuid.UUID,
    image_id: str,
    kinds: Sequence[MeaningKind] | None,
) -> PhotoMeanings:
    """What one photo was recognised as, best score first; every kind unless ``kinds`` is given.

    Raises:
        RequestRejectedError: no such photo (404).
    """
    loaded = await document.load_set()
    async with project_tx(session, project):
        try:
            found = await photo_keys_by_image_id(session, project, [image_id])
        except (WireIdError, ValueError) as exc:
            raise rejection(404, 'not_found', f'no photo {image_id}') from exc
        key = found.get(to_wire(to_uuid(image_id)))
        if key is None:
            raise rejection(404, 'not_found', f'no photo {image_id}')
        cur = await status.current(session, project, loaded)
        held = await reads.meanings_of_photos(session, project, [key], list(kinds or ALL_KINDS))
    return PhotoMeanings(
        meanings=[
            PhotoMeaning(
                meaning_id=m.entity_id,
                name=m.name,
                label=document.label_of(
                    None if loaded is None else loaded.entry(m.name), m.name, cur.language
                ),
                kind=m.meaning_kind,
                score=0.0 if m.weight is None else m.weight,
            )
            for m in held.get(key, [])
        ]
    )


async def list_meaning_photos(
    session: AsyncSession, project: uuid.UUID, meaning_id: str, *, cursor: str | None, limit: int
) -> TimelinePhotos:
    """One page of the photos recognised as the thing, in the library's default order and views, tiles
    included. The stored matches are intersected with the filter and the view clauses by
    ``query.build``, so a hidden photo never comes back through a thing. The total follows the totals
    rule and is carried through the cursor (``bucket`` is empty: it is one list).

    Raises:
        RequestRejectedError: no such thing (404).
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    async with project_tx(session, project):
        scope = await query.library_scope(session, project)
        try:
            key = await reads.meaning_key(session, project, meaning_id)
        except ValueError as exc:
            raise not_found(meaning_id) from exc
        if key is None:
            raise not_found(meaning_id)
        return await list_pages.tile_page(
            session,
            scope,
            query.ListSpec(LibraryFilterSpec(), meaning_key=key),
            bucket='',
            cursor=cursor,
            limit=limit,
        )
