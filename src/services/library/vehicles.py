"""The library's vehicles: the people's own photos and videos grouped by the plate text read in them.

A vehicle is one stored folded plate text (:func:`src.domain.region_text.fold`, the fold every plate search uses), so
``ABC-123`` and ``ABC123`` are one. Two plates that only look alike (``AB0123``, ``ABD123``) are two vehicles; a search
finds both because it compares look-alike keys, and ranks the exact plate first (plan 15 section 4.6). The list, the
header of one vehicle and its sightings read the live readings of the photos the library's lists keep
(:func:`src.services.library.query.build`: the visibility list and the view clauses of its exclusion rules) and the
plates read in the videos among them, under the mode in force: while the library's plate reading is ``off`` every
route answers 400 ``plate_text_off``. Nothing here asks a registry or a model about a vehicle; it is a grouping of
text the person's own pictures hold.

Without a search the list is in plate order only (a walk of the fold index; measured in plan 15 section 4.5: 7.2 s for the
aggregate sorts at a million plate boxes); a search names at most :data:`NARROW_MAX` vehicles, and those are read
with their counts and ordered in memory by any sort the list allows.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from rapidfuzz.distance import Levenshtein

from src.config.project_context import project_api_base
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.boxes import box_text_predicate
from src.db.queries.item_filter.scope import Binder
from src.db.repos import library_vehicle_reads as reads
from src.db.session import project_tx
from src.domain.derived_keys import cache_key
from src.domain.library_filter import LibraryFilterSpec
from src.domain.region_text import fold, lookalike_key
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_vehicles import Vehicle, VehiclePage, VehicleSort, VehiclesQuery
from src.schemas.curation.views import SortOption
from src.services.curation.image_facts import thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import plate_text_filter, query
from src.services.privacy.cover_redaction import covers_by_key, served


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.db.queries.library_filter.objects import LibraryScope
    from src.schemas.curation.library_vehicles import Clearness
    from src.services.privacy.redact_boxes import PhotoRedaction

NOT_FOUND: Final = 'vehicle_not_found'
NARROW_MAX: Final = 200
"""The most vehicles one search lists."""
AGGREGATE_SORTS: Final[tuple[VehicleSort, ...]] = (
    'plate',
    'count',
    'last_seen',
    'first_seen',
    'confidence',
)
SORT_LABELS: Final[Mapping[str, str]] = {
    'plate': 'Plate',
    'count': 'Most sightings',
    'last_seen': 'Last seen',
    'first_seen': 'First seen',
    'confidence': 'Clearest reading',
    'closest': 'Closest match',
}
_CLEARNESS: Final = ('partial', 'confident', 'both_readers', 'typed')
_FAR_FUTURE: Final = 2**40
SORT_NEEDS_SEARCH: Final = 'Without a search the vehicles are listed in plate order only; add q to sort by count, time or clearness.'
CLOSEST_NEEDS_FUZZY: Final = 'closest is the order of a fuzzy search (match=fuzzy).'


def _refused(code: str, message: str) -> RequestRejectedError:
    return RequestRejectedError(400, {'error': code, 'message': message})


@dataclass(frozen=True)
class Entry:
    """One vehicle as the two statements (photos, videos) report it, merged."""

    vehicle: str
    sightings: int
    photos: int
    videos: int
    first_seen: dt.datetime | None
    last_seen: dt.datetime | None
    has_places: bool
    shown: str
    rank: int
    conf: float | None
    cover_kind: str
    cover_key: int
    cover_image_id: uuid.UUID
    content_sha256: bytes
    imohash: bytes


def _earliest(a: dt.datetime | None, b: dt.datetime | None) -> dt.datetime | None:
    return min((x for x in (a, b) if x is not None), default=None)


def _latest(a: dt.datetime | None, b: dt.datetime | None) -> dt.datetime | None:
    return max((x for x in (a, b) if x is not None), default=None)


def _cover(
    p: Mapping[str, Any] | None, v: Mapping[str, Any] | None
) -> tuple[Mapping[str, Any], str]:
    """The statement row whose reading is the clearer (a photo's on a tie) and its kind."""
    if p is not None and (v is None or p['rank'] >= v['rank']):
        return p, 'photo'
    if v is None:
        msg = 'a vehicle is in at least one of the two statements'
        raise ValueError(msg)
    return v, 'video'


def merge(
    photo_rows: Sequence[Mapping[str, Any]], video_rows: Sequence[Mapping[str, Any]]
) -> list[Entry]:
    """The entries of two statements by fold, in plate order: counts added, the first and last time widened, the
    cover the clearer reading (a photo on a tie)."""
    photos = {r['vehicle']: r for r in photo_rows}
    videos = {r['vehicle']: r for r in video_rows}
    out: list[Entry] = []
    for vehicle in sorted(photos.keys() | videos.keys()):
        p, v = photos.get(vehicle), videos.get(vehicle)
        best, kind = _cover(p, v)
        out.append(
            Entry(
                vehicle=vehicle,
                sightings=sum(int(r['sightings']) for r in (p, v) if r is not None),
                photos=0 if p is None else int(p['n']),
                videos=0 if v is None else int(v['n']),
                first_seen=_earliest(*(None if r is None else r['first_seen'] for r in (p, v))),
                last_seen=_latest(*(None if r is None else r['last_seen'] for r in (p, v))),
                has_places=any(bool(r['has_places']) for r in (p, v) if r is not None),
                shown=best['shown'],
                rank=int(best['rank']),
                conf=best['conf'],
                cover_kind=kind,
                cover_key=int(best['cover_key']),
                cover_image_id=best['cover_image_id'],
                content_sha256=best['content_sha256'],
                imohash=best['imohash'],
            )
        )
    return out


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _vehicle(entry: Entry, redactions: Mapping[int, PhotoRedaction]) -> Vehicle:
    prefix = project_api_base()
    image_id = to_wire(entry.cover_image_id)
    key = cache_key(entry.content_sha256, entry.imohash)
    clearness: Clearness = _CLEARNESS[entry.rank]
    return Vehicle(
        vehicle_id=entry.vehicle,
        text=entry.shown,
        sighting_count=entry.sightings,
        photo_count=entry.photos,
        video_count=entry.videos,
        first_seen=_iso(entry.first_seen),
        last_seen=_iso(entry.last_seen),
        clearness=clearness,
        has_places=entry.has_places,
        cover_kind='photo' if entry.cover_kind == 'photo' else 'video',
        cover_image_id=image_id,
        cover_thumbnail_url=thumbnail_url(prefix, image_id, key),
        **served(redactions[entry.cover_key]),
    )


def _sort_options(sorts: Sequence[VehicleSort]) -> list[SortOption]:
    return [{'id': s, 'label': SORT_LABELS[s]} for s in sorts]


def _sort_id(sort: str) -> str:
    return f'vehicles:{sort}'


def _seconds(value: dt.datetime | None, *, missing: int) -> int:
    return missing if value is None else int(value.replace(tzinfo=dt.UTC).timestamp())


def order_key(sort: str, entry: Entry, strict: str, key: str) -> list[int | str]:
    """The sort key of ``entry`` as JSON scalars (ints and text): what the list is ordered by and what its cursor
    carries. ``strict`` is the typed plate's fold and ``key`` its look-alike key. A strict match ranks before a
    look-alike match in the plate order; ``closest`` ranks by key distance, then by distance between the folds."""
    match sort:
        case 'count':
            return [-entry.sightings, entry.vehicle]
        case 'last_seen':
            return [-_seconds(entry.last_seen, missing=0), entry.vehicle]
        case 'first_seen':
            return [_seconds(entry.first_seen, missing=_FAR_FUTURE), entry.vehicle]
        case 'confidence':
            return [-entry.rank, -round((entry.conf or 0.0) * 1000), entry.vehicle]
        case 'closest':
            return [
                Levenshtein.distance(key, lookalike_key(entry.vehicle)),
                Levenshtein.distance(strict, entry.vehicle),
                entry.vehicle,
            ]
        case _:
            return [0 if entry.vehicle == strict else 1, entry.vehicle]


async def visible(
    session: AsyncSession, project: uuid.UUID
) -> tuple[LibraryScope, query.BuiltList]:
    """The library's scope and the photos its default list keeps: the conjuncts every vehicle statement starts from.
    Inside ``project_tx``.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
    """
    await plate_text_filter.require_reading_on(session, project)
    scope = await query.library_scope(session, project, positions=False)
    return scope, query.build(scope, query.ListSpec(LibraryFilterSpec()))


def _resume(cursor: str | None, sort: str) -> list[Any] | None:
    """The key values the page resumes after, or ``None`` for the first page.

    Raises:
        CursorError: the cursor is garbage or belongs to another order (400).
    """
    return None if cursor is None else decode_cursor(cursor, sort_id=_sort_id(sort))


async def _plate_page(
    session: AsyncSession,
    project: uuid.UUID,
    built: query.BuiltList,
    q: VehiclesQuery,
    after: list[Any] | None,
) -> tuple[list[Entry], bool, list[list[Any]]]:
    """The next ``q.limit`` vehicles in plate order and whether more follow, with the cursor values of each: the fold
    page of each kind, then the statistics of the page's folds only."""
    last = None if after is None else str(after[0])
    limit = q.limit + 1
    folds = sorted(
        {
            f
            for kind in ('photo', 'video')
            for f in await reads.fold_page(
                session,
                kind,
                built.where,
                built.params,
                project=project,
                after=last,
                limit=limit,
            )
        }
    )[:limit]
    if not folds:
        return [], False, []
    binder = Binder(prefix='veh')
    bound = binder.bind(folds, cast='text[]')
    entries = await _statistics(
        session,
        built,
        binder,
        f'bx.text_fold = ANY({bound})',
        f'r.text_fold = ANY({bound})',
        len(folds),
    )
    page = entries[: q.limit]
    return page, len(entries) > q.limit, [[e.vehicle] for e in page]


async def _statistics(
    session: AsyncSession,
    built: query.BuiltList,
    binder: Binder,
    photo_selector: str,
    video_selector: str,
    limit: int,
) -> list[Entry]:
    params = {**built.params, **binder.params}
    photos = await reads.stats(session, 'photo', built.where, params, photo_selector, limit=limit)
    videos = await reads.stats(session, 'video', built.where, params, video_selector, limit=limit)
    return merge(photos, videos)


async def list_vehicles(session: AsyncSession, project: uuid.UUID, q: VehiclesQuery) -> VehiclePage:
    """One page of vehicles.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``, ``text_too_short``, ``fuzzy_not_supported``,
            ``text_invalid`` or ``plate_text_too_many`` for the ``q`` filter, ``vehicle_sort_needs_search`` for an
            aggregate sort of a list with no ``q``, ``vehicle_sort_unavailable`` for ``closest`` of a search that is
            not fuzzy.
        CursorError: a cursor of another order (the route answers 400).
    """
    if q.q is None and q.sort != 'plate':
        raise _refused('vehicle_sort_needs_search', SORT_NEEDS_SEARCH)
    if q.sort == 'closest' and q.match != 'fuzzy':
        raise _refused('vehicle_sort_unavailable', CLOSEST_NEEDS_FUZZY)
    after = _resume(q.cursor, q.sort)
    async with project_tx(session, project):
        _scope, built = await visible(session, project)
        if q.q is None:
            kept, more, cursors = await _plate_page(session, project, built, q, after)
            sorts: list[VehicleSort] = ['plate']
        else:
            kept, more, cursors = await _search_page(session, project, built, q, q.q, after)
            sorts = [*AGGREGATE_SORTS]
            if q.match == 'fuzzy':
                sorts.append('closest')
        redactions = await covers_by_key(session, project, [e.cover_key for e in kept])
    next_cursor = encode_cursor(_sort_id(q.sort), cursors[-1]) if more and kept else None
    return VehiclePage(
        vehicles=[_vehicle(e, redactions) for e in kept],
        sort_options=_sort_options(sorts),
        next_cursor=next_cursor,
    )


async def _search_page(
    session: AsyncSession,
    project: uuid.UUID,
    built: query.BuiltList,
    q: VehiclesQuery,
    text: str,
    after: list[Any] | None,
) -> tuple[list[Entry], bool, list[list[Any]]]:
    """The vehicles a search names, ordered in memory by ``q.sort`` and paged after ``after``, with the cursor values
    of each."""
    found = await plate_text_filter.resolve(session, project, text, q.match)
    binder = Binder(prefix='veh')
    photo_selector = box_text_predicate(found.query, binder, 'bx')
    if found.item_keys is not None:
        photo_selector += (
            f' AND i.item_key = ANY({binder.bind(list(found.item_keys), cast="bigint[]")})'
        )
    video_selector = (
        f'r.text_key = ANY({binder.bind(list(found.keys), cast="text[]")})'
        if found.keys
        else 'FALSE'
    )
    entries = await _statistics(
        session, built, binder, photo_selector, video_selector, NARROW_MAX + 1
    )
    if len(entries) > NARROW_MAX:
        raise _refused('plate_text_too_many', plate_text_filter.TOO_MANY_SENTENCE)
    profile = await plate_text_filter.fold_profile(session, project)
    strict = fold(text, profile.text_confusables)
    key = lookalike_key(strict)
    keyed = sorted(
        ((order_key(q.sort, e, strict, key), e) for e in entries), key=lambda pair: pair[0]
    )
    rest = [(k, e) for k, e in keyed if after is None or k > after]
    page = rest[: q.limit]
    return [e for _, e in page], len(rest) > q.limit, [k for k, _ in page]


async def get_vehicle(session: AsyncSession, project: uuid.UUID, vehicle_id: str) -> Vehicle:
    """The header of one vehicle.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``; 404 ``vehicle_not_found`` when no visible photo or video holds
            the plate.
    """
    async with project_tx(session, project):
        _scope, built = await visible(session, project)
        binder = Binder(prefix='veh')
        bound = binder.bind([vehicle_id], cast='text[]')
        entries = await _statistics(
            session, built, binder, f'bx.text_fold = ANY({bound})', f'r.text_fold = ANY({bound})', 1
        )
        redactions = await covers_by_key(session, project, [e.cover_key for e in entries])
    if not entries:
        raise RequestRejectedError(
            404, {'error': NOT_FOUND, 'message': f'no photo or video holds {vehicle_id}'}
        )
    return _vehicle(entries[0], redactions)


__all__ = ['CursorError', 'get_vehicle', 'list_vehicles']
