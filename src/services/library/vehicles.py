"""The library's vehicles: the people's own photos grouped by the plate text read in them.

A vehicle is one folded plate text (:func:`src.domain.region_text.fold`, the fold every plate search uses), so
``ABC-123`` and ``ABC123`` are one. The list, the header of one vehicle and the photos holding it read the
live readings of the photos the library's lists keep (:func:`src.services.library.query.build`: the
visibility list and the view clauses of its exclusion rules), under the mode in force: while the library's
plate reading is ``off`` every route answers 400 ``plate_text_off``. Nothing here asks a registry or a
model about a vehicle; it is a grouping of text the person's photos hold.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import project_api_base
from src.core.exceptions import RequestRejectedError
from src.db.queries.item_filter.boxes import box_text_predicate
from src.db.queries.item_filter.scope import Binder
from src.db.repos import library_vehicle_reads as reads
from src.db.session import project_tx
from src.domain.derived_keys import cache_key
from src.domain.library_filter import LibraryFilterSpec
from src.domain.region_text import BoxTextQuery
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_vehicles import (
    Vehicle,
    VehiclePage,
    VehiclePhoto,
    VehiclePhotos,
    VehiclesQuery,
)
from src.services.curation.image_facts import thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import plate_text_filter, query
from src.services.library.plate_readings import reading_wire
from src.services.library.tiles import keyed_tiles_for
from src.services.privacy.cover_redaction import covers_by_key, served


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_vehicles import VehiclePhotosQuery
    from src.services.privacy.redact_boxes import PhotoRedaction

NOT_FOUND: Final = 'vehicle_not_found'


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _vehicle(row: Mapping[str, Any], redactions: Mapping[int, PhotoRedaction]) -> Vehicle:
    prefix = project_api_base()
    image_id = to_wire(row['cover_image_id'])
    key = cache_key(row['content_sha256'], row['imohash'])
    return Vehicle(
        vehicle_id=row['vehicle'],
        text=row['shown'],
        photo_count=int(row['n']),
        first_seen=_iso(row['first_seen']),
        last_seen=_iso(row['last_seen']),
        cover_image_id=image_id,
        cover_thumbnail_url=thumbnail_url(prefix, image_id, key),
        **served(redactions[row['cover_key']]),
    )


def _sort_id(sort: str) -> str:
    return f'vehicles:{sort}'


def _after(cursor: str | None, sort: reads.Sort) -> tuple[Any, str] | None:
    """The values the keyset resumes after, or ``None`` for the first page.

    Raises:
        CursorError: the cursor is garbage or belongs to another order (400).
    """
    if cursor is None:
        return None
    value, vehicle = decode_cursor(cursor, sort_id=_sort_id(sort))
    try:
        return (dt.datetime.fromisoformat(value) if sort == 'last_seen' else int(value)), str(
            vehicle
        )
    except (TypeError, ValueError) as exc:
        msg = 'cursor belongs to a different sort'
        raise CursorError(msg) from exc


def _cursor_of(row: Mapping[str, Any], sort: reads.Sort) -> str:
    value = row['last_key'].isoformat() if sort == 'last_seen' else int(row['n'])
    return encode_cursor(_sort_id(sort), [value, row['vehicle']])


async def _base(session: AsyncSession, project: uuid.UUID) -> query.BuiltList:
    """The photos the library's default list keeps: the conjuncts every vehicle statement starts from."""
    await plate_text_filter.require_reading_on(session, project)
    scope = await query.library_scope(session, project, positions=False)
    return query.build(scope, query.ListSpec(LibraryFilterSpec()))


async def list_vehicles(session: AsyncSession, project: uuid.UUID, q: VehiclesQuery) -> VehiclePage:
    """One page of vehicles.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``, ``text_too_short``, ``fuzzy_not_supported``,
            ``text_invalid`` or ``plate_text_too_many`` for the ``q`` filter.
        CursorError: a cursor of another order (the route answers 400).
    """
    after = _after(q.cursor, q.sort)
    async with project_tx(session, project):
        built = await _base(session, project)
        binder = Binder(prefix='veh')
        test = None
        if q.q is not None:
            found = await plate_text_filter.resolve(session, project, q.q, q.match)
            test = box_text_predicate(found.query, binder, 'bx')
            if found.item_keys is not None:
                test += (
                    f' AND i.item_key = ANY({binder.bind(list(found.item_keys), cast="bigint[]")})'
                )
        rows = await reads.vehicles(
            session,
            built.where,
            {**built.params, **binder.params},
            test,
            q.sort,
            after=after,
            limit=q.limit + 1,
        )
        kept = rows[: q.limit]
        redactions = await covers_by_key(session, project, [r['cover_key'] for r in kept])
    more = _cursor_of(kept[-1], q.sort) if len(rows) > q.limit and kept else None
    return VehiclePage(vehicles=[_vehicle(r, redactions) for r in kept], next_cursor=more)


async def get_vehicle(session: AsyncSession, project: uuid.UUID, vehicle_id: str) -> Vehicle:
    """The header of one vehicle.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``; 404 ``vehicle_not_found`` when no visible
            photo holds the plate.
    """
    async with project_tx(session, project):
        built = await _base(session, project)
        binder = Binder(prefix='veh')
        test = box_text_predicate(BoxTextQuery(folds=(vehicle_id,)), binder, 'bx')
        rows = await reads.vehicles(
            session,
            built.where,
            {**built.params, **binder.params},
            test,
            'count',
            after=None,
            limit=1,
        )
        redactions = await covers_by_key(session, project, [r['cover_key'] for r in rows])
    if not rows:
        raise RequestRejectedError(
            404, {'error': NOT_FOUND, 'message': f'no photo holds {vehicle_id}'}
        )
    return _vehicle(rows[0], redactions)


async def vehicle_photos(
    session: AsyncSession, project: uuid.UUID, vehicle_id: str, q: VehiclePhotosQuery
) -> VehiclePhotos:
    """The photos holding the plate, newest first (the library's timeline order, keyset paged), each
    with its tile and the readings of the plate in it.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
        CursorError: a cursor of another order (the route answers 400).
    """
    async with project_tx(session, project):
        await plate_text_filter.require_reading_on(session, project)
        spec = query.ListSpec(LibraryFilterSpec(plate_text=vehicle_id, plate_text_match='exact'))
        scope = await query.library_scope(
            session, project, typed_text=query.typed_text_of(spec.filter)
        )
        page = await query.page_keys(session, scope, spec, cursor=q.cursor, limit=q.limit)
        tiles = await keyed_tiles_for(session, scope, page.photo_keys)
        rows = await reads.readings_of(session, project, page.photo_keys, vehicle_id)
    by_photo: dict[int, list[Any]] = {}
    for row in rows:
        by_photo.setdefault(int(row['photo_key']), []).append(reading_wire(row))
    photos = [VehiclePhoto(tile=tile, readings=by_photo.get(key, [])) for key, tile in tiles]
    return VehiclePhotos(vehicle_id=vehicle_id, photos=photos, next_cursor=page.next_cursor)
