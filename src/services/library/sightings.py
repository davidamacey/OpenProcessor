"""The analyst's reads of one vehicle: its sightings, its map, the plates seen with it and the plates seen near it
(plan 15 section 4.5, queries Q2 to Q5).

A sighting is a plate box of a photo or a plate read on a vehicle track of a video; the vehicle is the strict folded
text (look-alike keys never merge two vehicles). Every read runs under the library's visibility (hidden, trashed and
excluded photos and videos are no sightings) and the plate mode (400 ``plate_text_off`` while it is ``off``). Wire ids
are built from public ids only: ``p.<item id>.<box id>`` and ``v.<image id>.<track number>``. The location policy
``drop`` serves no position: the map is empty with a served sentence and a sighting has no place.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import project_api_base
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_vehicle_reads as reads, sighting_reads as sightings_reads
from src.db.session import project_tx
from src.domain.derived_keys import cache_key
from src.domain.library_events import haversine_km
from src.domain.location_policy import position_within, serves_places
from src.domain.text_consensus import TEXT_CHOICE_AGREE
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_photo_plate_text import PlateTextReading
from src.schemas.curation.library_vehicles import (
    MapPoint,
    NearbyVehicle,
    SightingOpen,
    SightingPlace,
    TogetherVehicle,
    VehicleMap,
    VehicleMapQuery,
    VehicleNearby,
    VehicleNearbyQuery,
    VehicleSighting,
    VehicleSightings,
    VehicleSightingsQuery,
    VehicleTogether,
    VehicleTogetherQuery,
)
from src.services.curation.image_facts import thumbnail_url
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import vehicles
from src.services.library.plate_readings import reading_wire
from src.services.library.video.plates_view import still_url
from src.services.privacy.cover_redaction import covers_by_frame, covers_by_key, served


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.services.privacy.redact_boxes import PhotoRedaction

TOO_MANY: Final = 'vehicle_too_many_sightings'
TOO_MANY_SENTENCE: Final = (
    'This plate has more than 20,000 sightings: narrow them by time with from and to.'
)
POSITIONS_OFF: Final = 'Positions are not kept in this library, so there is no map.'
TOGETHER_SIGHTINGS: Final = 500
NEARBY_SIGHTINGS: Final = 200
MAP_POINTS: Final = 2_000
DRIVE_GAP: Final = dt.timedelta(minutes=30)
METRES_PER_DEGREE: Final = 111_320.0


def _refused(code: str, message: str) -> RequestRejectedError:
    return RequestRejectedError(400, {'error': code, 'message': message})


def _utc(value: dt.datetime | None) -> dt.datetime | None:
    """A bound of a time range as naive UTC, which is how the sightings' clocks are stored."""
    if value is None:
        return None
    return value.astimezone(dt.UTC).replace(tzinfo=None) if value.tzinfo else value


def _iso(value: dt.datetime | None) -> str | None:
    return None if value is None else value.isoformat()


def _seen(row: Mapping[str, Any]) -> dt.datetime | None:
    return None if row['seen'] == sightings_reads.NEVER else row['seen']


def _sort_key(row: Mapping[str, Any]) -> tuple[dt.datetime, str, int]:
    return (row['seen'], row['kind'], int(row['ref']))


def _merge(
    photos: Sequence[Mapping[str, Any]], videos: Sequence[Mapping[str, Any]], *, newest: bool
) -> list[Mapping[str, Any]]:
    return sorted([*photos, *videos], key=_sort_key, reverse=newest)


def _sighting_id(row: Mapping[str, Any]) -> str:
    if row['kind'] == sightings_reads.PHOTO:
        return f'p.{to_wire(row["crop_id"])}.{row["box_id"]}'
    return f'v.{to_wire(row["image_id"])}.{row["track_no"]}'


def _video_reading(row: Mapping[str, Any]) -> PlateTextReading:
    disagree = bool(row['text_disagreement'])
    agree = row['text_choice'] == TEXT_CHOICE_AGREE
    return PlateTextReading(
        vehicle_item=to_wire(row['image_id']),
        box_id=f't{row["track_no"]}',
        bbox_norm=[float(v) for v in row['bbox']],
        text=row['text'],
        tier=row['text_tier'],
        agreement='disagree' if disagree else 'agree' if agree else 'single',
        texts=row['texts'] if disagree else None,
        reader=row['text_reader'],
        source='machine',
    )


def _place(row: Mapping[str, Any], policy: str | None) -> SightingPlace | None:
    kept = position_within(row['lat'], row['lon'], policy)
    return None if kept is None else SightingPlace(lat=float(kept[0]), lon=float(kept[1]))


def _within(rows: Sequence[Mapping[str, Any]], policy: str | None) -> list[Mapping[str, Any]]:
    """The rows that have a position under ``policy``, each with the position it allows."""
    return [
        {**r, 'lat': kept[0], 'lon': kept[1]}
        for r in rows
        if (kept := position_within(r['lat'], r['lon'], policy)) is not None
    ]


def _open(row: Mapping[str, Any]) -> SightingOpen:
    video = row['kind'] == sightings_reads.VIDEO
    return SightingOpen(
        image_id=to_wire(row['image_id']), t=float(row['best_t_s']) if video else None
    )


def _frame(row: Mapping[str, Any]) -> tuple[int, float] | None:
    """The frame of the kept still a video sighting's thumbnail shows; ``None`` when it shows a photo or a poster."""
    if row['kind'] == sightings_reads.VIDEO and row['still_kept']:
        return int(row['photo_key']), float(row['still_t_s'])
    return None


async def _covers(
    session: AsyncSession, project: uuid.UUID, rows: Sequence[Mapping[str, Any]]
) -> list[PhotoRedaction]:
    """What each row's thumbnail is covered with, in the rows' order: one batched read for the photos and posters
    and one for the kept stills (inside the caller's ``project_tx``)."""
    frames = [_frame(r) for r in rows]
    by_key = await covers_by_key(
        session,
        project,
        [int(r['photo_key']) for r, f in zip(rows, frames, strict=True) if f is None],
    )
    by_frame = await covers_by_frame(session, project, [f for f in frames if f is not None])
    return [
        by_key[int(r['photo_key'])] if f is None else by_frame[f]
        for r, f in zip(rows, frames, strict=True)
    ]


def _wire(row: Mapping[str, Any], *, policy: str | None, cover: PhotoRedaction) -> VehicleSighting:
    prefix = project_api_base()
    image_id = to_wire(row['image_id'])
    video = row['kind'] == sightings_reads.VIDEO
    thumbnail = (
        still_url(row['image_id'], row['still_t_s'])
        if video and row['still_kept']
        else thumbnail_url(prefix, image_id, cache_key(row['content_sha256'], row['imohash']))
    )
    return VehicleSighting(
        sighting_id=_sighting_id(row),
        kind='video' if video else 'photo',
        image_id=image_id,
        thumbnail_url=thumbnail,
        box=[float(v) for v in row['bbox']],
        seen_at=_iso(row['taken_local']),
        seen_utc=_iso(_seen(row)),
        video_t_s=float(row['start_s']) if video else None,
        video_end_s=float(row['end_s']) if video else None,
        place=_place(row, policy),
        reading=_video_reading(row) if video else reading_wire(row),
        open=_open(row),
        **served(cover),
    )


def _resume(cursor: str | None, order: str) -> tuple[dt.datetime, str, int] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=f'sightings:{order}')
    try:
        return dt.datetime.fromisoformat(values[0]), str(values[1]), int(values[2])
    except (IndexError, TypeError, ValueError) as exc:
        msg = 'cursor belongs to a different sort'
        raise CursorError(msg) from exc


async def _too_many(
    session: AsyncSession,
    built: Any,
    project: uuid.UUID,
    vehicle_id: str,
    seen_from: dt.datetime | None,
    seen_to: dt.datetime | None,
) -> None:
    total = await sightings_reads.count_sightings(
        session,
        built.where,
        built.params,
        project=project,
        vehicle=vehicle_id,
        seen_from=seen_from,
        seen_to=seen_to,
    )
    if total > sightings_reads.SIGHTINGS_MAX:
        raise _refused(TOO_MANY, TOO_MANY_SENTENCE)


async def _both(
    session: AsyncSession,
    built: Any,
    project: uuid.UUID,
    vehicle_id: str,
    *,
    limit: int,
    newest: bool = True,
    seen_from: dt.datetime | None = None,
    seen_to: dt.datetime | None = None,
    after: tuple[dt.datetime, str, int] | None = None,
    positioned: bool = False,
    texts: bool = True,
) -> list[Mapping[str, Any]]:
    """The first ``limit`` sightings of the vehicle in photos and videos together, in the page's order."""
    found: list[Mapping[str, Any]] = []
    for kind in (sightings_reads.PHOTO, sightings_reads.VIDEO):
        found.extend(
            await sightings_reads.sightings(
                session,
                kind,
                built.where,
                built.params,
                project=project,
                vehicle=vehicle_id,
                limit=limit,
                newest=newest,
                seen_from=seen_from,
                seen_to=seen_to,
                after=after,
                positioned=positioned,
                texts=texts,
            )
        )
    return _merge(found, [], newest=newest)[:limit]


async def vehicle_sightings(
    session: AsyncSession, project: uuid.UUID, vehicle_id: str, q: VehicleSightingsQuery
) -> VehicleSightings:
    """The sightings of the vehicle, newest or oldest first, a page of them.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``, ``vehicle_too_many_sightings`` (more than 20,000 in the range).
        CursorError: a cursor of another order (the route answers 400).
    """
    newest = q.order == 'newest'
    after = _resume(q.cursor, q.order)
    seen_from, seen_to = _utc(q.from_utc), _utc(q.to_utc)
    async with project_tx(session, project):
        scope, built = await vehicles.visible(session, project)
        if after is None:
            await _too_many(session, built, project, vehicle_id, seen_from, seen_to)
        rows = await _both(
            session,
            built,
            project,
            vehicle_id,
            limit=q.limit + 1,
            newest=newest,
            seen_from=seen_from,
            seen_to=seen_to,
            after=after,
        )
        page = rows[: q.limit]
        covers = await _covers(session, project, page)
    last = page[-1] if page else None
    more = (
        encode_cursor(
            f'sightings:{q.order}',
            [last['seen'].isoformat(timespec='microseconds'), last['kind'], int(last['ref'])],
        )
        if len(rows) > q.limit and last is not None
        else None
    )
    return VehicleSightings(
        vehicle_id=vehicle_id,
        sightings=[
            _wire(r, policy=scope.location_policy, cover=c)
            for r, c in zip(page, covers, strict=True)
        ],
        next_cursor=more,
    )


def _thin(rows: Sequence[Mapping[str, Any]]) -> tuple[list[Mapping[str, Any]], bool]:
    """At most :data:`MAP_POINTS` of ``rows`` at an even stride, the first and the last kept."""
    if len(rows) <= MAP_POINTS:
        return list(rows), False
    step = (len(rows) - 1) / (MAP_POINTS - 1)
    return [rows[round(i * step)] for i in range(MAP_POINTS)], True


def _drives(rows: Sequence[Mapping[str, Any]]) -> list[list[MapPoint]]:
    """The points in time order, a new run wherever two are more than :data:`DRIVE_GAP` apart."""
    runs: list[list[MapPoint]] = []
    previous: dt.datetime | None = None
    for row in rows:
        at = row['seen']
        if previous is None or at - previous > DRIVE_GAP:
            runs.append([])
        runs[-1].append(
            MapPoint(
                lat=float(row['lat']),
                lon=float(row['lon']),
                seen_utc=_iso(at),
                sighting_id=_sighting_id(row),
                open=_open(row),
            )
        )
        previous = at
    return runs


async def vehicle_map(
    session: AsyncSession, project: uuid.UUID, vehicle_id: str, q: VehicleMapQuery
) -> VehicleMap:
    """The vehicle's dated, positioned sightings in time order as drives, thinned to 2,000 points.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``, ``vehicle_too_many_sightings``.
    """
    seen_from, seen_to = _utc(q.from_utc), _utc(q.to_utc)
    async with project_tx(session, project):
        scope, built = await vehicles.visible(session, project)
        if not serves_places(scope.location_policy):
            return VehicleMap(vehicle_id=vehicle_id, segments=[], thinned=False, note=POSITIONS_OFF)
        await _too_many(session, built, project, vehicle_id, seen_from, seen_to)
        rows = await _both(
            session,
            built,
            project,
            vehicle_id,
            limit=sightings_reads.SIGHTINGS_MAX,
            newest=False,
            seen_from=seen_from,
            seen_to=seen_to,
            positioned=True,
            texts=False,
        )
    dated = _within([r for r in rows if r['seen'] != sightings_reads.NEVER], scope.location_policy)
    kept, thinned = _thin(dated)
    return VehicleMap(vehicle_id=vehicle_id, segments=_drives(kept), thinned=thinned, note=None)


def _newest(rows: Sequence[Mapping[str, Any]], kind: str) -> list[Mapping[str, Any]]:
    return [r for r in rows if r['kind'] == kind]


def _together_rows(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    photo = _newest(rows, sightings_reads.PHOTO)
    video = _newest(rows, sightings_reads.VIDEO)
    return (
        {
            'photos': [r['photo_key'] for r in photo],
            'refs': [r['ref'] for r in photo],
            'seens': [r['seen'] for r in photo],
        },
        {
            'photos': [r['photo_key'] for r in video],
            'refs': [r['ref'] for r in video],
            'starts': [r['start_s'] for r in video],
            'ends': [r['end_s'] for r in video],
            'seens': [r['seen'] for r in video],
        },
    )


def _page_after(
    keyed: Sequence[tuple[list[Any], Any]], after: list[Any] | None, limit: int, sort_id: str
) -> tuple[list[Any], str | None]:
    """The page of an in-memory order after ``after`` and the cursor of the next one."""
    rest = [(k, v) for k, v in keyed if after is None or k > after]
    page = rest[:limit]
    more = encode_cursor(sort_id, page[-1][0]) if len(rest) > limit and page else None
    return [v for _, v in page], more


async def vehicle_together(
    session: AsyncSession, project: uuid.UUID, vehicle_id: str, q: VehicleTogetherQuery
) -> VehicleTogether:
    """The other plates in the same photo, or in the same video at the same time (within ``window_s``), for the
    vehicle's latest 500 sightings: grouped, the most often together first.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
        CursorError: a cursor of another order (the route answers 400).
    """
    sort_id = 'vehicles:together'
    after = None if q.cursor is None else decode_cursor(q.cursor, sort_id=sort_id)
    async with project_tx(session, project):
        _scope, built = await vehicles.visible(session, project)
        latest = await _both(
            session, built, project, vehicle_id, limit=TOGETHER_SIGHTINGS, texts=False
        )
        photo_rows, video_rows = _together_rows(latest)
        found = await reads.together(
            session,
            project=project,
            vehicle=vehicle_id,
            photo_rows=photo_rows,
            video_rows=video_rows,
            window_s=float(q.window_s),
        )
    counts: dict[str, int] = {}
    last: dict[str, dt.datetime] = {}
    shown: dict[str, str] = {}
    for r in found:
        vehicle = r['vehicle']
        counts[vehicle] = counts.get(vehicle, 0) + int(r['together'])
        if r['last_together'] is not None:
            last[vehicle] = max(last.get(vehicle, r['last_together']), r['last_together'])
        shown.setdefault(vehicle, r['shown'])
    merged = [
        TogetherVehicle(
            vehicle_id=v, text=shown[v], together_count=n, last_together=_iso(last.get(v))
        )
        for v, n in counts.items()
    ]
    keyed = sorted(
        (([-v.together_count, v.vehicle_id], v) for v in merged), key=lambda pair: pair[0]
    )
    page, more = _page_after(keyed, after, q.limit, sort_id)
    return VehicleTogether(vehicle_id=vehicle_id, vehicles=page, next_cursor=more)


def _box(lat: float, lon: float, radius_m: int) -> tuple[float, float, float, float]:
    """The degree box ``(lon1, lat1, lon2, lat2)`` around a place that holds every point within ``radius_m`` metres."""
    d_lat = radius_m / METRES_PER_DEGREE
    d_lon = radius_m / (METRES_PER_DEGREE * max(math.cos(math.radians(lat)), 0.01))
    return (lon + d_lon, lat + d_lat, lon - d_lon, lat - d_lat)


async def vehicle_nearby(
    session: AsyncSession, project: uuid.UUID, vehicle_id: str, q: VehicleNearbyQuery
) -> VehicleNearby:
    """The other plates seen within ``radius_m`` metres of the vehicle's latest 200 positioned sightings, grouped by
    how many of those places they were seen at, the most places first.

    Raises:
        RequestRejectedError: 400 ``plate_text_off``.
        CursorError: a cursor of another order (the route answers 400).
    """
    sort_id = 'vehicles:nearby'
    after = None if q.cursor is None else decode_cursor(q.cursor, sort_id=sort_id)
    async with project_tx(session, project):
        scope, built = await vehicles.visible(session, project)
        if not serves_places(scope.location_policy):
            return VehicleNearby(vehicle_id=vehicle_id, vehicles=[], next_cursor=None)
        latest = await _both(
            session,
            built,
            project,
            vehicle_id,
            limit=NEARBY_SIGHTINGS,
            positioned=True,
            texts=False,
        )
        places = list(
            dict.fromkeys(
                (round(float(r['lat']), 5), round(float(r['lon']), 5))
                for r in _within(latest, scope.location_policy)
            )
        )
        found = (
            await reads.nearby(
                session,
                built.where,
                built.params,
                vehicle=vehicle_id,
                boxes=[_box(lat, lon, q.radius_m) for lat, lon in places],
            )
            if places
            else []
        )
    shared: dict[str, set[int]] = {}
    nearest: dict[str, float] = {}
    shown: dict[str, str] = {}
    for r in _within(found, scope.location_policy):
        origin = places[int(r['probe']) - 1]
        metres = haversine_km(origin, (float(r['lat']), float(r['lon']))) * 1000
        if metres > q.radius_m:
            continue
        shared.setdefault(r['vehicle'], set()).add(int(r['probe']))
        nearest[r['vehicle']] = min(nearest.get(r['vehicle'], metres), metres)
        shown.setdefault(r['vehicle'], r['shown'])
    keyed = sorted(([-len(shared[v]), round(nearest[v]), v], v) for v in shared)
    page, more = _page_after(keyed, after, q.limit, sort_id)
    return VehicleNearby(
        vehicle_id=vehicle_id,
        vehicles=[
            NearbyVehicle(
                vehicle_id=v,
                text=shown[v],
                shared_places=len(shared[v]),
                nearest_m=round(nearest[v]),
            )
            for v in page
        ],
        next_cursor=more,
    )
