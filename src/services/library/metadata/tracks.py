"""Storing GPS tracks under the project's location policy, and how a track is named on the wire.

A track is one segment of a file (a video's embedded track, a GPX ``trkseg``). ``drop`` stores no
point, so no row (the table has no ``drop`` value): only the file's ``has_track`` says there was one. ``store_coarse`` stores one point
per 30 seconds, rounded (:func:`~src.domain.gps_track.apply_track_policy`). Points are numbered from 0
in time order once the policy has chosen them, so a row's ``n_points - 1`` is its last ``seq``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import project_api_base
from src.core.upload_limits import GPX_MAX_BYTES
from src.db.repos import settings as settings_repo
from src.db.repos.erased_originals import clear as clear_tombstones
from src.db.repos.library_track_reads import (
    TRACK_SORT,
    VIDEO_SORT,
    cards_by_keys,
    photos_along,
    points_page,
    track_by_id,
    track_total,
    tracks_page,
    video_total,
    videos_page,
)
from src.db.repos.library_tracks import (
    NewPoint,
    NewTrack,
    delete_all_tracks,
    delete_file_segments,
    delete_tracks,
    insert_tracks,
    points_of,
    replace_points,
    tracks_to_coarsen,
)
from src.db.repos.library_videos import delete_embedded_tracks
from src.db.session import project_tx
from src.domain.date_words import day_words
from src.domain.derived_keys import cache_key
from src.domain.geo_box import GeoBox
from src.domain.gps_track import (
    GpxRefusedError,
    TrackFix,
    apply_track_policy,
    as_utc,
    parse_gpx,
    summarise,
)
from src.domain.list_totals import Total
from src.domain.location_policy import position_within, serves_places, snap_box, snap_polygon
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_metadata import (
    GpxFileResult,
    GpxUpload,
    PhotoAlong,
    Track,
    TrackCard,
    TrackLine,
    TrackPoint,
    Tracks,
    VideoRow,
    Videos,
)
from src.services.curation.image_facts import thumbnail_url
from src.services.curation.list_cursor import (
    cursor_carry,
    decode_cursor,
    decode_cursor_state,
    encode_cursor,
    split_rows,
)
from src.services.library.exclusion_filters import view_filter
from src.services.privacy.cover_redaction import covers_by_key, served


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.schemas.curation.library_metadata import TrackQuery, TracksQuery
    from src.schemas.curation.library_organise import PageQuery
    from src.services.privacy.redact_boxes import PhotoRedaction


COARSEN_PAGE: Final = 20


def _point(fix: TrackFix) -> NewPoint:
    return NewPoint(
        fix.t_utc, fix.lat, fix.lon, fix.alt_m, fix.speed_mps, fix.heading_deg, fix.t_media_s
    )


def _track_row(segment: Sequence[TrackFix], policy: str) -> NewTrack:
    """The row of a segment: span, count, box and line from :func:`summarise`; the file's own columns
    are set by the caller that knows them."""
    summary = summarise(segment)
    return NewTrack(
        source_kind='',
        video_key=None,
        file_name='',
        device=None,
        start_utc=summary.start_utc,
        end_utc=summary.end_utc,
        n_points=summary.n_points,
        bbox=summary.bbox,
        simplified=summary.simplified,
        policy_applied=policy,
    )


def kept_segments(segments: Sequence[Sequence[TrackFix]], policy: str) -> list[list[TrackFix]]:
    """The segments the policy lets the project keep, an emptied one left out."""
    kept = [apply_track_policy(segment, policy) for segment in segments]
    return [segment for segment in kept if segment]


@dataclass(frozen=True)
class FileSegments:
    """What one file read gave: its segments, and the columns every row of the file shares."""

    source_kind: str
    video_key: int | None
    file_name: str
    device: str | None
    segments: Sequence[Sequence[TrackFix]]
    source_sha256: bytes | None = None


async def store_files(
    session: AsyncSession, project_id: uuid.UUID, files: Sequence[FileSegments], policy: str
) -> list[list[int]]:
    """Replace what earlier reads of these files stored by their segments under ``policy``; the keys
    of the rows written for each file. The earlier tracks of the videos go in one statement, and the
    rows and points of every file are written together. A video's earlier tracks are those of its
    ``video_key``; a GPX file's are the segments of the same file name and start (one statement each:
    a GPX scan stores one file)."""
    kept = [kept_segments(f.segments, policy) for f in files]
    embedded = [f.video_key for f in files if f.source_kind == 'video_embedded']
    if None in embedded:
        msg = 'an embedded track belongs to a video'
        raise ValueError(msg)
    await delete_embedded_tracks(session, [k for k in embedded if k is not None])
    trashed: list[dict[dt.datetime, dt.datetime]] = []
    for f, segments in zip(files, kept, strict=True):
        trashed.append(
            {}
            if f.source_kind == 'video_embedded'
            else await delete_file_segments(
                session,
                project_id,
                source_kind=f.source_kind,
                file_name=f.file_name,
                start_utcs=[segment[0].t_utc for segment in segments],
            )
        )
    rows = [
        (
            replace(
                _track_row(segment, policy),
                source_kind=f.source_kind,
                video_key=f.video_key,
                file_name=f.file_name,
                device=f.device,
                trashed_at=was.get(segment[0].t_utc),
                source_sha256=f.source_sha256,
            ),
            [_point(fix) for fix in segment],
        )
        for f, segments, was in zip(files, kept, trashed, strict=True)
        for segment in segments
    ]
    keys = iter(await insert_tracks(session, project_id, rows))
    return [[next(keys) for _ in segments] for segments in kept]


async def store_segments(
    session: AsyncSession,
    project_id: uuid.UUID,
    *,
    source_kind: str,
    video_key: int | None,
    file_name: str,
    device: str | None,
    segments: Sequence[Sequence[TrackFix]],
    policy: str,
    source_sha256: bytes | None = None,
) -> list[int]:
    """:func:`store_files` for one file; the keys of the rows written."""
    file = FileSegments(source_kind, video_key, file_name, device, segments, source_sha256)
    return (await store_files(session, project_id, [file], policy))[0]


async def coarsen_stored_tracks(session: AsyncSession, project_id: uuid.UUID) -> int:
    """Bring every track stored in full within ``store_coarse``: one point per 30 seconds, rounded, no
    altitude, speed or heading; the points are numbered again from 0 and the row's count, span, box and
    line follow, in this transaction. A track the policy leaves with no point is removed. A track
    already coarse is not touched, so a second run changes nothing. Returns the tracks changed."""
    changed = 0
    after: tuple[dt.datetime, int] | None = None
    while page := await tracks_to_coarsen(session, project_id, after, COARSEN_PAGE):
        for track_key, _start in page:
            fixes = [
                TrackFix(p.t_utc, p.lat, p.lon, p.t_media_s, p.alt_m, p.speed_mps, p.heading_deg)
                for p in await points_of(session, track_key)
            ]
            kept = apply_track_policy(fixes, 'store_coarse')
            if not kept:
                await delete_tracks(session, [track_key])
            else:
                await replace_points(
                    session,
                    project_id,
                    track_key,
                    _track_row(kept, 'store_coarse'),
                    [_point(f) for f in kept],
                )
            changed += 1
        after = (page[-1][1], page[-1][0])
    return changed


async def purge_tracks(session: AsyncSession, project_id: uuid.UUID, policy: str) -> int:
    """The tracks of the project within ``policy``: ``drop`` deletes every track, ``store_coarse``
    thins and rounds the ones stored in full, ``store`` changes nothing. Returns the tracks changed."""
    if policy == 'drop':
        return await delete_all_tracks(session, project_id)
    if policy == 'store_coarse':
        return await coarsen_stored_tracks(session, project_id)
    return 0


# --- what the routes serve -------------------------------------------------------------------------

WIRE_SOURCE_KIND: Final[dict[str, str]] = {
    'video_embedded': 'video',
    'gpx_file': 'gpx',
    'gpx_upload': 'gpx',
}
"""``TrackCard.source_kind`` for each ``media_tracks.source_kind``; an unknown table value fails closed."""
POINTS_CURSOR_SORT: Final = 'library_track_points'
GPX_UPLOAD_MAX_FILES: Final = 20


def _iso_z(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).isoformat().removesuffix('+00:00') + 'Z'


def parse_bound(text: str | None, *, end: bool) -> dt.datetime | None:
    """A UTC date or date-time of the ``from`` and ``to`` query as an instant. A date alone is the whole
    day: its first instant for ``from``, its last for ``to``. Raises :class:`ValueError`."""
    if text is None:
        return None
    if len(text) == 10:
        day = dt.datetime.combine(dt.date.fromisoformat(text), dt.time(), tzinfo=dt.UTC)
        return day + dt.timedelta(days=1, microseconds=-1) if end else day
    moment = dt.datetime.fromisoformat(text)
    return as_utc(moment)


TRACK_TITLE: Final[dict[str, str]] = {'gpx': 'GPS track', 'video': 'Track from a video'}
"""The start of ``TrackCard.title`` for each wire source kind: a person is shown this, never a file name."""
SOURCE_LABEL: Final[dict[str, str]] = {'gpx': 'GPX file', 'video': 'Video'}
"""``TrackCard.source_label`` for each wire source kind: what a chip says about where the track came from."""


def track_row_within(row: Mapping[str, Any], policy: str) -> Mapping[str, Any]:
    """A track's box and line as ``policy`` serves them: the purge rewrites the stored rows some time
    after the policy is tightened. Asked only where the policy serves places."""
    if policy == 'store':
        return row
    box = snap_box(
        GeoBox(
            west=row['min_lon'], south=row['min_lat'], east=row['max_lon'], north=row['max_lat']
        ),
        'store_coarse',
    )
    assert box is not None  # only ``drop`` snaps to nothing
    kept = {
        **row,
        'min_lon': box.west,
        'min_lat': box.south,
        'max_lon': box.east,
        'max_lat': box.north,
    }
    if (line := row.get('simplified')) is not None:
        vertices = [(lon, lat) for lon, lat in line['coordinates']]
        rounded = snap_polygon(vertices, 'store_coarse') or []
        kept['simplified'] = {**line, 'coordinates': [list(v) for v in rounded]}
    return kept


def track_card(row: Mapping[str, Any]) -> TrackCard:
    kind = WIRE_SOURCE_KIND[row['source_kind']]
    return TrackCard(
        track_id=str(row['track_id']),
        title=f'{TRACK_TITLE[kind]} of {day_words(row["start_utc"])}',
        source_kind=kind,
        source_label=SOURCE_LABEL[kind],
        device=row['device'],
        file_name=row['file_name'],
        start_utc=_iso_z(row['start_utc']),
        end_utc=_iso_z(row['end_utc']),
        n_points=row['n_points'],
        bbox=[row['min_lon'], row['min_lat'], row['max_lon'], row['max_lat']],
        image_id=None if row['image_id'] is None else to_wire(row['image_id']),
    )


async def list_tracks(session: AsyncSession, project_id: uuid.UUID, query: TracksQuery) -> Tracks:
    """One page of the track cards in range, newest first; the first page counts, later pages carry the
    total in their cursor. Raises :class:`ValueError` for a bad ``from``/``to`` and
    :class:`~src.services.curation.list_cursor.CursorError` for a foreign cursor. A track an exclusion
    rule covers is left out whole (``ViewFilter.tracks``)."""
    time_from = parse_bound(query.time_from, end=False)
    time_to = parse_bound(query.to, end=True)
    state = None if query.cursor is None else decode_cursor_state(query.cursor, TRACK_SORT)
    carried = (
        None if query.cursor is None else cursor_carry(query.cursor, sort_id=TRACK_SORT.sort_id)
    )
    async with project_tx(session, project_id):
        policy = await settings_repo.location_policy_in(session, project_id)
        if not serves_places(policy):
            return Tracks(
                tracks=[], next_cursor=None, total=0, total_capped=False, total_unknown=False
            )
        view = await view_filter(session, project_id)
        total = (
            Total(carried['total'], carried['total_capped'], carried['total_unknown'])
            if carried
            else await track_total(
                session, project_id, time_from, time_to, view.tracks, view.params
            )
        )
        rows = await tracks_page(
            session,
            project_id,
            time_from=time_from,
            time_to=time_to,
            after=None if state is None else state.after,
            limit=query.limit + 1,
            view=view.tracks,
            view_params=view.params,
        )
    kept, next_cursor = split_rows(rows, TRACK_SORT, query.limit, total.as_wire())
    return Tracks(
        tracks=[track_card(track_row_within(r, policy)) for r in kept],
        next_cursor=next_cursor,
        total=total.n,
        total_capped=total.capped,
        total_unknown=total.unknown,
    )


async def track_detail(
    session: AsyncSession, project_id: uuid.UUID, track_id: uuid.UUID, query: TrackQuery
) -> Track | None:
    """The card, line, one page of points and the photos along a track, or ``None`` for a track that is
    not this project's. Two statements for the points and the photos; the card, the line and the
    video's id come with the first. A track an exclusion rule covers is ``None`` too, and every track
    under the location policy ``drop``. Nothing is served finer than the policy, whatever is stored."""
    after_seq = (
        -1
        if query.points_cursor is None
        else int(decode_cursor(query.points_cursor, sort_id=POINTS_CURSOR_SORT)[0])
    )
    async with project_tx(session, project_id):
        policy = await settings_repo.location_policy_in(session, project_id)
        if not serves_places(policy):
            return None
        view = await view_filter(session, project_id)
        stored = await track_by_id(session, project_id, track_id, view.tracks, view.params)
        if stored is None:
            return None
        row = track_row_within(stored, policy)
        points = await points_page(
            session, row['track_key'], after_seq=after_seq, limit=query.limit + 1
        )
        along = await photos_along(
            session,
            project_id,
            box=(row['min_lon'], row['min_lat'], row['max_lon'], row['max_lat']),
            start_utc=row['start_utc'],
            end_utc=row['end_utc'],
            view=view.where,
            view_params=view.params,
        )
        redactions = await covers_by_key(session, project_id, [r['photo_key'] for r in along])
    page = points[: query.limit]
    more = len(points) > query.limit
    prefix = project_api_base()
    shown = apply_track_policy(
        [
            TrackFix(
                p['t_utc'],
                p['lat'],
                p['lon'],
                alt_m=p['alt_m'],
                speed_mps=p['speed_mps'],
            )
            for p in page
        ],
        policy,
    )
    return Track(
        **track_card(row).model_dump(),
        line=TrackLine(**row['simplified']),
        points=[
            TrackPoint(
                t_utc=_iso_z(f.t_utc),
                lat=f.lat,
                lon=f.lon,
                alt_m=f.alt_m,
                speed_mps=f.speed_mps,
            )
            for f in shown
        ],
        next_points_cursor=(
            encode_cursor(POINTS_CURSOR_SORT, [page[-1]['seq']]) if more and page else None
        ),
        photos_along=[
            _photo_along({**r, 'lat': at[0], 'lon': at[1]}, prefix, redactions[r['photo_key']])
            for r in along
            if (at := position_within(r['lat'], r['lon'], policy)) is not None
        ],
    )


def _photo_along(row: Mapping[str, Any], prefix: str, redaction: PhotoRedaction) -> PhotoAlong:
    image_id = to_wire(row['image_id'])
    return PhotoAlong(
        image_id=image_id,
        thumbnail_url=thumbnail_url(
            prefix, image_id, cache_key(row['content_sha256'], row['imohash'])
        ),
        taken_utc=_iso_z(as_utc(row['taken_utc'])),
        lat=row['lat'],
        lon=row['lon'],
        **served(redaction),
    )


async def list_videos(session: AsyncSession, project_id: uuid.UUID, query: PageQuery) -> Videos:
    """One page of the videos, newest scan first; the first page counts, later pages carry the total."""
    state = None if query.cursor is None else decode_cursor_state(query.cursor, VIDEO_SORT)
    carried = (
        None if query.cursor is None else cursor_carry(query.cursor, sort_id=VIDEO_SORT.sort_id)
    )
    async with project_tx(session, project_id):
        view = await view_filter(session, project_id)
        total = (
            Total(carried['total'], carried['total_capped'], carried['total_unknown'])
            if carried
            else await video_total(session, project_id, view.on('v.photo_key'), view.params)
        )
        rows = await videos_page(
            session,
            project_id,
            after=None if state is None else state.after,
            limit=query.limit + 1,
            view=view.on('v.photo_key'),
            view_params=view.params,
        )
    kept, next_cursor = split_rows(rows, VIDEO_SORT, query.limit, total.as_wire())
    return Videos(
        videos=[
            VideoRow(
                image_id=to_wire(r['image_id']),
                file_name=PurePosixPath(r['path']).name,
                taken_local=r['taken_local'],
                duration_s=r['duration_s'],
                codec=r['codec'],
                has_track=r['has_track'],
            )
            for r in kept
        ],
        next_cursor=next_cursor,
        total=total.n,
        total_capped=total.capped,
        total_unknown=total.unknown,
    )


async def upload_gpx(
    session: AsyncSession,
    project_id: uuid.UUID,
    files: Sequence[tuple[str, bytes]],
) -> GpxUpload:
    """Parse the uploaded GPX files off the event loop and store the segments of those that read (``gpx_upload``,
    under the location policy read in that transaction), in one transaction. The files themselves are not kept. A file that is not a GPX
    file, is over :data:`~src.core.upload_limits.GPX_MAX_BYTES` or has a DTD is refused by name in its
    own entry of ``files`` and stops no other file."""
    results: dict[int, GpxFileResult] = {}
    parsed: list[tuple[int, str, str | None, list[tuple[TrackFix, ...]]]] = []
    for index, (name, data) in enumerate(files):
        try:
            creator, segments = await asyncio.to_thread(parse_gpx, data, max_bytes=GPX_MAX_BYTES)
        except GpxRefusedError as exc:
            results[index] = GpxFileResult(
                file_name=name,
                accepted=False,
                track_ids=[],
                code=exc.code,
                sentence=str(exc),
            )
        else:
            parsed.append((index, name, creator, segments))
    keys: list[int] = []
    keys_of: dict[int, list[int]] = {}
    async with project_tx(session, project_id):
        policy = await settings_repo.location_policy_for_write(session, project_id)
        # an upload is an explicit re-add: a GPX file erased from a source folder may come back
        await clear_tombstones(
            session, project_id, [hashlib.sha256(files[i][1]).digest() for i, *_ in parsed]
        )
        for index, name, creator, segments in parsed:
            keys_of[index] = await store_segments(
                session,
                project_id,
                source_kind='gpx_upload',
                video_key=None,
                file_name=name,
                device=creator,
                segments=segments,
                policy=policy,
            )
            keys += keys_of[index]
        cards = await cards_by_keys(session, project_id, keys)
    track_id_of = {r['track_key']: str(r['track_id']) for r in cards}
    for index, name, _creator, _segments in parsed:
        results[index] = GpxFileResult(
            file_name=name,
            accepted=True,
            track_ids=[track_id_of[k] for k in keys_of[index] if k in track_id_of],
            code=None,
            sentence=None,
        )
    return GpxUpload(
        tracks=[track_card(r) for r in cards],
        files=[results[i] for i in range(len(files))],
        next_cursor=None,
        total=len(cards),
        total_capped=False,
        total_unknown=False,
    )
