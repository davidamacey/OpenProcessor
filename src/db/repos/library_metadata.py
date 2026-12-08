"""The reads behind a library photo's metadata page and its edits.

Every function takes a session inside ``project_tx`` and never commits. The set reads take keys
(``= ANY``), never one statement per photo; the one-photo reads are by the photo's key, which a route
turned from its wire id once.
"""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, text
from sqlalchemy.dialects.postgresql import TIMESTAMP, UUID as PG_UUID

from src.db.repos.photo_locks import lock_photos


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

_KEYS = ARRAY(BigInteger())

# photo_state primary key
_EFFECTIVE = text(
    'SELECT photo_key, taken_local, taken_utc FROM photo_state WHERE photo_key = ANY(:keys)'
).bindparams(bindparam('keys', type_=_KEYS))
# photos primary key, then photo_capture, photo_state and analysers on their keys
_DETAIL = text(
    """SELECT p.photo_key, pc.exif_status, a.name || '@' || a.version AS parser,
       pc.taken_local, pc.taken_utc, pc.offset_minutes, pc.time_source, pc.offset_source,
       pc.time_precision, pc.camera_make, pc.camera_model, pc.lens_model, pc.focal_length_mm,
       pc.focal_length_35mm, pc.orientation, pc.has_location, pc.lat, pc.lon, pc.altitude_m,
       pc.location_accuracy_m, pc.heading_deg, pc.location_precision, pc.gps_speed_mps, pc.gps_direction_ref, pc.gps_datum,
       pc.camera_serial, pc.software, pc.title, pc.caption, pc.keywords_read,
       ps.taken_local AS e_taken_local, ps.taken_utc AS e_taken_utc, ps.time_source AS e_time_source,
       ps.lat AS e_lat, ps.lon AS e_lon, ps.location_source AS e_location_source,
       ps.title AS e_title, ps.caption AS e_caption
FROM photos p
LEFT JOIN photo_capture pc ON pc.photo_key = p.photo_key
LEFT JOIN analysers a ON a.analyser_id = pc.analyser_id
LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.photo_key = :key"""
)
# photos and photo_state primary keys: what a dry run shows as "before"
_SAMPLE_STATES = text(
    """SELECT p.photo_key, p.image_id, ps.taken_local, ps.taken_utc, ps.lat, ps.lon,
       ps.title, ps.caption
FROM photos p LEFT JOIN photo_state ps ON ps.photo_key = p.photo_key
WHERE p.photo_key = ANY(:keys)"""
).bindparams(bindparam('keys', type_=_KEYS))
# uq_media_tracks_track_id
_TRACK_SPAN = text(
    'SELECT t.track_key, t.start_utc, t.end_utc FROM media_tracks t '
    'LEFT JOIN library_videos v ON v.video_key = t.video_key '
    'LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key '
    'WHERE t.project_id = :p AND t.track_id = :track AND t.trashed_at IS NULL AND vs.trashed_at IS NULL'
).bindparams(bindparam('track', type_=PG_UUID(as_uuid=True)))
# ix_photo_state_taken (the local time within a day of the span), then the exact test on the UTC time
_UNLOCATED_IN_SPAN = text(
    """SELECT photo_key FROM photo_state
WHERE project_id = :p AND taken_local >= :lo_local AND taken_local <= :hi_local
  AND lat IS NULL AND taken_utc IS NOT NULL
  AND (taken_utc + :offset * interval '1 minute') AT TIME ZONE 'UTC' BETWEEN :lo AND :hi
ORDER BY photo_key"""
).bindparams(
    bindparam('lo', type_=TIMESTAMP(timezone=True)),
    bindparam('hi', type_=TIMESTAMP(timezone=True)),
)
# the fixes before and after each photo's camera time: ix_media_track_points_time (track_key, t_utc)
# probed twice per photo by LATERAL; photos with a position or no UTC time are not read
_FIXES_AROUND = text(
    """SELECT s.photo_key, w.t,
       b.t_utc AS b_t, b.lat AS b_lat, b.lon AS b_lon, b.alt_m AS b_alt,
       a.t_utc AS a_t, a.lat AS a_lat, a.lon AS a_lon, a.alt_m AS a_alt
FROM photo_state s
CROSS JOIN LATERAL (
    SELECT (s.taken_utc + :offset * interval '1 minute') AT TIME ZONE 'UTC' AS t) w
LEFT JOIN LATERAL (
    SELECT t_utc, lat, lon, alt_m FROM media_track_points
    WHERE track_key = :track AND t_utc <= w.t ORDER BY t_utc DESC LIMIT 1) b ON true
LEFT JOIN LATERAL (
    SELECT t_utc, lat, lon, alt_m FROM media_track_points
    WHERE track_key = :track AND t_utc >= w.t ORDER BY t_utc LIMIT 1) a ON true
WHERE s.photo_key = ANY(:keys) AND s.lat IS NULL AND s.taken_utc IS NOT NULL"""
).bindparams(bindparam('keys', type_=_KEYS))
# ix_membership_state_subject, then entity_state on its primary key
_KEYWORD_PATHS = text(
    """SELECT ms.subject_key, es.path
FROM membership_state ms
JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'keyword'
WHERE ms.project_id = :p AND ms.subject_kind = 'photo' AND ms.subject_key = ANY(:keys)
ORDER BY ms.subject_key, es.path"""
).bindparams(bindparam('keys', type_=_KEYS))
# ix_membership_state_subject, then entities/entity_state on their primary keys
_PHOTO_KEYWORDS = text(
    """SELECT e.entity_id, es.path, ms.source
FROM membership_state ms
JOIN entity_state es ON es.entity_key = ms.entity_key AND es.kind = 'keyword'
JOIN entities e ON e.entity_key = ms.entity_key
WHERE ms.project_id = :p AND ms.subject_kind = 'photo' AND ms.subject_key = :key
ORDER BY es.path"""
)
# ix_media_tracks_start: the newest track that started at or before the time, when it still covers it
_COVERING_TRACK = text(
    """SELECT t.track_id FROM media_tracks t LEFT JOIN library_videos v ON v.video_key = t.video_key
LEFT JOIN photo_state vs ON vs.photo_key = v.photo_key
WHERE t.project_id = :p AND t.start_utc <= :t AND t.source_kind IN ('gpx_file', 'gpx_upload') AND t.end_utc >= :t
  AND t.trashed_at IS NULL AND vs.trashed_at IS NULL
ORDER BY t.start_utc DESC, t.track_key DESC LIMIT 1"""
).bindparams(bindparam('t', type_=TIMESTAMP(timezone=True)))


@dataclass(frozen=True)
class EffectiveTime:
    """A photo's served time: what ``photo_state`` holds after the file and the corrections."""

    taken_local: dt.datetime | None
    taken_utc: dt.datetime | None

    @property
    def offset_minutes(self) -> int | None:
        """The UTC offset the two times imply; ``None`` while the photo's offset is unknown."""
        if self.taken_local is None or self.taken_utc is None:
            return None
        return round((self.taken_local - self.taken_utc).total_seconds() / 60)


async def locked_effective_times(
    session: AsyncSession, photo_keys: Iterable[int]
) -> dict[int, EffectiveTime]:
    """The served time of each photo that has a ``photo_state`` row, read after the photos are
    locked (rank 5): a relative edit built from this read cannot lose a concurrent edit of the same
    photo, which a read before the act's own lock could. One lock statement and one read for the
    set; the act's lock on the same photos is then free."""
    wanted = await lock_photos(session, photo_keys)
    if not wanted:
        return {}
    rows = await session.execute(_EFFECTIVE, {'keys': wanted})
    return {r.photo_key: EffectiveTime(r.taken_local, r.taken_utc) for r in rows}


async def sample_states(
    session: AsyncSession, photo_keys: Iterable[int]
) -> dict[int, dict[str, Any]]:
    """The wire id and served time, position, title and caption of each photo, in two reads of the
    set (a bounded sample: a dry run's)."""
    keys = sorted(set(photo_keys))
    rows = await session.execute(_SAMPLE_STATES, {'keys': keys})
    return {r.photo_key: dict(r._mapping) for r in rows}


async def keyword_paths(
    session: AsyncSession, project: uuid.UUID, photo_keys: Iterable[int]
) -> dict[int, list[str]]:
    """The keyword paths of each photo that has any, in one statement."""
    found: dict[int, list[str]] = {}
    rows = await session.execute(_KEYWORD_PATHS, {'p': project, 'keys': sorted(set(photo_keys))})
    for r in rows:
        found.setdefault(r.subject_key, []).append(r.path)
    return found


async def media_detail(session: AsyncSession, photo_key: int) -> dict[str, Any] | None:
    """The file's capture row beside the folded ``photo_state`` of one photo; ``None`` when the
    photo is not there. Columns of a photo with no capture row are null."""
    row = (await session.execute(_DETAIL, {'key': photo_key})).mappings().first()
    return None if row is None else dict(row)


@dataclass(frozen=True)
class PhotoKeyword:
    keyword_id: str
    path: str
    source: str
    """``human`` or ``machine``, as ``membership_state`` holds it."""


async def photo_keywords(
    session: AsyncSession, project: uuid.UUID, photo_key: int
) -> list[PhotoKeyword]:
    rows = await session.execute(_PHOTO_KEYWORDS, {'p': project, 'key': photo_key})
    return [PhotoKeyword(str(r.entity_id), r.path, r.source) for r in rows]


async def covering_track_id(
    session: AsyncSession, project: uuid.UUID, taken_utc: dt.datetime
) -> str | None:
    """The wire id of the GPX track whose span holds ``taken_utc`` (naive UTC), newest first."""
    moment = taken_utc.replace(tzinfo=dt.UTC)
    found = (
        await session.execute(_COVERING_TRACK, {'p': project, 't': moment})
    ).scalar_one_or_none()
    return None if found is None else str(found)


@dataclass(frozen=True)
class TrackSpan:
    track_key: int
    start_utc: dt.datetime
    end_utc: dt.datetime


async def track_span(
    session: AsyncSession, project: uuid.UUID, track_id: uuid.UUID
) -> TrackSpan | None:
    """The key and UTC span of a track by its id; ``None`` when the project has no such track."""
    row = (await session.execute(_TRACK_SPAN, {'p': project, 'track': track_id})).first()
    return None if row is None else TrackSpan(row.track_key, row.start_utc, row.end_utc)


async def unlocated_in_span(
    session: AsyncSession,
    project: uuid.UUID,
    lo: dt.datetime,
    hi: dt.datetime,
    offset_minutes: int,
) -> list[int]:
    """Ascending keys of the photos with no position whose camera time (UTC plus the offset) is in
    ``[lo, hi]``. The local-time range ``[lo, hi]`` widened by a day is what the index reads."""
    wide = dt.timedelta(hours=26) + dt.timedelta(minutes=abs(offset_minutes))
    rows = await session.execute(
        _UNLOCATED_IN_SPAN,
        {
            'p': project,
            'lo': lo,
            'hi': hi,
            'lo_local': (lo - wide).replace(tzinfo=None),
            'hi_local': (hi + wide).replace(tzinfo=None),
            'offset': offset_minutes,
        },
    )
    return [r.photo_key for r in rows]


async def fixes_around(
    session: AsyncSession, track_key: int, offset_minutes: int, photo_keys: Iterable[int]
) -> dict[int, Mapping[str, Any]]:
    """For each photo of the set that has no position and a UTC time: its camera time and the fixes
    of the track just before and after it (``b_*``, ``a_*``; null when the track has none). One
    statement for the whole set, however many photos."""
    rows = await session.execute(
        _FIXES_AROUND,
        {'track': track_key, 'offset': offset_minutes, 'keys': sorted(set(photo_keys))},
    )
    return {r.photo_key: dict(r._mapping) for r in rows}
