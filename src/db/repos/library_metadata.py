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
from sqlalchemy.dialects.postgresql import TIMESTAMP

from src.db.repos.photo_locks import lock_photos


if TYPE_CHECKING:
    from collections.abc import Iterable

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
    """SELECT track_id FROM media_tracks
WHERE project_id = :p AND start_utc <= :t AND source_kind = 'gpx' AND end_utc >= :t
ORDER BY start_utc DESC, track_key DESC LIMIT 1"""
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
