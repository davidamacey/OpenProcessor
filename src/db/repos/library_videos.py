"""The stream facts of the videos a library holds (``library_videos``) and their embedded tracks.

Every function takes a session inside ``project_tx`` and never commits. A video is a ``photos`` row
(``media_kind = 'video'``, written by :mod:`src.services.library.video.register`) and its facts are one
row here by ``photo_key`` (``uq_library_videos_photo``) and by ``(project_id, content_key)``
(``uq_library_videos_content_key``); the scan uses the video's storage key as its ``content_key``. The
reads of the scan are by set: the rows of a chunk of files in one statement.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import ARRAY, BigInteger, bindparam, delete, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db.models.library import LibraryVideo, MediaTrack
from src.db.params import chunked_rows
from src.db.repos.upserts import any_of
from src.domain.location_policy import COARSE_DECIMALS, serves_places, serves_towns


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class KnownVideo:
    """What the scan needs to tell an unchanged file from a changed one."""

    video_key: int
    photo_key: int
    size_bytes: int
    scanned_at: dt.datetime
    tracks_reader: str | None
    """The ``tracks`` reader that stored its track; ``None`` for a video stored before readers had a version."""


@dataclass(frozen=True)
class NewVideo:
    """One video as a scan reads it; ``content_key`` and ``path`` are the file's storage key."""

    content_key: str
    path: str
    size_bytes: int
    duration_s: float | None
    codec: str | None
    width: int | None
    height: int | None
    capture: dict[str, Any] | None
    has_track: bool
    start_utc: dt.datetime | None
    end_utc: dt.datetime | None
    container: str | None
    codec_string: str | None
    audio_codec: str | None
    bit_depth: int | None
    transfer: str | None
    frame_rate: float | None
    rotation_deg: int | None
    start_offset_s: float | None
    tracks_reader: str


_REPLACED = (
    'path', 'size_bytes', 'duration_s', 'codec', 'width', 'height', 'capture', 'has_track',
    'start_utc', 'end_utc', 'container', 'codec_string', 'audio_codec', 'bit_depth', 'transfer',
    'frame_rate', 'rotation_deg', 'start_offset_s', 'tracks_reader',
)  # fmt: skip


async def known_videos(
    session: AsyncSession, project_id: uuid.UUID, content_keys: Sequence[str]
) -> dict[str, KnownVideo]:
    """The rows of these files by ``uq_library_videos_content_key``, keyed by ``content_key``."""
    if not content_keys:
        return {}
    rows = await session.execute(
        select(
            LibraryVideo.content_key,
            LibraryVideo.video_key,
            LibraryVideo.photo_key,
            LibraryVideo.size_bytes,
            LibraryVideo.scanned_at,
            LibraryVideo.tracks_reader,
        ).where(
            LibraryVideo.project_id == project_id, any_of(LibraryVideo.content_key, content_keys)
        )
    )
    return {
        r.content_key: KnownVideo(
            r.video_key, r.photo_key, r.size_bytes, r.scanned_at, r.tracks_reader
        )
        for r in rows
    }


async def upsert_videos(
    session: AsyncSession, project_id: uuid.UUID, videos: Sequence[tuple[int, NewVideo]]
) -> dict[str, int]:
    """Store the facts of the videos by ``(photo_key, facts)``, or replace what a changed file's earlier
    scan stored (the row of the same ``content_key`` keeps its photo); ``{content_key: video_key}``. One
    multi-row statement per parameter-limit's worth of videos (``ON CONFLICT DO UPDATE`` cannot touch a row
    twice, so a ``content_key`` named twice keeps its last video).

    ``source_state`` goes back to ``present`` and ``scanned_at`` to now: the files were just read."""
    last = {video.content_key: (photo_key, video) for photo_key, video in videos}
    wanted = list(last.values())
    keys: dict[str, int] = {}
    rows = [
        {'project_id': project_id, 'photo_key': photo_key, **v.__dict__} for photo_key, v in wanted
    ]
    for chunk in chunked_rows(rows):
        # upsert kept as written: scanned_at moves to now and source_state back to present on every write
        insert = pg_insert(LibraryVideo).values(chunk)
        statement = insert.on_conflict_do_update(
            constraint='uq_library_videos_content_key',
            set_={
                **{name: insert.excluded[name] for name in _REPLACED},
                'source_state': 'present',
                'scanned_at': dt.datetime.now(dt.UTC),
            },
        ).returning(LibraryVideo.content_key, LibraryVideo.video_key)
        keys.update({r.content_key: int(r.video_key) for r in await session.execute(statement)})
    return keys


async def set_storyboard(
    session: AsyncSession, project_id: uuid.UUID, video_key: int, stored: dict[str, Any] | None
) -> None:
    """Record the grid and the sheet keys the storyboard job wrote (the primary key ``video_key``); ``None``
    forgets a storyboard made for another grid before it is written again."""
    await session.execute(
        update(LibraryVideo)
        .where(LibraryVideo.video_key == video_key, LibraryVideo.project_id == project_id)
        .values(storyboard=stored)
    )


_HELD_POSITION = "WHERE photo_key = ANY(:keys) AND jsonb_typeof(capture -> 'location') = 'object'"
_KEYS = bindparam('keys', type_=ARRAY(BigInteger()))
_DROP_CAPTURE_POSITIONS = text(
    "UPDATE library_videos SET capture = jsonb_set(capture, '{location}', 'null'::jsonb) "  # nosec B608  constant fragments; keys are bound
    + _HELD_POSITION
).bindparams(_KEYS)
_LAT, _LON = (
    f"round((capture -> 'location' ->> '{axis}')::numeric, :decimals)"
    for axis in ('latitude', 'longitude')
)
# (0, 0) is no location, as ``coarse_location`` rules
_ROUND_CAPTURE_POSITIONS = text(
    "UPDATE library_videos SET capture = jsonb_set(capture, '{location}', "  # nosec B608  constant fragments; keys and decimals are bound
    f"CASE WHEN {_LAT} = 0 AND {_LON} = 0 THEN 'null'::jsonb "
    f"ELSE jsonb_build_object('latitude', {_LAT}, 'longitude', {_LON}, 'precision', 'coarse') END) "
    + _HELD_POSITION
    + " AND capture -> 'location' ->> 'precision' IS DISTINCT FROM 'coarse'"
).bindparams(_KEYS)


async def limit_captures(session: AsyncSession, photo_keys: Sequence[int], policy: str) -> None:
    """The position in the capture each of the videos among ``photo_keys`` keeps, as ``policy`` allows (the
    location purge; by ``uq_library_videos_photo``): none under ``drop``, rounded and nothing finer under
    ``store_coarse``, untouched under ``store``."""
    if serves_towns(policy) or not photo_keys:
        return
    params: dict[str, Any] = {'keys': sorted(set(photo_keys))}
    if serves_places(policy):
        await session.execute(_ROUND_CAPTURE_POSITIONS, {**params, 'decimals': COARSE_DECIMALS})
    else:
        await session.execute(_DROP_CAPTURE_POSITIONS, params)


async def delete_embedded_tracks(session: AsyncSession, video_keys: Sequence[int]) -> None:
    """The embedded tracks of these videos, one statement (their points go with them, ``ON DELETE
    CASCADE``): a re-scan writes the files' tracks again."""
    if video_keys:
        await session.execute(
            delete(MediaTrack).where(any_of(MediaTrack.video_key, sorted(set(video_keys))))
        )
