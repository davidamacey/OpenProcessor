"""The library of the video plan tests (lane L-V1, chapter 4): G0a's library (2,000 videos, each a photo of the library, 500 tracks of which
100 are embedded in a video, 200,000 points, a neighbour project that holds more of every table) and the
rows each video read is aimed at, found in the data and not made up."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from _library_seed import seed_library


if TYPE_CHECKING:
    import datetime as dt


@dataclass(frozen=True)
class VideoWorld:
    """The rows the video reads are planned against."""

    project: uuid.UUID
    # a video with an embedded track
    embedded_video_key: int
    embedded_video_id: uuid.UUID
    embedded_track_keys: list[int]
    # a video with no embedded track inside a GPX track's time
    covered_video_key: int
    covered_video_id: uuid.UUID
    covered_start: dt.datetime
    covered_end: dt.datetime
    covered_track_key: int
    # a video no track covers
    lonely_video_id: uuid.UUID
    lonely_start: dt.datetime
    lonely_end: dt.datetime
    # a GPX track with videos along it
    along_track_key: int
    along_start: dt.datetime
    along_end: dt.datetime


def seed_video_library(conn: Any) -> VideoWorld:
    """:func:`seed_library`, then the video, track and video-along-a-track rows to aim the reads at."""
    project = seed_library(conn)
    embedded = conn.execute(
        'SELECT v.video_key, ph.image_id FROM media_tracks t JOIN library_videos v '
        'ON v.video_key = t.video_key JOIN photos ph ON ph.photo_key = v.photo_key '
        'WHERE t.project_id = %s ORDER BY t.track_key LIMIT 1',
        (project,),
    ).fetchone()
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT track_key FROM media_tracks WHERE video_key = %s ORDER BY track_key',
            (embedded[0],),
        )
    ]
    covered = conn.execute(
        'SELECT v.video_key, ph.image_id, v.start_utc, v.end_utc, t.track_key '
        'FROM library_videos v JOIN photos ph ON ph.photo_key = v.photo_key JOIN media_tracks t ON t.project_id = v.project_id '
        "AND t.source_kind = 'gpx_file' AND v.start_utc BETWEEN t.start_utc AND t.end_utc "
        'WHERE v.project_id = %s AND NOT EXISTS (SELECT 1 FROM media_tracks e WHERE e.video_key = v.video_key) '
        'ORDER BY v.video_key LIMIT 1',
        (project,),
    ).fetchone()
    lonely = conn.execute(
        'SELECT ph.image_id, v.start_utc, v.end_utc FROM library_videos v '
        'JOIN photos ph ON ph.photo_key = v.photo_key WHERE v.project_id = %s '
        'AND v.start_utc IS NOT NULL AND v.start_utc > TIMESTAMPTZ %s ORDER BY v.video_key LIMIT 1',
        (project, '2023-01-01'),
    ).fetchone()
    along = conn.execute(
        'SELECT track_key, start_utc, end_utc FROM media_tracks WHERE track_key = %s',
        (covered[4],),
    ).fetchone()
    assert embedded
    assert covered
    assert lonely
    assert along
    return VideoWorld(project, embedded[0], embedded[1], keys, *covered, *lonely, *along)
