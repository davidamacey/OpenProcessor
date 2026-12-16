"""Plans of the statements the video routes of a library run (pending the wave run: needs PostgreSQL 18 and the
library of ``_library_seed``: 2,000 videos, 500 tracks of which 100 embedded, 200,000 points, a neighbour).

Each statement is captured from the repository function that runs it (so this test reads the SQL the product
sends, not a copy), then planned as the application role under row-level security with the planner at its
defaults: the plan must name the index of the statement and hold no sequential scan of a large table. The covering read is also run with
``EXPLAIN (ANALYZE)``, with and without a covering track, and the rows it examined are asserted to stay
within a week of tracks (the lookback of ``GPX_TRACK_LOOKBACK_S``).
"""

from __future__ import annotations

import datetime as dt
import uuid

import _library_seed as library_seed
import _library_video_seed as seed
import pytest
from _site_plan import capturing, check, check_captured, connect, undone_session
from fixtures.seed_cache import seed_handle

from src.db.repos import library_video_reads as reads
from src.domain.video_track_time import gpx_point_range


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'media_tracks', 'media_track_points', 'library_videos'}
# a week of 6-hour tracks is 28 tracks; the covering read may examine a few more at its edges
COVERING_EXAMINED_MAX = 60


PG_SEED = library_seed.LIBRARY_SEED


@pytest.fixture(scope='module')
def world(pg):
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with connect(pg) as conn:
        yield conn, seed.video_world(conn, project)


async def test_every_statement_names_its_index_and_scans_no_large_table(world) -> None:
    conn, w = world
    covered_low, covered_high = gpx_point_range(w.covered_start, w.covered_end)
    photo_key = conn.execute(
        'SELECT photo_key FROM library_videos WHERE video_key = %s', (w.embedded_video_key,)
    ).fetchone()[0]
    with capturing() as capture:
        async with undone_session(w.project) as session:
            steps = [
                (
                    'video by image id',
                    'uq_photos_image_id',
                    reads.video_by_image_id(session, w.project, w.embedded_video_id),
                ),
                (
                    'stream facts of the clips of a render',
                    'uq_library_videos_photo',
                    reads.facts_by_photo_keys(session, w.project, [photo_key]),
                ),
                (
                    'storyboards of the videos of a page of moments',
                    'uq_library_videos_photo',
                    reads.storyboards_by_photo_keys(session, w.project, [photo_key]),
                ),
                (
                    'embedded tracks',
                    'ix_media_tracks_video',
                    reads.embedded_tracks(session, w.project, w.embedded_video_key),
                ),
                (
                    'covering tracks',
                    'ix_media_tracks_start',
                    reads.covering_tracks(
                        session, w.project, start=w.covered_start, end=w.covered_end
                    ),
                ),
                (
                    'covering tracks, none covers',
                    'ix_media_tracks_start',
                    reads.covering_tracks(
                        session, w.project, start=w.lonely_start, end=w.lonely_end
                    ),
                ),
                (
                    'points of an embedded track',
                    'ix_media_track_points_time|pk_media_track_points',
                    reads.track_points(
                        session,
                        track_keys=w.embedded_track_keys,
                        last_seqs=[399] * len(w.embedded_track_keys),
                        stride=2,
                        time_from=dt.datetime(2000, 1, 1, tzinfo=dt.UTC),
                        time_to=dt.datetime(2100, 1, 1, tzinfo=dt.UTC),
                    ),
                ),
                (
                    'points of a covering track',
                    'ix_media_track_points_time|pk_media_track_points',
                    reads.track_points(
                        session,
                        track_keys=[w.covered_track_key],
                        last_seqs=[399],
                        stride=1,
                        time_from=covered_low,
                        time_to=covered_high,
                    ),
                ),
                (
                    'videos along a track',
                    'ix_library_videos_time',
                    reads.videos_along(
                        session,
                        w.project,
                        track_start=w.along_start,
                        track_end=w.along_end,
                        after=None,
                        limit=101,
                    ),
                ),
                (
                    'videos along a track, next page',
                    'ix_library_videos_time',
                    reads.videos_along(
                        session,
                        w.project,
                        track_start=w.along_start,
                        track_end=w.along_end,
                        after=[w.along_start.isoformat(), 0],
                        limit=101,
                    ),
                ),
                (
                    'videos along a track, count',
                    'ix_library_videos_time',
                    reads.videos_along_total(
                        session, w.project, track_start=w.along_start, track_end=w.along_end
                    ),
                ),
            ]
            for name, index, call in steps:
                await capture.read(name, index, call)

    check_captured(conn, capture, project=w.project, large=LARGE)
    for name in ('covering tracks', 'covering tracks, none covers'):
        check(
            conn,
            capture.steps[name],
            w.project,
            indexes=('ix_media_tracks_start',),
            bounded={'media_tracks': COVERING_EXAMINED_MAX},
        )
