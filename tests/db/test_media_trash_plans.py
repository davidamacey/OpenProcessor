"""Plans of the statements the trash of GPS tracks runs, and the count of trashed videos an empty reads
(lane L-V4; lane L-VI1b: a video is a photo, so only its count is here; pending the wave run: needs
PostgreSQL 18 and the library of ``_library_media_trash_seed``: 100,000 videos and 10,000 tracks of 100
points, 2 percent in the trash, beside a neighbour of the same size).

Each statement is captured from the repository function that runs it (so this test reads the SQL the
product sends, not a copy), then planned as the application role under row-level security with the planner at its defaults: the plan
must name the index of the statement and hold no sequential scan of a large table.
"""

from __future__ import annotations

import datetime as dt

import _library_media_trash_seed as seed
import psycopg
import pytest
from _site_plan import capturing, check_captured, undone_session

from src.db.repos import (
    library_media_trash as repo,
    library_metadata,
    library_track_reads,
    library_video_reads,
)


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photo_state', 'library_videos', 'media_tracks', 'media_track_points'}
PHOTO_TRASH_INDEX, TRACK_INDEX = 'ix_photo_state_trashed', 'ix_media_tracks_trashed'
VIDEOS_OF_A_CHUNK = 'videos of a chunk'
VIDEO_POINTS_OF_A_CHUNK = 'videos of a chunk, the points of their embedded tracks'


@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project, _neighbour = seed.seed_plan_library(conn)
        video = conn.execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %s '
            "AND media_kind = 'video' AND trashed_at IS NOT NULL ORDER BY photo_key LIMIT 1",
            (project,),
        ).fetchone()
        track = conn.execute(
            'SELECT track_key, track_id, start_utc FROM media_tracks WHERE project_id = %s '
            'AND video_key IS NULL ORDER BY track_key LIMIT 1',
            (project,),
        ).fetchone()
        assert video
        assert track
        yield conn, project, video, track


async def test_every_statement_names_its_index_and_scans_no_large_table(world) -> None:
    conn, project, video, track = world
    watermark = dt.datetime.now(dt.UTC)
    after = (watermark, 1 << 40)
    with capturing() as capture:
        async with undone_session(project) as session:
            reads = [
                ('track list', TRACK_INDEX, repo.trash_page(session, project, after=None, limit=101)),
                ('track list, next page', TRACK_INDEX, repo.trash_page(session, project, after=after, limit=101)),
                ('track count', TRACK_INDEX, repo.trash_total(session, project)),
                ('empty counts', [PHOTO_TRASH_INDEX, TRACK_INDEX], repo.media_counts(session, project, watermark)),
                ('expiry probe', TRACK_INDEX, repo.has_expired_media(session, project, watermark)),
                ('track chunk page', TRACK_INDEX, repo.chunk_page(session, project, watermark, 1000)),
                ('lock tracks', 'pk_media_tracks', repo.lock_tracks_for_erase(session, project, [track[0]], watermark)),
                ('trash tracks', 'uq_media_tracks_track_id', repo.set_trashed(session, project, [track[1]], trash=True)),
                ('restore tracks', 'uq_media_tracks_track_id', repo.set_trashed(session, project, [track[1]], trash=False)),
                ('embedded probe', 'uq_media_tracks_track_id', repo.embedded_track_ids(session, project, [track[1]])),
                (VIDEOS_OF_A_CHUNK, 'pk_photo_state|ix_photo_state_added', repo.videos_among(session, project, [video[0]])),
                ('track by id', 'uq_media_tracks_track_id', library_track_reads.track_by_id(session, project, track[1])),
                ('track span', 'uq_media_tracks_track_id', library_metadata.track_span(session, project, track[1])),
                ('covering track', 'ix_media_tracks_start', library_metadata.covering_track_id(session, project, track[2].replace(tzinfo=None))),
                ('covering tracks', 'ix_media_tracks_start', library_video_reads.covering_tracks(session, project, start=track[2], end=track[2])),
            ]  # fmt: skip
            for name, index, call in reads:
                await capture.read(name, index, call)
    chunk = capture.steps[VIDEOS_OF_A_CHUNK]
    capture.steps[VIDEO_POINTS_OF_A_CHUNK] = [s for s in chunk if 'library_videos' in s.text]
    capture.steps[VIDEOS_OF_A_CHUNK] = [s for s in chunk if 'library_videos' not in s.text]
    capture.expected[VIDEO_POINTS_OF_A_CHUNK] = 'uq_library_videos_photo'
    check_captured(conn, capture, project=project, large=LARGE)
