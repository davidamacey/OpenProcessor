"""The videos and GPS tracks of the media-trash tests (lane L-V4, chapter 4).

:func:`media_world` is a small library for the behaviour tests: a few videos (one with an embedded
track and a prepared-playback row), GPX tracks with points and a SHA-256, and a neighbour project with
rows of its own. :func:`seed_plan_library` is the plan test's size: 100,000 videos and 10,000 GPX
tracks of 100 points each, 2 percent of both trashed, beside a neighbour of the same size. Nothing sets
a planner option: one ``INSERT ... SELECT`` over ``generate_series`` per table, then ``VACUUM ANALYZE``.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from _library_gf_seed import library_project
from _library_seed import unchecked_loading, vacuum
from _research_seed import make_project


VIDEOS = 100_000
TRACKS = 10_000
POINTS = 100
TRASHED_EVERY = 50
"""One row in this many is in the trash: 2 percent."""


def sha(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


@dataclass(frozen=True)
class MediaWorld:
    project: uuid.UUID
    slug: str
    conninfo: str
    # source-folder videos 0 and 1; video 2 is a copy the project owns (an upload)
    video_keys: list[int]
    video_ids: list[uuid.UUID]
    # video 0 carries these two embedded tracks
    embedded_track_keys: list[int]
    embedded_track_ids: list[uuid.UUID]
    # GPX tracks read from a source folder (0) and uploaded (1)
    track_keys: list[int]
    track_ids: list[uuid.UUID]
    other_project: uuid.UUID
    other_video_id: uuid.UUID
    other_track_id: uuid.UUID

    def rows(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        import psycopg

        with psycopg.connect(self.conninfo, autocommit=True) as conn:
            cur = conn.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def trashed(self, table: str, key_column: str, key: int) -> bool:
        ((value,),) = self.rows(f'SELECT trashed_at FROM {table} WHERE {key_column} = %s', key)
        return value is not None


def add_track(
    conn: Any, project: uuid.UUID, kind: str, name: str, video_key: int | None, n_points: int
) -> tuple[int, uuid.UUID]:
    """A track of ``n_points`` points a second apart, from 2019-06-14 17:20 UTC."""
    key, track_id = conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, video_key, file_name, start_utc, end_utc, '
        'n_points, min_lat, min_lon, max_lat, max_lon, simplified, policy_applied, source_sha256) '
        "VALUES (%s, %s, %s, %s, TIMESTAMPTZ '2019-06-14 17:20:00+00', "
        "TIMESTAMPTZ '2019-06-14 17:20:00+00' + %s * interval '1 second', %s, 10, 20, 12, 22, "
        "'[]', 'store', %s) RETURNING track_key, track_id",
        (
            project,
            kind,
            video_key,
            name,
            n_points - 1,
            n_points,
            sha(name) if kind != 'video_embedded' else None,
        ),
    ).fetchone()
    conn.execute(
        'INSERT INTO media_track_points (track_key, project_id, seq, t_utc, lat, lon) '
        "SELECT %s, %s, s, TIMESTAMPTZ '2019-06-14 17:20:00+00' + s * interval '1 second', "
        '10 + s / 100.0, 20 + s / 100.0 FROM generate_series(0, %s) AS s',
        (key, project, n_points - 1),
    )
    return key, track_id


def add_video(conn: Any, project: uuid.UUID, name: str, path: str) -> tuple[int, uuid.UUID]:
    return conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, source_state, '
        "start_utc, end_utc) VALUES (%s, %s, %s, 1000, 'present', "
        "TIMESTAMPTZ '2019-06-14 17:21:00+00', TIMESTAMPTZ '2019-06-14 17:22:00+00') "
        'RETURNING video_key, video_id',
        (project, name, path),
    ).fetchone()


def media_world(pg: Any, slug: str) -> MediaWorld:
    """Three videos, three tracks (two embedded in video 0), a prepared-playback row, a neighbour."""
    import psycopg

    project = library_project(pg, slug)
    other = library_project(pg, f'{slug}-other')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((own_slug,),) = conn.execute(
            'SELECT slug FROM projects WHERE id = %s', (project,)
        ).fetchall()
        videos = [
            add_video(conn, project, 'v0', 'source/clips/a.mov'),
            add_video(conn, project, 'v1', 'source/clips/b.mov'),
            add_video(conn, project, 'v2', f'source/project_state/{own_slug}/uploads/c.mov'),
        ]
        embedded = [
            add_track(conn, project, 'video_embedded', f'emb{i}', videos[0][0], 4) for i in range(2)
        ]
        tracks = [
            add_track(conn, project, 'gpx_file', 'walk.gpx', None, 5),
            add_track(conn, project, 'gpx_upload', 'run.gpx', None, 6),
        ]
        conn.execute(
            'INSERT INTO video_playables (project_id, video_key, mode, state, bytes) '
            "VALUES (%s, %s, 'remux', 'ready', 100)",
            (project, videos[0][0]),
        )
        theirs = add_video(conn, other, 'ov', 'source/clips/o.mov')
        their_track = add_track(conn, other, 'gpx_file', 'theirs.gpx', None, 3)
    return MediaWorld(
        project,
        own_slug,
        pg.conninfo('super'),
        [k for k, _ in videos],
        [i for _, i in videos],
        [k for k, _ in embedded],
        [i for _, i in embedded],
        [k for k, _ in tracks],
        [i for _, i in tracks],
        other,
        theirs[1],
        their_track[1],
    )


def _plan_project(conn: Any, slug: str) -> uuid.UUID:
    project = make_project(conn, slug)
    conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, source_state, '
        'start_utc, end_utc, trashed_at) '
        "SELECT %s, 'ck-' || g, 'videos/' || g || '.mov', 1000, 'present', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '5 minutes', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '5 minutes' + interval '1 minute', "
        "CASE WHEN g %% %s = 0 THEN now() - (g %% 40) * interval '1 day' - g * interval '1 second' END "
        'FROM generate_series(1, %s) AS g ORDER BY g',
        (project, TRASHED_EVERY, VIDEOS),
    )
    # a tenth of the tracks are embedded in a video and so never trashed on their own
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, video_key, file_name, start_utc, end_utc, '
        'n_points, min_lat, min_lon, max_lat, max_lon, simplified, policy_applied, trashed_at, '
        'source_sha256) '
        "SELECT %s, CASE WHEN g %% 10 = 0 THEN 'video_embedded' ELSE 'gpx_file' END, "
        'CASE WHEN g %% 10 = 0 THEN (SELECT min(video_key) FROM library_videos WHERE project_id = %s) '
        "+ g END, 'track-' || g || '.gpx', TIMESTAMPTZ '2019-01-01' + g * interval '6 hours', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '6 hours' + interval '1 hour', %s, 40, 10, 41, 11, "
        "'[]', 'store', "
        "CASE WHEN g %% 10 <> 0 AND g %% %s = 1 THEN now() - (g %% 40) * interval '1 day' END, "
        "CASE WHEN g %% 10 <> 0 THEN sha256(convert_to('t' || g, 'UTF8')) END "
        'FROM generate_series(1, %s) AS g ORDER BY g',
        (project, project, POINTS, TRASHED_EVERY, TRACKS),
    )
    conn.execute(
        'INSERT INTO media_track_points (track_key, project_id, seq, t_utc, lat, lon) '
        "SELECT t.track_key, t.project_id, s, t.start_utc + s * interval '9 seconds', "
        '40 + s / 1000.0, 10 + s / 1000.0 FROM media_tracks t '
        'CROSS JOIN LATERAL generate_series(1, t.n_points) AS s '
        'WHERE t.project_id = %s ORDER BY t.track_key, s',
        (project,),
    )
    return project


def seed_plan_library(conn: Any) -> tuple[uuid.UUID, uuid.UUID]:
    """The library under test and a neighbour of the same size: ``(project, neighbour)``."""
    with unchecked_loading(conn):
        project = _plan_project(conn, f'trashv-{uuid.uuid4().hex[:8]}')
        neighbour = _plan_project(conn, f'trashn-{uuid.uuid4().hex[:8]}')
    vacuum(conn, 'library_videos', 'media_tracks', 'media_track_points')
    return project, neighbour
