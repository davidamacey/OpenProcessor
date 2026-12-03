"""The videos and GPS tracks of the media-trash and erasure tests (lane L-V4, chapter 4; lane L-VI1b, chapter 14).

:func:`media_world` is a small library for the behaviour tests: a few videos (each a photo of the video
kind with its ``photo_state`` and its ``library_videos`` facts; one with an embedded track and a
prepared-playback row), GPX tracks with points and a SHA-256, and a neighbour project with rows of its
own. :func:`seed_plan_library` is the plan test's size: 100,000 videos and 10,000 GPX tracks of 100
points each, 2 percent of both trashed (a video in ``photo_state``, a track in ``media_tracks``), beside a
neighbour of the same size. Nothing sets a planner option: one ``INSERT ... SELECT`` over
``generate_series`` per table, then ``VACUUM ANALYZE``.
"""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from dataclasses import dataclass
from typing import Any

from _library_gf_seed import library_photos, library_project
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
    photo_keys: list[int]
    image_ids: list[uuid.UUID]
    # video 0 carries these two embedded tracks
    embedded_track_keys: list[int]
    embedded_track_ids: list[uuid.UUID]
    # GPX tracks read from a source folder (0) and uploaded (1)
    track_keys: list[int]
    track_ids: list[uuid.UUID]
    other_project: uuid.UUID
    other_photo_key: int
    other_track_id: uuid.UUID

    def rows(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        import psycopg

        with psycopg.connect(self.conninfo, autocommit=True) as conn:
            cur = conn.execute(sql, params)
            return cur.fetchall() if cur.description else []

    def trashed(self, table: str, key_column: str, key: int) -> bool:
        ((value,),) = self.rows(f'SELECT trashed_at FROM {table} WHERE {key_column} = %s', key)
        return value is not None

    def photo_trashed(self, photo_key: int) -> bool:
        """Whether the video's photo is in the photo trash (the fold of its ``trashed`` claim)."""
        return self.trashed('photo_state', 'photo_key', photo_key)


def trash_photos(project: uuid.UUID, photo_keys: list[int], *, trash: bool = True) -> None:
    """Trash (or restore) photos, videos among them, as a person does: one ``trashed`` or ``untrashed``
    claim each, written by the gallery act, so ``photo_state`` folds the trash."""
    from _library_gf_seed import builder_for

    from src.domain.claim_kinds import ClaimKind
    from src.domain.claim_payloads import Empty
    from src.services.record import human

    asyncio.run(
        human.run_gallery_act(
            project,
            kind='trash' if trash else 'restore',
            params={},
            photo_keys=photo_keys,
            build_for=builder_for(ClaimKind.TRASHED if trash else ClaimKind.UNTRASHED, Empty()),
        )
    )


def age_photo_trash(conn_info: str, photo_key: int, days: int) -> None:
    """Make a trashed photo's ``trashed_at`` ``days`` old (the fold's own column; the claim is not rewritten)."""
    import psycopg

    with psycopg.connect(conn_info, autocommit=True) as conn:
        conn.execute(
            'UPDATE photo_state SET trashed_at = now() - make_interval(days => %s) WHERE photo_key = %s',
            (days, photo_key),
        )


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


def add_video(
    conn: Any, project: uuid.UUID, name: str, path: str, photo_key: int
) -> tuple[int, int, uuid.UUID]:
    """Make the photo ``photo_key`` a video at ``path`` and give it its stream facts: ``(video_key,
    photo_key, image_id)``. Its content hash stays the photo writer's."""
    conn.execute(
        "UPDATE photos SET media_kind = 'video', storage_key = %s WHERE photo_key = %s",
        (path, photo_key),
    )
    conn.execute("UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", (photo_key,))
    ((video_key,),) = conn.execute(
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes, '
        "source_state, start_utc, end_utc) VALUES (%s, %s, %s, %s, 1000, 'present', "
        "TIMESTAMPTZ '2019-06-14 17:21:00+00', TIMESTAMPTZ '2019-06-14 17:22:00+00') "
        'RETURNING video_key',
        (project, photo_key, name, path),
    ).fetchall()
    ((image_id,),) = conn.execute(
        'SELECT image_id FROM photos WHERE photo_key = %s', (photo_key,)
    ).fetchall()
    return video_key, photo_key, image_id


def media_world(pg: Any, slug: str) -> MediaWorld:
    """Three videos, three tracks (two embedded in video 0), a prepared-playback row, a neighbour."""
    import psycopg

    project = library_project(pg, slug)
    other = library_project(pg, f'{slug}-other')
    photo_keys = asyncio.run(library_photos(project, 3))
    (other_photo,) = asyncio.run(library_photos(other, 1))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        ((own_slug,),) = conn.execute(
            'SELECT slug FROM projects WHERE id = %s', (project,)
        ).fetchall()
        videos = [
            add_video(conn, project, 'v0', 'source/clips/a.mov', photo_keys[0]),
            add_video(conn, project, 'v1', 'source/clips/b.mov', photo_keys[1]),
            add_video(
                conn,
                project,
                'v2',
                f'source/project_state/{own_slug}/uploads/c.mov',
                photo_keys[2],
            ),
        ]
        embedded = [
            add_track(conn, project, 'video_embedded', f'emb{i}', videos[0][0], 4) for i in range(2)
        ]
        tracks = [
            add_track(conn, project, 'gpx_file', 'walk.gpx', None, 5),
            add_track(conn, project, 'gpx_upload', 'run.gpx', None, 6),
        ]
        conn.execute(
            'INSERT INTO video_playables (project_id, photo_key, mode, state, bytes) '
            "SELECT project_id, photo_key, 'remux', 'ready', 100 FROM library_videos WHERE video_key = %s",
            (videos[0][0],),
        )
        add_video(conn, other, 'ov', 'source/clips/o.mov', other_photo)
        their_track = add_track(conn, other, 'gpx_file', 'theirs.gpx', None, 3)
    return MediaWorld(
        project,
        own_slug,
        pg.conninfo('super'),
        [v[0] for v in videos],
        [v[1] for v in videos],
        [v[2] for v in videos],
        [k for k, _ in embedded],
        [i for _, i in embedded],
        [k for k, _ in tracks],
        [i for _, i in tracks],
        other,
        other_photo,
        their_track[1],
    )


def _plan_project(conn: Any, slug: str) -> uuid.UUID:
    project = make_project(conn, slug)
    conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    # the videos are photos: keys made up past the largest of any project, rows loaded unchecked
    ((base,),) = conn.execute('SELECT COALESCE(max(photo_key), 0) + 1 FROM photo_state').fetchall()
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, trashed_at, revision, updated_at, '
        'media_kind) '
        "SELECT %s + g, %s, TIMESTAMP '2019-01-01' + g * interval '5 minutes', "
        "CASE WHEN g %% %s = 0 THEN now() - (g %% 40) * interval '1 day' - g * interval '1 second' END, "
        "1, now(), 'video' FROM generate_series(1, %s) AS g ORDER BY g",
        (base, project, TRASHED_EVERY, VIDEOS),
    )
    conn.execute(
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes, source_state, '
        'start_utc, end_utc) '
        "SELECT %s, %s + g, 'ck-' || g, 'videos/' || g || '.mov', 1000, 'present', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '5 minutes', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '5 minutes' + interval '1 minute' "
        'FROM generate_series(1, %s) AS g ORDER BY g',
        (project, base, VIDEOS),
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
    vacuum(conn, 'photo_state', 'library_videos', 'media_tracks', 'media_track_points')
    return project, neighbour
