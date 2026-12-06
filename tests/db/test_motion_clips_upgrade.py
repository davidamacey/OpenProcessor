"""``0041_motion_clips`` on an install at ``0040_installed_catchup``: the prepared copies survive the re-key.

The installed state is the fresh head with ``0041`` taken away by Alembic's downgrade; the shape that leaves
(``video_key``, its unique key, its foreign key and its index, no ``motion_clips``) is read from the catalogue
before any row goes in, so a downgrade that did not restore it cannot make the test pass. Existing copies are
keyed by ``library_videos.video_key``; after the upgrade each is keyed by its video's ``photo_key`` and still
found by its mode. Upgraded, the catalogue equals a fresh head's.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from fixtures.job_rows import make_project
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

CATCH_UP = '0040_installed_catchup'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()
"""The script head: the upgrade ends at whatever revision is newest, not at the one this file tests."""


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _scalar(conn: psycopg.Connection[Any], query: str) -> Any:
    row = conn.execute(query).fetchone()
    assert row is not None
    return row[0]


def _columns(conn: psycopg.Connection[Any], table: str) -> list[str]:
    rows = conn.execute(
        'SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 '
        'AND NOT attisdropped ORDER BY attnum',
        (table,),
    ).fetchall()
    return [r[0] for r in rows]


def _video(conn: psycopg.Connection[Any], project: uuid.UUID, name: str) -> tuple[int, int]:
    """A video's photo and its ``library_videos`` row; the keys are made to differ so a wrong mapping shows."""
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', "
        "'test', 'video')",
        (project, uuid.uuid5(project, name), bytes([len(name)]) * 16, f'source/{name}.mov'),
    )
    photo = _scalar(
        conn, f"SELECT max(photo_key) FROM photos WHERE storage_key = 'source/{name}.mov'"
    )
    video = conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, photo_key) '
        'VALUES (%s, %s, %s, 1000, %s) RETURNING video_key',
        (project, f'ck-{name}', f'videos/{name}.mov', photo),
    ).fetchone()
    assert video is not None
    return int(photo), int(video[0])


def _seed(pg: PgDatabase) -> dict[tuple[str, str], int]:
    """Three copies of two videos, the second video made first by key order; returns (video, mode) -> photo."""
    project = make_project(pg)
    expected: dict[tuple[str, str], int] = {}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # a few photos first, so no video's photo_key equals its video_key by accident
        for n in range(3):
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                "height, frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', "
                "'test')",
                (project, uuid.uuid4(), bytes([100 + n]) * 16, f'source/filler{n}.jpg'),
            )
        for name, modes in (('one', ('remux', 'transcode')), ('two', ('preview',))):
            photo, video = _video(conn, project, name)
            for mode in modes:
                conn.execute(
                    'INSERT INTO video_playables (project_id, video_key, mode, state, bytes) '
                    "VALUES (%s, %s, %s, 'ready', 1234)",
                    (project, video, mode),
                )
                expected[name, mode] = photo
    return expected


def test_the_installed_shape_has_the_video_key_and_no_clip_table(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, CATCH_UP)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert _scalar(conn, "SELECT to_regclass('public.motion_clips') IS NULL")
        assert 'video_key' in _columns(conn, 'video_playables')
        assert 'photo_key' not in _columns(conn, 'video_playables')
        names = {
            r[0]
            for r in conn.execute(
                "SELECT conname FROM pg_constraint WHERE conrelid = 'video_playables'::regclass "
                'UNION SELECT indexrelid::regclass::text FROM pg_index '
                "WHERE indrelid = 'video_playables'::regclass"
            )
        }
    assert {
        'uq_video_playables_video_mode',
        'ix_video_playables_video_key',
        'fk_video_playables_video_key_library_videos',
    } <= names
    assert not {n for n in names if 'photo' in n or n.endswith('_project_id')}


def test_the_upgrade_keeps_every_copy_under_its_videos_photo(pg_own: PgDatabase) -> None:
    fresh = catalogue(pg_own)
    _downgrade_to(pg_own, CATCH_UP)
    expected = _seed(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT p.video_key, v.photo_key FROM video_playables p JOIN library_videos v '
            'USING (video_key)'
        ).fetchall()
    assert len(rows) == len(expected) == 3
    assert any(video != photo for video, photo in rows)  # the keys differ, so a wrong mapping shows

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert migrate.current(pg_own.settings) == HEAD
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        found = {
            (str(r[0]), r[1]): (r[2], r[3], r[4])
            for r in conn.execute(
                "SELECT regexp_replace(ph.storage_key, '^source/(.*)[.]mov$', '\\1'), p.mode, "
                'p.photo_key, p.state, p.bytes FROM video_playables p '
                'JOIN photos ph ON ph.photo_key = p.photo_key'
            )
        }
        assert 'video_key' not in _columns(conn, 'video_playables')
        # the column 0041 adds, followed by the two of 0056
        assert _columns(conn, 'video_playables')[-3:] == ['photo_key', 'attempts', 'facts_digest']
    assert found == {key: (photo, 'ready', 1234) for key, photo in expected.items()}
    after = catalogue(pg_own)
    for kind in CATALOGUE:
        assert sorted(set(fresh[kind]) ^ set(after[kind]), key=repr) == [], (
            kind
        )  # an installed database upgraded is a fresh head
    migrate.check(pg_own.settings)


def test_the_downgrade_keeps_the_copies_of_videos_and_drops_those_of_live_clips(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, CATCH_UP)
    expected = _seed(pg_own)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        project = _scalar(conn, 'SELECT project_id FROM photos ORDER BY photo_key LIMIT 1')
        still = _scalar(
            conn,
            "SELECT photo_key FROM photos WHERE storage_key = 'source/filler0.jpg'",
        )
        conn.execute(
            'INSERT INTO video_playables (project_id, photo_key, mode, state, bytes) '
            "VALUES (%s, %s, 'remux', 'ready', 1)",
            (project, still),
        )
    _downgrade_to(pg_own, CATCH_UP)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        kept = conn.execute(
            'SELECT v.photo_key, p.mode FROM video_playables p JOIN library_videos v USING (video_key)'
        ).fetchall()
        assert _scalar(conn, 'SELECT count(*) FROM video_playables') == len(expected)
    assert sorted(kept) == sorted((photo, mode) for (_n, mode), photo in expected.items())
