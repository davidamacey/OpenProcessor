"""``0075_video_processing``: the columns and the re-open index appear, the stored stages of the videos analysed so
far are written, a video's skipped faces row says ``stage_off``, and the downgrade moves it back (database tier,
pending the wave run):

``.venv/bin/python -m pytest tests/db/test_video_processing_migration.py -m db``

The installed state is the fresh head with ``0075`` taken away by Alembic's downgrade; rows are seeded, the upgrade
runs and the rows are read back as the super user. The drift of the models against the migrated schema is
``tests/db/test_migrations.py``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from fixtures.job_rows import make_project

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0074_plate_text_names'
VIDEO_COLUMNS = {
    'requested_choice',
    'analysed_choice',
    'analysed_stages',
    'sample_every_s',
    'reanalyse_from_zero',
    'confirmed_losses',
    'refusal_basis',
}


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _columns(pg: PgDatabase, table: str) -> set[str]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT column_name FROM information_schema.columns WHERE table_name = %s', (table,)
        ).fetchall()
    return {r[0] for r in rows}


def _photo(conn: psycopg.Connection[Any], project: uuid.UUID, *, media_kind: str) -> int:
    row = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        'decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 40, 30, 1, %s, %s, %s) '
        'RETURNING photo_key',
        (
            project, uuid.uuid4(), uuid.uuid4().bytes, f'source/{uuid.uuid4().hex}.jpg', 'gpu',
            'upload', media_kind,
        ),
    ).fetchone()  # fmt: skip
    assert row is not None
    return int(row[0])


def _video(conn: psycopg.Connection[Any], project: uuid.UUID, *, analysed: bool) -> int:
    photo = _photo(conn, project, media_kind='video')
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, photo_key, analysed_at) '
        'VALUES (%s, %s, %s, 1000, %s, ' + ('now()' if analysed else 'NULL') + ')',
        (project, uuid.uuid4().hex, 'v.mp4', photo),
    )
    return photo


def _face_row(
    conn: psycopg.Connection[Any], project: uuid.UUID, photo: int, state: str, reason: str | None
) -> None:
    analyser = conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) '
        "VALUES ('face_detector', %s, '1', %s) RETURNING analyser_id",
        (f'faces-{uuid.uuid4().hex}', uuid.uuid4().hex),
    ).fetchone()
    assert analyser is not None
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
        "VALUES (%s, %s, 'face_detector', %s, %s, %s)",
        (photo, project, analyser[0], state, reason),
    )


def _stages(pg: PgDatabase, photo: int) -> list[str] | None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT analysed_stages FROM library_videos WHERE photo_key = %s', (photo,)
        ).fetchone()
    assert row is not None
    return row[0]


def _face_reason(pg: PgDatabase, photo: int) -> tuple[str, str | None]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT state, reason FROM analysis_ledger WHERE photo_key = %s AND kind = 'face_detector'",
            (photo,),
        ).fetchone()
    assert row is not None
    return row


def test_the_upgrade_adds_the_columns_and_the_index_and_the_downgrade_removes_them(
    pg_own: PgDatabase,
) -> None:
    assert 'video_processing' in _columns(pg_own, 'project_settings')
    assert _columns(pg_own, 'library_videos') >= VIDEO_COLUMNS
    _downgrade_to(pg_own, PREVIOUS)
    assert 'video_processing' not in _columns(pg_own, 'project_settings')
    assert not VIDEO_COLUMNS & _columns(pg_own, 'library_videos')
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regclass('ix_analysis_ledger_reopen')").fetchone() == (None,)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        index = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'ix_analysis_ledger_reopen'"
        ).fetchone()
    assert index is not None
    assert 'WHERE' in index[0]
    assert 'would_drop_outputs' in index[0]
    assert "'video_reopen_cursor'" in _state_check(pg_own)


def _state_check(pg: PgDatabase) -> str:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_project_state_key'"
        ).fetchone()
    assert row is not None
    return row[0]


def test_the_downgrade_takes_the_cursor_key_out_of_the_state_check(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    assert "'video_reopen_cursor'" not in _state_check(pg_own)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    assert "'video_reopen_cursor'" in _state_check(pg_own)


def test_an_analysed_video_gets_the_stages_its_version_ran_and_nothing_else_moves(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        with_faces = _video(conn, project, analysed=True)
        without_faces = _video(conn, project, analysed=True)
        never = _video(conn, project, analysed=False)
        _face_row(conn, project, with_faces, 'done', None)
        _face_row(conn, project, without_faces, 'skipped', 'faces_disabled')

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert _stages(pg_own, with_faces) == ['detect', 'faces', 'embed_frame', 'ocr']
    assert _stages(pg_own, without_faces) == ['detect', 'embed_frame', 'ocr']
    assert (
        _stages(pg_own, never) is None
    )  # a video never analysed keeps NULL: its first run is the default
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT analysed_choice, sample_every_s, requested_choice, reanalyse_from_zero '
            'FROM library_videos WHERE photo_key = %s',
            (with_faces,),
        ).fetchone()
    assert row == (None, None, None, False)

    migrate.upgrade(
        pg_own.settings, super_user=pg_own.server.super_user
    )  # the catch-up may replay it
    assert _stages(pg_own, with_faces) == ['detect', 'faces', 'embed_frame', 'ocr']


def test_a_videos_skipped_faces_row_says_stage_off_and_a_photos_and_a_failed_row_are_left_alone(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        off = _video(conn, project, analysed=True)
        failed = _video(conn, project, analysed=False)
        photo = _photo(conn, project, media_kind='photo')
        _face_row(conn, project, off, 'skipped', 'faces_disabled')
        _face_row(conn, project, failed, 'failed', 'faces_disabled')
        _face_row(conn, project, photo, 'skipped', 'faces_disabled')

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert _face_reason(pg_own, off) == ('skipped', 'stage_off')
    assert _face_reason(pg_own, failed) == ('failed', 'faces_disabled')
    assert _face_reason(pg_own, photo) == ('skipped', 'faces_disabled')

    _downgrade_to(pg_own, PREVIOUS)
    assert _face_reason(pg_own, off) == ('skipped', 'faces_disabled')
