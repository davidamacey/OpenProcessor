"""``0085_culling_faces_and_focus`` on a PostgreSQL 18 (pending the wave run): the checks refuse what the plan says, the
cascade of a photo's erase removes the face counts and the focus grid, row-level security scopes both tables as the
application role, the video highlight reads the scores with the same meaning as the old boolean, a ``raw_pair`` stack
is stored, and the downgrade and the upgrade again leave the schema as it was.

``.venv/bin/python -m pytest tests/db/test_culling_schema_db.py -m db``
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import as_app
from _item_read_support import new_project
from alembic import command
from psycopg import errors

from scripts.db import migrate
from src.domain.face_expressions import EYES_CLOSED_CUT


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0084_photo_library_preset'
NEW_TABLES = ('photo_face_traits', 'photo_focus_grids')


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _world(conn: psycopg.Connection[Any], project: uuid.UUID) -> dict[str, Any]:
    photo = seed.photo(conn, project, 'cull')
    return {
        'photo': photo,
        'faces': seed.analyser(conn, 'face_expressions', 'face.expressions', '1'),
        'grid': seed.analyser(conn, 'focus_grid', 'focus.grid', '1'),
    }


def _traits(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    w: dict[str, Any],
    judged: int,
    closed: int,
    smiling: int,
) -> None:
    conn.execute(
        'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, closed_faces, '
        'smiling_faces) VALUES (%s, %s, %s, %s, %s, %s)',
        (w['photo'], project, w['faces'], judged, closed, smiling),
    )


def _grid(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    w: dict[str, Any],
    cols: int,
    rows: int,
    size: int,
) -> None:
    conn.execute(
        'INSERT INTO photo_focus_grids (photo_key, project_id, analyser_id, cols, rows, grid) '
        'VALUES (%s, %s, %s, %s, %s, %s)',
        (w['photo'], project, w['grid'], cols, rows, bytes(size)),
    )


@pytest.fixture
def world(pg: PgDatabase) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        yield conn, project, _world(conn, project)


@pytest.mark.parametrize('counts', [(-1, 0, 0), (1, 2, 0), (1, 0, 2), (1, -1, 0)])
def test_the_counts_refuse_a_negative_number_and_more_closed_or_smiling_than_judged(
    world: Any, counts: tuple[int, int, int]
) -> None:
    conn, project, w = world
    with pytest.raises(errors.CheckViolation):
        _traits(conn, project, w, *counts)


@pytest.mark.parametrize('shape', [(2, 2, 3), (0, 2, 0), (33, 1, 33), (2, 33, 66)])
def test_a_grid_refuses_a_size_outside_1_to_32_and_bytes_that_are_not_cols_times_rows(
    world: Any, shape: tuple[int, int, int]
) -> None:
    conn, project, w = world
    with pytest.raises(errors.CheckViolation):
        _grid(conn, project, w, *shape)


def test_a_face_score_outside_zero_to_one_is_refused_and_null_means_not_judged(world: Any) -> None:
    conn, project, w = world
    face = (
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, side_px, eyes_closed, smile) '
        "VALUES (%s, %s, %s, %s, '{0.1,0.1,0.2,0.2}', 80, %s, %s)"
    )
    analyser = seed.analyser(conn)
    conn.execute(face, (project, w['photo'], uuid.uuid4(), analyser, 0.9, 0.0))
    conn.execute(face, (project, w['photo'], uuid.uuid4(), analyser, None, None))
    for bad in ((1.01, 0.5), (0.5, -0.01)):
        with pytest.raises(errors.CheckViolation), conn.transaction():
            conn.execute(face, (project, w['photo'], uuid.uuid4(), analyser, *bad))


def test_a_photos_erase_removes_its_counts_and_its_grid(world: Any) -> None:
    conn, project, w = world
    _traits(conn, project, w, 2, 1, 1)
    _grid(conn, project, w, 2, 2, 4)
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (w['photo'],))
    for table in NEW_TABLES:
        assert conn.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,), table  # nosec B608  fixed names


def test_the_partial_indexes_hold_exactly_the_rows_of_their_filter(world: Any) -> None:
    conn, project, w = world
    _traits(conn, project, w, 2, 1, 1)
    other = seed.photo(conn, project, 'open')
    conn.execute(
        'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, closed_faces, '
        'smiling_faces) VALUES (%s, %s, %s, 1, 0, 0)',
        (other, project, w['faces']),
    )
    count = 'SELECT count(*) FROM photo_face_traits WHERE project_id = %s AND {}'
    for where, expected in (
        ('closed_faces > 0', 1),
        ('judged_faces > 0 AND closed_faces = 0', 1),
        ('smiling_faces > 0', 1),
    ):
        assert conn.execute(count.format(where), (project,)).fetchone() == (expected,), where


def test_the_kind_and_reason_checks_name_the_new_values(world: Any) -> None:
    conn, _project, _w = world
    for constraint, values in (
        ('ck_near_dup_groups_reason', ("'raw_pair'",)),
        ('ck_analysers_kind', ("'face_expressions'", "'focus_grid'")),
    ):
        row = conn.execute(
            'SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = %s', (constraint,)
        ).fetchone()
        assert row is not None, constraint
        for value in values:
            assert value in row[0], (constraint, value)


def test_row_level_security_scopes_both_tables_as_the_application_role(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        wa, wb = _world(conn, a), _world(conn, b)
        _traits(conn, a, wa, 1, 0, 1)
        _grid(conn, a, wa, 1, 1, 1)
        for table in NEW_TABLES:
            with as_app(conn, a) as app:
                assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (1,), table  # nosec B608  fixed names
            with as_app(conn, b) as app:
                assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,), table  # nosec B608  fixed names
        with as_app(conn, b) as app, pytest.raises(errors.InsufficientPrivilege):
            app.execute(
                'INSERT INTO photo_face_traits (photo_key, project_id, analyser_id, judged_faces, closed_faces, '
                'smiling_faces) VALUES (%s, %s, %s, 0, 0, 0)',
                (wb['photo'], a, wb['faces']),
            )


def test_the_video_highlight_reads_the_scores_as_the_old_boolean(world: Any) -> None:
    """Closed is at or above the cut; a face with no score is not judged; the share is open over judged."""
    from src.db.repos import video_signal_reads

    conn, project, w = world
    analyser = seed.analyser(conn)
    frame = seed.scalar(
        conn,
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 2, 0) '
        'RETURNING video_frame_key',
        (project, w['photo']),
    )
    for score in (0.0, EYES_CLOSED_CUT, 0.9, None):
        conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, side_px, video_frame_key, '
            "eyes_closed) VALUES (%s, %s, %s, %s, '{0.1,0.1,0.3,0.3}', 80, %s, %s)",
            (project, w['photo'], uuid.uuid4(), analyser, frame, score),
        )
    sql = re.sub(r':(\w+)', r'%(\1)s', str(video_signal_reads.FACES_SQL))
    rows = conn.execute(
        sql, {'photo': w['photo'], 'project': project, 'cut': EYES_CLOSED_CUT}
    ).fetchall()
    assert len(rows) == 1
    assert (rows[0][2], rows[0][3]) == (
        1,
        3,
    )  # one open face of the three judged; the NULL is not counted


def test_the_downgrade_adds_eyes_open_back_and_the_upgrade_again_restores_the_schema(
    pg_own: PgDatabase,
) -> None:
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        w = _world(conn, project)
        _traits(conn, project, w, 1, 0, 0)
        _grid(conn, project, w, 1, 1, 1)

    _downgrade_to(pg_own, PREVIOUS)

    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        for table in NEW_TABLES:
            assert conn.execute('SELECT to_regclass(%s)', (table,)).fetchone() == (None,), table
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'faces'"
            )
        }
        assert 'eyes_open' in columns
        assert not {'eyes_closed', 'smile'} & columns

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    migrate.check(pg_own.settings)
