"""``0082_privacy_and_video_reads`` on a PostgreSQL 18 (pending the wave run): the checks refuse what the plan says,
the generated keys are written by the database, the cascades and the deletes hold, row-level security scopes every new
table as the application role, and the downgrade and the upgrade again leave the schema as it was.

``.venv/bin/python -m pytest tests/db/test_migration_0082.py -m db``
"""

from __future__ import annotations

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
from src.domain.region_text import lookalike_key


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0081_plate_lookalike_keys'
DIGEST = 'a' * 64
NEW_TABLES = (
    'still_box_texts',
    'following_alerts',
    'following_alert_sightings',
    'following_known',
    'outbound_copies',
)


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _world(conn: psycopg.Connection[Any], project: uuid.UUID) -> dict[str, Any]:
    """A video's photo with one frame, an object track, the object's still box and a plate box inside it."""
    photo = seed.photo(conn, project, 'clip')
    analyser = seed.analyser(conn, 'video_objects', 'video.objects', '1')
    reads = seed.analyser(conn, 'video_object_reads', 'video.object_reads', '1')
    frame = seed.scalar(
        conn,
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) VALUES (%s, %s, 2, 0) '
        'RETURNING video_frame_key',
        (project, photo),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
        "best_t_s, best_box, score, n_frames) VALUES (%s, %s, 1, 'car', 1, 5, 2, '{0.1,0.1,0.5,0.6}', 0.9, 4)",
        (project, photo),
    )
    box = seed.scalar(
        conn,
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9) RETURNING still_box_key",
        (project, photo, frame, analyser),
    )
    return {
        'photo': photo,
        'frame': frame,
        'analyser': analyser,
        'reads': reads,
        'box': box,
    }


def _region(
    conn: psycopg.Connection[Any], project: uuid.UUID, w: dict[str, Any], **changed: Any
) -> int:
    values = {
        'source': 'region',
        'parent': w['box'],
        'text': 'ABD 123',
        'fold': 'ABD123',
        'tier': 'confident',
        **changed,
    }
    return seed.scalar(
        conn,
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        'class_name, analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) '
        "VALUES (%s, %s, %s, %s, 0, 1, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, %s, %s, %s, %s) "
        'RETURNING still_box_key',
        (
            project,
            w['photo'],
            w['frame'],
            values['source'],
            w['analyser'],
            values['parent'],
            values['text'],
            values['fold'],
            values['tier'],
        ),
    )


@pytest.fixture
def world(pg: PgDatabase) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        yield conn, project, _world(conn, project)


def test_a_region_box_gets_its_search_keys_from_the_database(world: Any) -> None:
    conn, project, w = world
    region = _region(conn, project, w)
    key, del_keys = conn.execute(
        'SELECT text_key, text_del_keys FROM video_still_boxes WHERE still_box_key = %s', (region,)
    ).fetchone()
    assert key == lookalike_key('ABD123') == 'A80123'
    assert del_keys == seed.scalar(conn, 'SELECT txt.deletion_keys(%s, 2)', (key,))
    plain = conn.execute(
        'SELECT text_key, text_del_keys FROM video_still_boxes WHERE still_box_key = %s',
        (w['box'],),
    ).fetchone()
    assert plain == (None, None)


@pytest.mark.parametrize(
    'changed',
    [
        {'parent': None},  # a region box has its object's box as parent
        {'source': 'object'},  # and only a region box has one
        {'source': 'object', 'parent': None},  # and only a region box is read
        {'fold': None},  # a reading and its fold come together
        {'text': None},
        {'tier': 'certain'},
    ],
)
def test_the_checks_of_a_region_box_refuse_what_the_plan_names(
    world: Any, changed: dict[str, Any]
) -> None:
    conn, project, w = world
    with pytest.raises(errors.CheckViolation):
        _region(conn, project, w, **changed)


def test_deleting_the_object_box_deletes_its_regions_and_their_readings(world: Any) -> None:
    conn, project, w = world
    region = _region(conn, project, w)
    conn.execute(
        'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, tier) '
        "VALUES (%s, 'ocr', %s, %s, 'ABD 123', 'confident')",
        (region, project, w['reads']),
    )
    conn.execute('DELETE FROM video_still_boxes WHERE still_box_key = %s', (w['box'],))
    assert conn.execute(
        'SELECT count(*) FROM video_still_boxes WHERE parent_still_box_key = %s', (w['box'],)
    ).fetchone() == (0,)
    assert conn.execute(
        'SELECT count(*) FROM still_box_texts WHERE still_box_key = %s', (region,)
    ).fetchone() == (0,)


def test_a_reading_refuses_a_reader_or_a_tier_outside_its_list(world: Any) -> None:
    conn, project, w = world
    region = _region(conn, project, w)
    for reader, tier in (('vlm', 'confident'), ('ocr', 'sure')):
        with pytest.raises(errors.CheckViolation), conn.transaction():
            conn.execute(
                'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text, tier) '
                'VALUES (%s, %s, %s, %s, %s, %s)',
                (region, reader, project, w['reads'], 'ABD 123', tier),
            )


def test_a_track_keeps_the_place_pair_the_path_and_the_sample_boxes_in_shape(world: Any) -> None:
    conn, _project, w = world
    update = 'UPDATE video_object_tracks SET {} WHERE photo_key = %s'
    conn.execute(
        update.format('start_lat = 1, start_lon = 2, path_m = 10, sample_boxes = %s'),
        ([1.0, 0.1, 0.1, 0.2, 0.2, 3.0, 0.1, 0.1, 0.2, 0.2], w['photo']),
    )
    for bad in ('end_lat = 1', 'best_lon = 2', 'path_m = -1', "sample_boxes = '{1,2,3}'"):
        with pytest.raises(errors.CheckViolation), conn.transaction():
            conn.execute(update.format(bad), (w['photo'],))


def test_a_deleted_best_box_nulls_the_track_pointer_and_the_alert_cover(world: Any) -> None:
    conn, project, w = world
    conn.execute(
        'UPDATE video_object_tracks SET best_still_box_key = %s WHERE photo_key = %s',
        (w['box'], w['photo']),
    )
    alert = _alert(conn, project, w)
    conn.execute('DELETE FROM video_still_boxes WHERE still_box_key = %s', (w['box'],))
    assert conn.execute(
        'SELECT best_still_box_key FROM video_object_tracks WHERE photo_key = %s', (w['photo'],)
    ).fetchone() == (None,)
    assert conn.execute(
        'SELECT cover_still_box_key FROM following_alerts WHERE alert_key = %s', (alert,)
    ).fetchone() == (None,)


def _alert(conn: psycopg.Connection[Any], project: uuid.UUID, w: dict[str, Any]) -> int:
    alert = seed.scalar(
        conn,
        'INSERT INTO following_alerts (project_id, identity_kind, cover_still_box_key, first_utc, last_utc, '
        "span_s, path_m, n_sightings, n_episodes, n_places, n_turns, rule_digest) VALUES (%s, 'text', %s, now(), "
        "now(), 600, 5000, 3, 3, 3, 2, 'digest') RETURNING alert_key",
        (project, w['box']),
    )
    conn.execute(
        'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) VALUES (%s, %s, 1, %s)',
        (alert, w['photo'], project),
    )
    return alert


def test_an_alert_has_a_wire_id_defaults_open_and_one_alert_per_track(world: Any) -> None:
    conn, project, w = world
    alert = _alert(conn, project, w)
    alert_id, state = conn.execute(
        'SELECT alert_id, state FROM following_alerts WHERE alert_key = %s', (alert,)
    ).fetchone()
    assert isinstance(alert_id, uuid.UUID)
    assert state == 'open'
    other = seed.scalar(
        conn,
        'INSERT INTO following_alerts (project_id, identity_kind, first_utc, last_utc, span_s, path_m, '
        "n_sightings, n_episodes, n_places, n_turns, rule_digest) VALUES (%s, 'look', now(), now(), 0, 0, 1, 1, 1, 0, 'd') "
        'RETURNING alert_key',
        (project,),
    )
    with pytest.raises(errors.UniqueViolation):
        conn.execute(
            'INSERT INTO following_alert_sightings (alert_key, photo_key, track_no, project_id) VALUES (%s, %s, 1, %s)',
            (other, w['photo'], project),
        )


@pytest.mark.parametrize(
    'changed',
    [
        "identity_kind = 'face'",
        "state = 'closed'",
        "last_utc = first_utc - interval '1 minute'",
        'n_turns = -1',
    ],
)
def test_the_checks_of_an_alert(world: Any, changed: str) -> None:
    conn, project, w = world
    alert = _alert(conn, project, w)
    with pytest.raises(errors.CheckViolation):
        conn.execute(f'UPDATE following_alerts SET {changed} WHERE alert_key = %s', (alert,))  # nosec B608  fixed fragments


def test_a_track_taken_away_takes_its_sightings_and_leaves_the_alert_memberless(
    world: Any,
) -> None:
    conn, project, w = world
    alert = _alert(conn, project, w)
    conn.execute('DELETE FROM video_object_tracks WHERE photo_key = %s', (w['photo'],))
    assert conn.execute(
        'SELECT count(*) FROM following_alert_sightings WHERE alert_key = %s', (alert,)
    ).fetchone() == (0,)
    assert conn.execute(
        'SELECT count(*) FROM following_alerts WHERE alert_key = %s', (alert,)
    ).fetchone() == (1,)


def _copy(
    conn: psycopg.Connection[Any], project: uuid.UUID, w: dict[str, Any], **changed: Any
) -> None:
    values = {
        'part': 'pictures',
        'styles': 'face=show;plate=blur',
        'digest': DIGEST,
        'ledger_stamp': None,
        'state': 'pending',
        'reason': None,
        'method': None,
        'fallback': None,
        **changed,
    }
    conn.execute(
        'INSERT INTO outbound_copies (project_id, photo_key, part, privacy_revision, styles, box_digest, recipe, '
        'ledger_stamp, state, reason, method, fallback) VALUES (%s, %s, %s, 3, %s, %s, 1, %s, %s, %s, %s, %s)',
        (
            project,
            w['photo'],
            values['part'],
            values['styles'],
            values['digest'],
            values['ledger_stamp'],
            values['state'],
            values['reason'],
            values['method'],
            values['fallback'],
        ),
    )


@pytest.mark.parametrize(
    'changed',
    [
        {'part': 'poster'},
        {'styles': 'face=cover;plate=show'},
        {'styles': 'plate=blur;face=show'},
        {'state': 'done'},
        {'method': 'transcode'},
        {'fallback': 'codec_not_h264'},  # a fallback only with method full
        {'method': 'full', 'fallback': 'hevc'},
        {'digest': 'A' * 64},
        {'digest': 'a' * 63},
        {'state': 'failed'},  # a failed row has a reason
        {'reason': 'engine_down'},  # and only a failed row has one
        {'part': 'video'},  # a video row has a ledger stamp
        {'ledger_stamp': 'stamp'},  # and a pictures row has none
    ],
)
def test_a_copy_refuses_a_value_outside_its_lists_and_the_pairs_the_plan_names(
    world: Any, changed: dict[str, Any]
) -> None:
    conn, project, w = world
    with pytest.raises(errors.CheckViolation):
        _copy(conn, project, w, **changed)


def test_a_copy_of_each_kind_is_accepted_is_unique_by_its_key_and_goes_with_its_photo(
    world: Any,
) -> None:
    conn, project, w = world
    _copy(conn, project, w)
    _copy(
        conn,
        project,
        w,
        part='video',
        ledger_stamp='stamp',
        state='failed',
        reason='codec',
        method='full',
        fallback='codec_not_h264',
    )
    with pytest.raises(errors.UniqueViolation):
        _copy(conn, project, w)
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (w['photo'],))
    assert conn.execute(
        'SELECT count(*) FROM outbound_copies WHERE project_id = %s', (project,)
    ).fetchone() == (0,)


def test_the_privacy_row_defaults_every_action_to_show_and_refuses_another_word(world: Any) -> None:
    conn, project, _ = world
    conn.execute(
        "INSERT INTO privacy_policies (project_id, plate_mode, updated_by) VALUES (%s, 'raw', 't')",
        (project,),
    )
    row = conn.execute(
        'SELECT face_in_app, face_shares, face_exports, plate_in_app, plate_shares, plate_exports '
        'FROM privacy_policies WHERE project_id = %s',
        (project,),
    ).fetchone()
    assert row == ('show',) * 6
    for column in ('face_in_app', 'plate_exports'):
        with pytest.raises(errors.CheckViolation), conn.transaction():
            conn.execute(
                f"UPDATE privacy_policies SET {column} = 'cover' WHERE project_id = %s", (project,)
            )  # nosec B608  fixed names
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            "UPDATE privacy_policies SET plate_mode = 'keyed' WHERE project_id = %s", (project,)
        )


def test_every_new_table_shows_a_project_only_its_own_rows_as_the_application_role(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        for project in (a, b):
            w = _world(conn, project)
            region = _region(conn, project, w)
            conn.execute(
                'INSERT INTO still_box_texts (still_box_key, reader, project_id, analyser_id, text) '
                "VALUES (%s, 'ocr', %s, %s, 'ABD 123')",
                (region, project, w['reads']),
            )
            _alert(conn, project, w)
            conn.execute(
                "INSERT INTO following_known (project_id, text_fold) VALUES (%s, 'ABD123')",
                (project,),
            )
            _copy(conn, project, w)
            conn.execute(
                "INSERT INTO privacy_policies (project_id, plate_mode, updated_by) VALUES (%s, 'raw', 't')",
                (project,),
            )
        for table in (*NEW_TABLES, 'privacy_policies'):
            with as_app(conn, a) as app:
                assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (1,), table  # nosec B608  fixed names
            with as_app(conn, uuid.uuid4()) as app:
                assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,), table  # nosec B608  fixed names
        # a write that names another project's id is refused by the policy's check
        with as_app(conn, a) as app, pytest.raises(errors.InsufficientPrivilege):
            app.execute(
                "INSERT INTO following_known (project_id, text_fold) VALUES (%s, 'X')", (b,)
            )


def test_the_downgrade_deletes_the_region_rows_and_the_upgrade_again_restores_the_schema(
    pg_own: PgDatabase,
) -> None:
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        w = _world(conn, project)
        _region(conn, project, w)
        conn.execute(
            "INSERT INTO privacy_policies (project_id, plate_mode, updated_by) VALUES (%s, 'off', 't')",
            (project,),
        )

    _downgrade_to(pg_own, PREVIOUS)

    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        for table in NEW_TABLES:
            assert conn.execute('SELECT to_regclass(%s)', (table,)).fetchone() == (None,), table
        assert conn.execute("SELECT to_regclass('privacy_policies')").fetchone() == (None,)
        assert conn.execute(
            'SELECT mode FROM plate_text_policies WHERE project_id = %s', (project,)
        ).fetchone() == ('off',)
        assert conn.execute(
            "SELECT count(*) FROM video_still_boxes WHERE source = 'region'"
        ).fetchone() == (0,)
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns WHERE table_name = 'video_still_boxes'"
            )
        }
        assert not {'parent_still_box_key', 'text_key', 'text_del_keys'} & columns

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    migrate.check(pg_own.settings)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(
            'SELECT plate_mode, face_in_app FROM privacy_policies WHERE project_id = %s', (project,)
        ).fetchone() == ('off', 'show')
