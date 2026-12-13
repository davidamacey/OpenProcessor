"""``0075_plate_model_names``: the stored model names and the reading analyser's hash move, nothing is read again,
and the downgrade moves them back (database tier, pending the wave run):

``.venv/bin/python -m pytest tests/db/test_plate_model_names_migration.py -m db``

The installed state is the fresh head with ``0075`` taken away by Alembic's downgrade; rows are seeded, the
upgrade runs and the rows are read back as the super user.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from fixtures.job_rows import make_project

from scripts.db import migrate
from src.db.migrations.schema_0075 import changes
from src.db.migrations.schema_0076.changes import READ_ANALYSER_NAME
from src.db.repos.config_base import body_sha256


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0074_processing_from_policy'
OLD_DETECTOR, OLD_READER = 'identity_text_detector', 'identity_text_reader'
NEW_DETECTOR, NEW_READER = 'plate_detector', 'plate_reader'


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _analyser(conn: psycopg.Connection[Any], kind: str, name: str, sha: str) -> int:
    row = conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'RETURNING analyser_id',
        (kind, name, '1', sha),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _seed(pg: PgDatabase) -> dict[str, Any]:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        detector = _analyser(conn, 'detector', OLD_DETECTOR, 'a' * 64)
        reader = _analyser(conn, 'text_reader', OLD_READER, 'b' * 64)
        read = _analyser(conn, changes.READ_KIND, changes.READ_KIND, changes.OLD_READ_SHA)
        photo = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 40, 30, 1, 'gpu', "
            "'upload', 'photo') RETURNING photo_key",
            (project, uuid.uuid4(), uuid.uuid4().bytes, f'source/{uuid.uuid4().hex}.jpg'),
        ).fetchone()
        assert photo is not None
        item = conn.execute(
            'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid()) '
            'RETURNING item_key',
            (project, photo[0]),
        ).fetchone()
        assert item is not None
        box = conn.execute(
            'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, '
            "state, detector) VALUES (%s, %s, 'b0', %s, 1, '{0.1,0.1,0.2,0.2}'::real[], 'proposed', %s) "
            'RETURNING box_key',
            (project, item[0], detector, OLD_DETECTOR),
        ).fetchone()
        assert box is not None
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, box_key, bbox, state, detector, ordinal) '
            "VALUES (%s, %s, 'b0', %s, '{0.1,0.1,0.2,0.2}'::real[], 'proposed', %s, 0)",
            (project, item[0], box[0], OLD_DETECTOR),
        )
        conn.execute(
            "INSERT INTO sum_box (project_id, detector, state, n) VALUES (%s, %s, 'proposed', 3)",
            (project, OLD_DETECTOR),
        )
        conn.execute(
            'INSERT INTO model_suppression_settings (model_name, conf) VALUES (%s, 0.4)',
            (OLD_DETECTOR,),
        )
        conn.execute(
            "INSERT INTO serving_reports (server, model, version, state) VALUES ('frame', %s, 1, 'ready')",
            (OLD_READER,),
        )
        doc = conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (%s, 'ingest_profile', %s, 1, 'test') RETURNING id",
            (project, f'plates-{uuid.uuid4().hex[:8]}'),
        ).fetchone()
        assert doc is not None
        body = {'detectors': [{'model': OLD_DETECTOR}], 'text_line_reader_model': OLD_READER}
        conn.execute(
            'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
            "VALUES (%s, 1, %s, %s, 'test')",
            (doc[0], json.dumps(body), body_sha256(body)),
        )
    return {'project': project, 'detector': detector, 'reader': reader, 'read': read, 'doc': doc[0]}


def _read_back(pg: PgDatabase, seeded: dict[str, Any]) -> dict[str, Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        names: dict[int, str] = dict(
            conn.execute(
                'SELECT analyser_id, name FROM analysers WHERE analyser_id = ANY(%s)',
                ([seeded['detector'], seeded['reader'], seeded['read']],),
            ).fetchall()
        )
        read_sha = conn.execute(
            'SELECT config_sha256 FROM analysers WHERE analyser_id = %s', (seeded['read'],)
        ).fetchone()
        project = seeded['project']
        return {
            'names': names,
            'read_sha': read_sha[0] if read_sha else None,
            'region_box': conn.execute(
                'SELECT detector FROM region_boxes WHERE project_id = %s', (project,)
            ).fetchall(),
            'box_state': conn.execute(
                'SELECT detector FROM box_state WHERE project_id = %s', (project,)
            ).fetchall(),
            'sum_box': conn.execute(
                'SELECT detector, n FROM sum_box WHERE project_id = %s', (project,)
            ).fetchall(),
            'settings': conn.execute(
                'SELECT model_name FROM model_suppression_settings'
            ).fetchall(),
            'serving': conn.execute('SELECT model FROM serving_reports').fetchall(),
            'body': conn.execute(
                'SELECT body, body_sha256 FROM config_revisions WHERE config_id = %s',
                (seeded['doc'],),
            ).fetchone(),
        }


def test_the_upgrade_moves_every_stored_name_and_keeps_the_analyser_ids(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    seeded = _seed(pg_own)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    got = _read_back(pg_own, seeded)
    assert got['names'] == {
        seeded['detector']: NEW_DETECTOR,
        seeded['reader']: NEW_READER,
        seeded['read']: READ_ANALYSER_NAME[
            1
        ],  # 0075 keeps the name; 0076, also at the head, renames it
    }
    assert got['read_sha'] == changes.NEW_READ_SHA
    assert got['region_box'] == [(NEW_DETECTOR,)]
    assert got['box_state'] == [(NEW_DETECTOR,)]
    assert got['sum_box'] == [(NEW_DETECTOR, 3)]
    assert got['settings'] == [(NEW_DETECTOR,)]
    assert got['serving'] == [(NEW_READER,)]
    body, sha = got['body']
    assert body == {'detectors': [{'model': NEW_DETECTOR}], 'text_line_reader_model': NEW_READER}
    assert sha == body_sha256(body)


def test_the_downgrade_restores_the_old_names_and_the_hash(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    seeded = _seed(pg_own)
    before = _read_back(pg_own, seeded)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    _downgrade_to(pg_own, PREVIOUS)

    assert _read_back(pg_own, seeded) == before
