"""``0076_plate_text_names``: the policy table, the closed lists, the ledger kinds and the job kinds move, row-level
security still scopes the renamed table, and the downgrade moves everything back (database tier, pending the
wave run):

``.venv/bin/python -m pytest tests/db/test_plate_text_names_migration.py -m db``

The installed state is the fresh head with ``0076`` taken away by Alembic's downgrade; rows are seeded, the
upgrade runs and the rows are read back as the super user. The drift of the models against the migrated schema
is ``tests/db/test_migrations.py``.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import as_app
from alembic import command
from fixtures.job_rows import make_project

from scripts.db import migrate
from src.db.repos.config_base import body_sha256


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0075_plate_model_names'


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _seed(pg: PgDatabase) -> dict[str, Any]:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO identity_text_policies (project_id, mode, updated_by) VALUES (%s, %s, %s)',
            (project, 'off', 'test'),
        )
        boxes = conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) '
            "VALUES ('identity_text_boxes', 'plate_detector', '1', %s) RETURNING analyser_id",
            ('a' * 64,),
        ).fetchone()
        read = conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) '
            "VALUES ('identity_text_read', 'identity_text_read', '1', %s) RETURNING analyser_id",
            ('b' * 64,),
        ).fetchone()
        assert boxes is not None
        assert read is not None
        photo = conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 40, 30, 1, 'gpu', "
            "'upload', 'photo') RETURNING photo_key",
            (project, uuid.uuid4(), uuid.uuid4().bytes, f'source/{uuid.uuid4().hex}.jpg'),
        ).fetchone()
        assert photo is not None
        for kind, analyser in (('identity_text_boxes', boxes[0]), ('identity_text_read', read[0])):
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "VALUES (%s, %s, %s, %s, 'done')",
                (photo[0], project, kind, analyser),
            )
        purge = conn.execute(
            'INSERT INTO privacy_purges (kind, counts, actor, host) '
            "VALUES ('identity_text', '{}', 'test', 'test') RETURNING id"
        ).fetchone()
        assert purge is not None
        job = conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, params, requested_by, max_queue_wait, '
            "finished_at) VALUES (%s, 'library_identity_text', 'library', 'completed', %s, 'test', "
            "interval '1 day', now()) RETURNING id",
            (project, json.dumps({'include_identity_text': True})),
        ).fetchone()
        assert job is not None
        doc = conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (%s, 'region_profile', %s, 1, 'test') RETURNING id",
            (project, f'plates-{uuid.uuid4().hex[:8]}'),
        ).fetchone()
        assert doc is not None
        body = {'name': 'p', 'identity_text': True, '_identity_text_comment': 'c'}
        conn.execute(
            'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
            "VALUES (%s, 1, %s, %s, 'test')",
            (doc[0], json.dumps(body), body_sha256(body)),
        )
    return {
        'project': project,
        'boxes': boxes[0],
        'read': read[0],
        'photo': photo[0],
        'job': job[0],
        'purge': purge[0],
        'doc': doc[0],
    }


def _read(pg: PgDatabase, seeded: dict[str, Any]) -> dict[str, Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {
            'policy': conn.execute(
                'SELECT plate_mode FROM privacy_policies WHERE project_id = %s',
                (seeded['project'],),
            ).fetchall(),
            'analysers': conn.execute(
                'SELECT analyser_id, kind, name FROM analysers WHERE analyser_id = ANY(%s) '
                'ORDER BY analyser_id',
                ([seeded['boxes'], seeded['read']],),
            ).fetchall(),
            'ledger': conn.execute(
                'SELECT kind, analyser_id FROM analysis_ledger WHERE photo_key = %s ORDER BY kind',
                (seeded['photo'],),
            ).fetchall(),
            'purge': conn.execute(
                'SELECT kind FROM privacy_purges WHERE id = %s', (seeded['purge'],)
            ).fetchall(),
            'job': conn.execute(
                'SELECT kind, params FROM jobs WHERE id = %s', (seeded['job'],)
            ).fetchone(),
            'profile': conn.execute(
                'SELECT body, body_sha256 FROM config_revisions WHERE config_id = %s',
                (seeded['doc'],),
            ).fetchone(),
        }


def test_the_upgrade_renames_the_table_the_kinds_and_the_keys_and_keeps_every_analyser_id(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    seeded = _seed(pg_own)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    got = _read(pg_own, seeded)
    assert got['policy'] == [('off',)]
    assert got['analysers'] == sorted(
        [
            (seeded['boxes'], 'plate_boxes', 'plate_detector'),
            (seeded['read'], 'plate_read', 'plate_read'),
        ]
    )
    assert got['ledger'] == [('plate_boxes', seeded['boxes']), ('plate_read', seeded['read'])]
    assert got['purge'] == [('plate_text',)]
    assert got['job'] == ('library_plates', {'include_plate_text': True})
    body, sha = got['profile']
    assert body == {'name': 'p', 'plate_text': True, '_plate_text_comment': 'c'}
    assert sha == body_sha256(body)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regclass('identity_text_policies')").fetchone() == (None,)
        # at the head (0082 renamed the table again and added the six display actions)
        assert conn.execute("SELECT to_regclass('plate_text_policies')").fetchone() == (None,)
        names = {
            r[0]
            for r in conn.execute(
                "SELECT conname FROM pg_constraint WHERE conrelid = 'privacy_policies'::regclass AND contype <> 'n'"
            )
        }
        assert names == {
            'pk_privacy_policies',
            'fk_privacy_policies_project_id_projects',
            'fk_privacy_policies_updated_by_user_key_users',
            'ck_privacy_policies_plate_mode',
            'ck_privacy_policies_raw_retention_days',
            *(
                f'ck_privacy_policies_{c}'
                for c in (
                    'face_in_app',
                    'face_shares',
                    'face_exports',
                    'plate_in_app',
                    'plate_shares',
                    'plate_exports',
                )
            ),
        }
        policy = conn.execute(
            "SELECT polname FROM pg_policy WHERE polrelid = 'privacy_policies'::regclass"
        ).fetchall()
        assert policy == [('p_privacy_policies_project',)]
        forced = conn.execute(
            "SELECT relforcerowsecurity FROM pg_class WHERE relname = 'privacy_policies'"
        ).fetchone()
        assert forced == (True,)


def test_the_policy_table_still_scopes_by_project_for_the_application_role(
    pg_own: PgDatabase,
) -> None:
    """Row-level security follows the rename: the application role bound to the project reads its row, and
    bound to another project reads none (``tests/db/_app_plan.py``)."""
    _downgrade_to(pg_own, PREVIOUS)
    seeded = _seed(pg_own)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        with as_app(conn, seeded['project']) as app:
            assert app.execute('SELECT plate_mode FROM privacy_policies').fetchall() == [('off',)]
        with as_app(conn, uuid.uuid4()) as app:
            assert app.execute('SELECT plate_mode FROM privacy_policies').fetchall() == []


def test_the_downgrade_restores_every_old_name(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    seeded = _seed(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        before = conn.execute('SELECT count(*) FROM identity_text_policies').fetchone()

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    _downgrade_to(pg_own, PREVIOUS)

    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute('SELECT count(*) FROM identity_text_policies').fetchone() == before
        assert conn.execute("SELECT to_regclass('plate_text_policies')").fetchone() == (None,)
        kinds = conn.execute(
            'SELECT kind FROM analysis_ledger WHERE photo_key = %s ORDER BY kind',
            (seeded['photo'],),
        ).fetchall()
        assert kinds == [('identity_text_boxes',), ('identity_text_read',)]
        job = conn.execute(
            'SELECT kind, params FROM jobs WHERE id = %s', (seeded['job'],)
        ).fetchone()
        assert job == ('library_identity_text', {'include_identity_text': True})
