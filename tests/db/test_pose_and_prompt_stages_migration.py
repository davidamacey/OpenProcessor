"""``0078_pose_and_prompt_stages``: the key-point column and its check, the two stored stage keys and
``run_on_ingest`` leaving the open-vocabulary set bodies, upgrade, replay and downgrade (database tier, pending
the wave run):

``.venv/bin/python -m pytest tests/db/test_pose_and_prompt_stages_migration.py -m db``

The installed state is the fresh head with ``0078`` taken away by Alembic's downgrade; rows are seeded, the upgrade
runs, and the rows are read back as the owner role. The offline half (statements, order, hashes) is
``tests/domain/test_pose_and_prompt_stages_revision.py``.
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
from src.db.repos.config_base import body_sha256


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0077_video_processing'
REVISION = '0078_pose_and_prompt_stages'
OLD_LIBRARY = {
    'detect': True, 'region': True, 'embed_crops': True, 'embed_frame': True, 'ocr': True,
    'near_duplicates': True, 'signals': True, 'clustering': True, 'previews': False,
}  # fmt: skip
OLD_WORKSPACE = {**OLD_LIBRARY, 'ocr': False, 'signals': False}


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _project(pg: PgDatabase, *, kind: str, processing: dict[str, Any] | None) -> uuid.UUID:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE projects SET kind = %s WHERE id = %s', (kind, project))
        conn.execute(
            'INSERT INTO project_settings (project_id, updated_by, processing) VALUES (%s, %s, %s)',
            (project, 'test', None if processing is None else json.dumps(processing)),
        )
    return project


def _settings(pg: PgDatabase, project: uuid.UUID) -> tuple[Any, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT processing, revision FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone()
    assert row is not None
    return row


def _set(pg: PgDatabase, project: uuid.UUID, body: dict[str, Any], *, active: bool) -> uuid.UUID:
    """An open-vocabulary set of the project with one revision, activated when ``active``."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (%s, 'open_vocab_set', %s, 1, 'test') RETURNING id",
            (project, f's{uuid.uuid4().hex[:8]}'),
        ).fetchone()
        assert row is not None
        config = row[0]
        conn.execute(
            'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
            "VALUES (%s, 1, %s, %s, 'test')",
            (config, json.dumps(body), body_sha256(body)),
        )
        if active:
            conn.execute(
                'INSERT INTO config_activations (project_id, axis, kind, config_id, revision, '
                "activated_by) VALUES (%s, 'open_vocab', 'open_vocab_set', %s, 1, 'test')",
                (project, config),
            )
    return config


def _body(pg: PgDatabase, config: uuid.UUID) -> tuple[Any, str]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT body, body_sha256 FROM config_revisions WHERE config_id = %s AND revision = 1',
            (config,),
        ).fetchone()
    assert row is not None
    return row


def test_the_stored_documents_gain_both_keys_and_a_set_that_ran_on_ingest_turns_the_stage_on(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    chosen = {**OLD_LIBRARY, 'ocr': False}
    stored = _project(pg_own, kind='library', processing={'preset': 'custom', 'stages': chosen})
    ran = _project(pg_own, kind='library', processing={'preset': 'full', 'stages': OLD_LIBRARY})
    ran_default = _project(pg_own, kind='workspace', processing=None)
    quiet = _project(pg_own, kind='workspace', processing=None)
    inactive = _project(pg_own, kind='library', processing=None)
    _set(pg_own, ran, {'targets': [], 'run_on_ingest': True}, active=True)
    _set(pg_own, ran_default, {'targets': [], 'run_on_ingest': True}, active=True)
    _set(pg_own, quiet, {'targets': [], 'run_on_ingest': False}, active=True)
    _set(pg_own, inactive, {'targets': [], 'run_on_ingest': True}, active=False)
    before = {p: _settings(pg_own, p)[1] for p in (stored, ran, ran_default, quiet, inactive)}

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    processing, revision = _settings(pg_own, stored)
    assert processing == {
        'preset': 'custom',
        # 0089, also at the head, adds the stage to every stored document, off unless its preset is ``full``;
        # 0106 adds ``face_traits``, 0113 ``classify`` and 0114 ``obb``, off
        'stages': {
            **chosen,
            'pose': False,
            'open_vocab': False,
            'expressions': False,
            'face_traits': False,
            'classify': False,
            'obb': False,
        },
    }
    assert (
        revision == before[stored] + 5
    )  # 0078, 0089, 0106, 0113 and 0114 each raise the settings revision once
    processing, _ = _settings(pg_own, ran)
    assert processing['preset'] == 'custom'
    assert processing['stages'] == {
        **OLD_LIBRARY,
        'pose': False,
        'open_vocab': True,
        'expressions': False,
        'face_traits': False,
        'classify': False,
        'obb': False,
    }
    processing, _ = _settings(pg_own, ran_default)
    assert processing['stages'] == {
        **OLD_WORKSPACE,
        'pose': False,
        'open_vocab': True,
        'expressions': False,
        'face_traits': False,
        'classify': False,
        'obb': False,
    }
    # no stored choice and no set that ran on ingest: the project stays on the default
    assert _settings(pg_own, quiet) == (None, before[quiet])
    assert _settings(pg_own, inactive) == (None, before[inactive])
    migrate.check(pg_own.settings)


def test_run_on_ingest_leaves_every_set_body_with_a_new_hash_and_a_replay_changes_nothing(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = _project(pg_own, kind='library', processing=None)
    with_key = _set(pg_own, project, {'targets': [], 'run_on_ingest': True}, active=True)
    without = _set(pg_own, project, {'targets': []}, active=False)
    other = {'targets': [], 'dedup_iou': 0.5}
    kept = _set(pg_own, project, other, active=False)
    hash_before = _body(pg_own, without)[1]

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert _body(pg_own, with_key) == ({'targets': []}, body_sha256({'targets': []}))
    assert _body(pg_own, without)[1] == hash_before
    assert _body(pg_own, kept) == (other, body_sha256(other))
    again = _settings(pg_own, project)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    assert _settings(pg_own, project) == again


def test_the_keypoints_column_takes_triples_and_refuses_any_other_length(
    pg_own: PgDatabase,
) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        columns = conn.execute(
            'SELECT data_type, is_nullable FROM information_schema.columns '
            "WHERE table_name = 'detections' AND column_name = 'keypoints'"
        ).fetchall()
        assert columns == [('ARRAY', 'YES')]
        check = conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_detections_keypoints'"
        ).fetchone()
    assert check is not None
    assert 'cardinality' in check[0]
    assert project


def test_the_downgrade_says_run_on_ingest_again_and_drops_the_keys_and_the_column(
    pg_own: PgDatabase,
) -> None:
    project = _project(
        pg_own,
        kind='library',
        processing={
            'preset': 'custom',
            'stages': {**OLD_LIBRARY, 'pose': False, 'open_vocab': True},
        },
    )
    active = _set(pg_own, project, {'targets': []}, active=True)
    idle = _set(pg_own, project, {'targets': []}, active=False)
    revision_before = _settings(pg_own, project)[1]

    _downgrade_to(pg_own, PREVIOUS)

    assert _body(pg_own, active) == (
        {'targets': [], 'run_on_ingest': True},
        body_sha256({'targets': [], 'run_on_ingest': True}),
    )
    assert _body(pg_own, idle)[0] == {'targets': [], 'run_on_ingest': False}
    processing, revision = _settings(pg_own, project)
    assert processing['stages'] == OLD_LIBRARY
    assert revision == revision_before + 1
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        gone = conn.execute(
            'SELECT count(*) FROM information_schema.columns '
            "WHERE table_name = 'detections' AND column_name = 'keypoints'"
        ).fetchone()
    assert gone == (0,)
