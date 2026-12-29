"""``0106_face_traits_stage`` on a real database: stored documents gain the key, off, and go back (database tier,
pending the wave run):

``.venv/bin/python -m pytest tests/db/test_face_traits_stage_migration.py -m db``

The installed state is the fresh head with ``0106`` taken away by Alembic's downgrade; rows are seeded, the upgrade
runs, and the rows are read back as the super user.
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


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0102_photo_machine_captions'
STAGES = {
    'detect': True, 'pose': False, 'open_vocab': False, 'region': True, 'embed_crops': True,
    'embed_frame': True, 'expressions': False, 'ocr': True, 'near_duplicates': True,
    'signals': True, 'clustering': True, 'previews': False,
}  # fmt: skip


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _project(pg: PgDatabase, *, kind: str, processing: Any) -> uuid.UUID:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE projects SET kind = %s WHERE id = %s', (kind, project))
        conn.execute(
            'INSERT INTO project_settings (project_id, updated_by, processing) VALUES (%s, %s, %s)',
            (project, 'test', None if processing is None else json.dumps(processing)),
        )
    return project


def _read(pg: PgDatabase, project: uuid.UUID) -> tuple[Any, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT processing, revision FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone()
    assert row is not None
    return row


def test_every_stored_document_gets_the_stage_off_and_a_row_with_none_is_left_alone(
    pg_own: PgDatabase,
) -> None:
    pg = pg_own
    _downgrade_to(pg, PREVIOUS)
    library = _project(pg, kind='library', processing={'preset': 'full', 'stages': STAGES})
    workspace = _project(pg, kind='workspace', processing={'preset': 'custom', 'stages': STAGES})
    never = _project(pg, kind='library', processing=None)
    before = {p: _read(pg, p)[1] for p in (library, workspace, never)}
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    for project in (library, workspace):
        stored, revision = _read(pg, project)
        assert stored['stages']['face_traits'] is False
        # 0106, 0113 (the classify key) and 0114 (the obb key), the last two also at the head, each raise the
        # settings revision once
        assert revision == before[project] + 3
    assert _read(pg, never) == (None, before[never])


def test_the_upgrade_runs_again_and_changes_nothing_then_the_downgrade_removes_the_key(
    pg_own: PgDatabase,
) -> None:
    pg = pg_own
    _downgrade_to(pg, PREVIOUS)
    project = _project(pg, kind='workspace', processing={'preset': 'custom', 'stages': STAGES})
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    first = _read(pg, project)
    _downgrade_to(pg, PREVIOUS)
    assert 'face_traits' not in _read(pg, project)[0]['stages']
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    again = _read(pg, project)
    assert again[0] == first[0]
