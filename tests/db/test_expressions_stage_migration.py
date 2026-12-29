"""``0089_expressions_stage`` on a real database: stored documents gain the key, the right value, and go back (database
tier, pending the wave run):

``.venv/bin/python -m pytest tests/db/test_expressions_stage_migration.py -m db``

The installed state is the fresh head with ``0089`` taken away by Alembic's downgrade; rows are seeded, the upgrade runs,
and the rows are read back as the owner role.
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

PREVIOUS = '0088_camera_clocks'
LIBRARY = {
    'detect': True, 'pose': False, 'open_vocab': False, 'region': True, 'embed_crops': True,
    'embed_frame': True, 'ocr': True, 'near_duplicates': True, 'signals': True,
    'clustering': True, 'previews': False,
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


def test_a_stored_full_library_gets_the_stage_on_and_the_others_off(pg_own: PgDatabase) -> None:
    pg = pg_own
    _downgrade_to(pg, PREVIOUS)
    full = _project(pg, kind='library', processing={'preset': 'full', 'stages': LIBRARY})
    custom = _project(pg, kind='library', processing={'preset': 'custom', 'stages': LIBRARY})
    workspace = _project(pg, kind='workspace', processing={'preset': 'full', 'stages': LIBRARY})
    never = _project(pg, kind='library', processing=None)
    before = {p: _read(pg, p)[1] for p in (full, custom, workspace, never)}
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert _read(pg, full)[0]['stages']['expressions'] is True
    assert _read(pg, custom)[0]['stages']['expressions'] is False
    assert _read(pg, workspace)[0]['stages']['expressions'] is False
    assert _read(pg, never)[0] is None
    # 0089, 0106 (the face_traits key), 0113 (the classify key) and 0114 (the obb key), the last three also at the
    # head, each raise the settings revision once
    assert _read(pg, full)[1] == before[full] + 4
    assert _read(pg, never)[1] == before[never]


def test_the_upgrade_runs_again_and_changes_nothing(pg_own: PgDatabase) -> None:
    pg = pg_own
    _downgrade_to(pg, PREVIOUS)
    project = _project(pg, kind='library', processing={'preset': 'full', 'stages': LIBRARY})
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    first = _read(pg, project)
    _downgrade_to(pg, PREVIOUS)
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert _read(pg, project)[0] == first[0]


def test_the_downgrade_removes_the_key(pg_own: PgDatabase) -> None:
    pg = pg_own
    project = _project(
        pg,
        kind='library',
        processing={'preset': 'full', 'stages': {**LIBRARY, 'expressions': True}},
    )
    _downgrade_to(pg, PREVIOUS)
    assert 'expressions' not in _read(pg, project)[0]['stages']
