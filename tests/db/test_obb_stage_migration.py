"""``0114_obb_stage_and_column`` on a real database (database tier, pending the wave run): stored documents gain the
``obb`` key, off, and the corner column takes eight values or none.

``.venv/bin/python -m pytest tests/db/test_obb_stage_migration.py -m db``

The installed state is the fresh head with ``0114`` taken away by Alembic's downgrade; rows are seeded, the upgrade
runs, and the rows are read back as the super user. The offline half is
``tests/storage/test_migration_0114_obb_offline.py``.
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

PREVIOUS = '0113_classify_stage'
STAGES = {
    'detect': True, 'pose': False, 'open_vocab': False, 'classify': False, 'region': True, 'embed_crops': True,
    'embed_frame': True, 'expressions': False, 'face_traits': False, 'ocr': True,
    'near_duplicates': True, 'signals': True, 'clustering': True, 'previews': False,
}  # fmt: skip


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _project(pg: PgDatabase, processing: Any) -> uuid.UUID:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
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


def test_a_stored_document_gets_the_stage_off_once_and_the_downgrade_removes_it(
    pg_own: PgDatabase,
) -> None:
    pg = pg_own
    _downgrade_to(pg, PREVIOUS)
    project = _project(pg, {'preset': 'custom', 'stages': STAGES})
    never = _project(pg, None)
    before = {p: _read(pg, p)[1] for p in (project, never)}
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    stored, revision = _read(pg, project)
    assert stored['stages'] == {**STAGES, 'obb': False}
    assert revision == before[project] + 1
    assert _read(pg, never) == (None, before[never])
    migrate.check(pg.settings)
    _downgrade_to(pg, PREVIOUS)
    assert _read(pg, project)[0]['stages'] == STAGES
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        gone = conn.execute(
            'SELECT count(*) FROM information_schema.columns '
            "WHERE table_name = 'detections' AND column_name = 'obb'"
        ).fetchone()
    assert gone == (0,)


def test_the_check_is_validated_and_takes_eight_values_or_none(pg_own: PgDatabase) -> None:
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            "SELECT convalidated, pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_detections_obb'"
        ).fetchone()
        assert row is not None
        validated, definition = row
        verdicts = []
        for values in ([0.0] * 7, [0.0] * 9, [0.0] * 8, None):
            expression = definition.removeprefix('CHECK ')
            verdict = conn.execute(
                f'SELECT {expression} FROM (SELECT %s::real[] AS obb) AS probe',
                (values,),
            ).fetchone()
            assert verdict is not None
            verdicts.append(verdict[0])
    assert validated is True
    assert verdicts == [False, False, True, True]
