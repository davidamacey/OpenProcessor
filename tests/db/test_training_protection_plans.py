"""Plans of the training-protection reads at library size (pending the wave run: needs PostgreSQL 18).

A project of 100,000 photos beside another project's rows, one export holding every photo, a training
run over it, a model of origin ``trained``, two thousand older runs with models of their own and
100 imports of about 400 photos. ``ANALYZE`` runs in
the seed and no planner option is set. Each read starts at the index its design names and holds no
sequential scan of ``dataset_export_photos`` or ``photo_provenance``.

``ix_models_training_run_id`` is not asserted: ``models`` holds a few thousand rows here, and a hash join over
its sequential scan is cheaper than a probe per photo (the plan is an open item for the gate; a deployment's
``models`` is smaller still). An import of about a thousand photos or more against an export of the whole
library is read by a hash join over the export's photo list, which is the right plan for that size.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import NEIGHBOUR_ROWS, ROWS, analyse, library, neighbour, training_exports
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from src.db.models.photos import Photo
from src.db.repos.training_protection import (
    models_protecting_import_statement,
    models_protecting_statement,
)
from src.db.repos.upserts import any_of


pytestmark = pytest.mark.db

IDS = 500


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'prot-{uuid.uuid4().hex[:8]}')
    library(conn, project, ROWS)
    _export, import_id = training_exports(conn, project, ROWS)
    other = neighbour(conn)
    training_exports(conn, other, NEIGHBOUR_ROWS)
    analyse(conn, 'photos', 'items')
    return {'project': str(project), 'import_id': str(import_id)}


PG_SEED = Seed(_seed, defer_foreign_keys=('photos', 'items', 'item_state'))


@pytest.fixture(scope='module')
def world(pg: Any) -> Any:
    """``(connection, project, import id)``; the neighbour has its own export, run and model."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['import_id'])


def _plan(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    rows = app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params).fetchall()
    return '\n'.join(r[0] for r in rows)


def _keys(conn: Any, project: uuid.UUID) -> list[int]:
    rows = conn.execute(
        'SELECT photo_key FROM photos WHERE project_id = %s AND photo_key %% 97 = 0 LIMIT %s',
        (project, IDS),
    )
    return [r[0] for r in rows]


def test_the_image_id_to_key_read_uses_the_unique_index(world: Any) -> None:
    conn, project, _ = world
    rows = conn.execute(
        'SELECT image_id FROM photos WHERE project_id = %s LIMIT %s', (project, IDS)
    )
    wanted = [r[0] for r in rows]
    plan = _plan(
        conn,
        select(Photo.image_id, Photo.photo_key).where(
            Photo.project_id == project, any_of(Photo.image_id, wanted)
        ),
    )
    assert 'uq_photos_image_id' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_protecting_models_read_starts_at_the_photo_key_index(world: Any) -> None:
    conn, project, _ = world
    plan = _plan(conn, models_protecting_statement(project, _keys(conn, project)))
    assert 'ix_dataset_export_photos_photo_key' in plan, plan
    assert 'ix_training_runs_dataset_export_id' in plan, plan
    assert 'Seq Scan on dataset_export_photos' not in plan, plan


def test_the_import_protection_read_starts_at_the_import_index(world: Any) -> None:
    conn, project, import_id = world
    plan = _plan(conn, models_protecting_import_statement(project, import_id))
    assert 'ix_photo_provenance_import_id' in plan or 'ix_photo_provenance_import_walk' in plan, (
        plan
    )
    assert 'ix_training_runs_dataset_export_id' in plan, plan
    assert 'Seq Scan on dataset_export_photos' not in plan, plan
    assert 'Seq Scan on photo_provenance' not in plan, plan
