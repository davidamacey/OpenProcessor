"""Plans of the copy statements of an erase (lane ER-b; pending the wave run: needs PostgreSQL 18).

A library of 100,000 photos beside a neighbour, and two workspace projects holding about 100,000
``photo_provenance`` rows of kind ``combine`` between them (some cleared, one with a trained model and
2,000 older runs, as :func:`_plan_seed.training_exports` writes it). ``ANALYZE`` runs in the seed and no
planner option is set. ``find_copies`` starts at ``ix_photo_provenance_origin``, both ``clear_origin``
statements at ``uq_photo_provenance_source``, ``models_protecting`` at
``ix_dataset_export_photos_photo_key`` and the preview's one recursive statement at
``ix_photo_state_trashed`` then ``ix_photo_provenance_origin``; none scans ``photo_provenance`` or
``photo_state`` sequentially. Quarantine's held-key read (FX3b) probes ``ix_photos_storage_key``.
"""

from __future__ import annotations

import uuid
from typing import Any

import _library_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, photos_only, training_exports
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos import backup_runs as backup_repo, erasure as repo, erasure_kept as kept_repo
from src.db.repos.training_protection import models_protecting_statement


pytestmark = pytest.mark.db

PER_PROJECT = 50_000
IDS = 500
SLUG = 'src-lib'


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    library = seed.seed_library(conn)
    trained = make_project(conn, f'copy-a-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'copy-b-{uuid.uuid4().hex[:8]}')
    for project in (trained, other):
        photos_only(conn, project, PER_PROJECT)
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
            "origin_image_id) SELECT photo_key, project_id, 'combine', "
            'CASE WHEN photo_key %% 10 = 0 THEN NULL ELSE %s END, '
            'CASE WHEN photo_key %% 10 = 0 THEN NULL ELSE gen_random_uuid() END '
            'FROM photos WHERE project_id = %s ORDER BY photo_key',
            (SLUG, project),
        )
    training_exports(conn, trained, PER_PROJECT)
    analyse(conn, 'photos', 'photo_provenance', 'photo_state')
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s AND photo_key %% 97 = 0 LIMIT %s',
            (trained, IDS),
        )
    ]
    ids = [
        str(r[0])
        for r in conn.execute(
            'SELECT origin_image_id FROM photo_provenance WHERE photo_key = ANY(%s) '
            'AND origin_image_id IS NOT NULL',
            (keys,),
        )
    ]
    return {'library': str(library), 'trained': str(trained), 'keys': keys, 'ids': ids}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'photo_state', 'photo_provenance', 'dataset_exports',
        'dataset_export_photos', 'dataset_imports', 'training_runs', 'models', 'jobs',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def world(pg: Any) -> Any:
    """``(connection, library, trained project, photo keys, origin image ids)``."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            uuid.UUID(handle['library']),
            uuid.UUID(handle['trained']),
            list(handle['keys']),
            [uuid.UUID(i) for i in handle['ids']],
        )


def _plan(conn: Any, statement: Any, params: dict[str, Any] | None = None) -> str:
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    rows = app_explain(conn, 'EXPLAIN ' + str(compiled), params or compiled.params).fetchall()
    return '\n'.join(r[0] for r in rows)


def test_the_copy_lookup_starts_at_the_provenance_origin_index(world: Any) -> None:
    conn, _library, _trained, _keys, ids = world
    plan = _plan(conn, repo._FIND_COPIES, {'slug': SLUG, 'ids': ids})
    assert 'ix_photo_provenance_origin' in plan, plan
    assert 'Seq Scan on photo_provenance' not in plan, plan


def test_both_clear_origin_statements_use_a_provenance_index_and_never_scan_the_table(
    world: Any,
) -> None:
    """The delete starts at ``uq_photo_provenance_source``; the planner starts the update at
    ``ix_photo_provenance_origin`` (the same few rows, found by the erased image ids): both are index
    plans. The card named the unique index for both; this is the observed result for the gate."""
    conn, _library, _trained, keys, ids = world
    params = {'keys': keys, 'slug': SLUG, 'erased': ids}
    drop = _plan(conn, repo._DROP_COLLIDING_ORIGINS, params)
    assert 'uq_photo_provenance_source' in drop, drop
    update = _plan(conn, repo._CLEAR_ORIGINS, params)
    assert 'uq_photo_provenance_source' in update or 'ix_photo_provenance_origin' in update, update
    for plan in (drop, update):
        assert 'Seq Scan on photo_provenance' not in plan, plan


def test_the_protecting_models_read_starts_at_the_photo_key_index(world: Any) -> None:
    conn, _library, trained, keys, _ids = world
    plan = _plan(conn, models_protecting_statement(trained, keys))
    assert 'ix_dataset_export_photos_photo_key' in plan, plan
    assert 'Seq Scan on dataset_export_photos' not in plan, plan


def test_the_previews_set_statement_starts_at_the_trash_and_provenance_indexes(world: Any) -> None:
    conn, library, _trained, _keys, _ids = world
    plan = _plan(
        conn, kept_repo._KEPT_OF_TRASH, {'p': library, 'watermark': '2999-01-01T00:00:00+00'}
    )
    assert 'ix_photo_state_trashed' in plan, plan
    assert 'ix_photo_provenance_origin' in plan, plan
    assert 'ix_dataset_export_photos_photo_key' in plan or 'pk_dataset_export_photos' in plan, plan
    for table in ('photo_state', 'photo_provenance'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_folder_originals_still_held_read_probes_the_storage_key_index_per_project(
    world: Any,
) -> None:
    """Quarantine's deployment-wide check (FX3b B1): one probe of ``ix_photos_storage_key`` per project,
    never a scan of ``photos``."""
    conn, _library, _trained, _keys, _ids = world
    keys = [f'source/photos/trip/{i}.jpg' for i in range(IDS)]
    plan = _plan(conn, kept_repo._SOURCE_KEYS_HELD, {'keys': keys})
    assert 'ix_photos_storage_key' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_backups_held_keys_read_probes_the_storage_key_index_per_project(world: Any) -> None:
    """The backup's presence check names every storage key of a short list across all libraries: the same
    per-project probe of ``ix_photos_storage_key``, never a scan of ``photos``."""
    conn, _library, _trained, _keys, _ids = world
    keys = [f'store/projects/9/originals/aa/{i:064x}' for i in range(IDS)]
    plan = _plan(conn, backup_repo.KEYS_HELD_SQL, {'keys': keys})
    assert 'ix_photos_storage_key' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_merges_kept_elsewhere_read_starts_at_the_provenance_origin_index(world: Any) -> None:
    """The clean-up merge's model check across projects (FX3b F2): one recursive statement per page."""
    conn, library, _trained, _keys, _ids = world
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s LIMIT %s', (library, IDS)
        )
    ]
    plan = _plan(conn, kept_repo._KEPT_ROOTS_OF_KEYS, {'p': library, 'keys': keys})
    assert 'ix_photo_provenance_origin' in plan, plan
    assert 'Seq Scan on photo_provenance' not in plan, plan
