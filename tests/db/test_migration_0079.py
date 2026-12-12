"""``0079_plate_lookalike_keys`` on an install at ``0078_video_track_vectors``, up and down (pending the wave run: needs
PostgreSQL 18).

The installed state is the head with ``0080`` and ``0079`` taken away by Alembic's downgrade: the text copies hold the
strict folds, the function and the index are gone. Upgraded again every copy holds keys (``folds`` and ``del_keys``),
``box_state`` is exactly as it was, the index is valid, the SQL twin equals ``lookalike_key`` on every input tried, the
migration role and the application role may call the function and the public may not; the downgrade rebuilds the strict
folds exactly.
"""

from __future__ import annotations

import random
import string
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _item_read_support import new_project, seed_items
from alembic import command

from scripts.db import migrate
from src.config.library_plates import PLATE_LOOKALIKES
from src.db.migrations.schema_0079 import changes
from src.domain.region_text import lookalike_key


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0078_video_track_vectors'
PLATES = ['ABD123', 'XYZ789 QRS456', 'KX7', 'OQDIZSGB', 'A8C1O2']


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _seed(pg: PgDatabase) -> uuid.UUID:
    """One item per text of :data:`PLATES`, a box for every token, and the copy as the old writer made it."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(PLATES))
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, folds in zip(keys, PLATES, strict=True):
            for ordinal, fold in enumerate(folds.split()):
                conn.execute(
                    'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, '
                    "text, text_fold, ordinal) VALUES (%s, %s, %s, '{0.1,0.1,0.2,0.3}', 'accepted', 0.9, "
                    "'plate_detector', %s, %s, %s)",
                    (project, key, f'b{ordinal}', fold, fold, ordinal),
                )
    with psycopg.connect(pg.conninfo('app')) as app:
        app.execute("SELECT set_config('op.scope', 'project', true)")
        app.execute("SELECT set_config('op.project_id', %s, true)", (str(project),))
        app.execute('SELECT txt.put_box_text(%s, %s)', (keys, PLATES))
        app.commit()
    return project


def _read(pg: PgDatabase, project: uuid.UUID) -> tuple[list[Any], list[Any]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        copies = conn.execute(
            'SELECT item_key, folds, del_keys FROM txt.item_box_text WHERE project_id = %s ORDER BY item_key',
            (project,),
        ).fetchall()
        boxes = conn.execute(
            'SELECT item_key, box_id, text_fold FROM box_state WHERE project_id = %s ORDER BY item_key, box_id',
            (project,),
        ).fetchall()
    return copies, boxes


def test_the_upgrade_turns_the_copies_into_keys_and_leaves_box_state_and_the_downgrade_is_exact(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = _seed(pg_own)
    strict_copies, boxes_before = _read(pg_own, project)
    assert [c[1] for c in strict_copies] == PLATES

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    copies, boxes_after = _read(pg_own, project)
    assert boxes_after == boxes_before  # the strict folds, the entries, never change
    assert [c[1] for c in copies] == [lookalike_key(p) for p in PLATES]
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        for _, folds, del_keys in copies:
            expected = seed.scalar(conn, 'SELECT txt.deletion_keys(%s, 2)', (folds,))
            assert del_keys == expected
        index = conn.execute(
            'SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid '
            "WHERE c.relname = 'ix_box_state_text_key'"
        ).fetchone()
        assert index == (True,)

    _downgrade_to(pg_own, PREVIOUS)

    copies_down, boxes_down = _read(pg_own, project)
    assert copies_down == strict_copies  # exact: rebuilt from the unchanged box_state.text_fold
    assert boxes_down == boxes_before
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regprocedure('txt.lookalike_key(text)')").fetchone() == (
            None,
        )
        assert conn.execute("SELECT to_regclass('ix_box_state_text_key')").fetchone() == (None,)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)


def test_a_rerun_of_the_refresh_changes_nothing_and_a_small_chunk_walks_every_row(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=7)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        conn.execute('SET ROLE op_text_owner')
        conn.execute(
            'INSERT INTO txt.item_box_text (item_key, project_id, folds) '
            'SELECT k, %s, %s FROM unnest(%s::bigint[]) AS k',
            (project, 'ABD123 OQ', keys),
        )
        conn.execute(changes.refresh_sql(2))
        once = conn.execute(
            'SELECT folds, del_keys FROM txt.item_box_text WHERE project_id = %s', (project,)
        ).fetchall()
        conn.execute(changes.refresh_sql(2))
        twice = conn.execute(
            'SELECT folds, del_keys FROM txt.item_box_text WHERE project_id = %s', (project,)
        ).fetchall()
        conn.execute('RESET ROLE')
    assert {r[0] for r in once} == {'A80123 00'}
    assert twice == once


def test_the_sql_twin_equals_the_python_key_on_fixtures_and_on_generated_strings(
    pg: PgDatabase,
) -> None:
    rng = random.Random(79)
    alphabet = string.ascii_uppercase + string.digits + 'ÄÖÜß'
    samples = [
        '',
        *PLATES,
        ''.join(PLATE_LOOKALIKES),
        *(''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 14))) for _ in range(300)),
    ]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT s, txt.lookalike_key(s) FROM unnest(%s::text[]) AS s', (samples,)
        ).fetchall()
        assert conn.execute('SELECT txt.lookalike_key(NULL)').fetchone() == (None,)
    assert [(s, lookalike_key(s)) for s in samples] == rows


def test_the_function_is_immutable_strict_pure_and_callable_by_the_roles_that_need_it(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT provolatile, proisstrict, proparallel, proleakproof, prosecdef FROM pg_proc '
            "WHERE oid = 'txt.lookalike_key(text)'::regprocedure"
        ).fetchone()
        assert row is not None
        volatility, strict, safe, leakproof, definer = row
        assert (volatility, strict, safe, definer) == ('i', True, 's', False)
        assert (
            leakproof is False
        )  # only a superuser may set it: row security keeps the key off an index condition
        for role in (pg.settings.app_user, pg.settings.owner_user):
            assert conn.execute(
                "SELECT has_function_privilege(%s, 'txt.lookalike_key(text)', 'EXECUTE')", (role,)
            ).fetchone() == (True,)
        assert conn.execute(
            "SELECT has_function_privilege('public', 'txt.lookalike_key(text)', 'EXECUTE')"
        ).fetchone() == (False,)
