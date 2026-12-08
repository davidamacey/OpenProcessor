"""``0047_colour_strengths`` on an install at ``0046_phone_marks_photo_content``: the old colours go, nothing else does.

The installed state is the fresh head with ``0047`` taken away by Alembic's downgrade; the shape that leaves (the
array column, its GIN index, the definer function, no ``photo_colours``) is read from the catalogue before any row
goes in, so a downgrade that did not restore it cannot make the test pass. A photo's colours were stored by the old
rule as indexes in the array; after the upgrade no colour is carried over (the old and the new rule are never mixed):
every signals row is ``colours_read = false``, ``photo_colours`` is empty, and a re-ingest fills it. Upgraded, the
catalogue equals a fresh head's.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from alembic.script import ScriptDirectory
from fixtures.job_rows import make_project
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0046_phone_marks_photo_content'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()
"""The script head: the upgrade ends at whatever revision is newest, not at the one this file tests."""


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _scalar(conn: psycopg.Connection[Any], query: str, params: tuple[Any, ...] = ()) -> Any:
    row = conn.execute(query, params).fetchone()
    assert row is not None
    return row[0]


def _columns(conn: psycopg.Connection[Any], table: str) -> list[str]:
    rows = conn.execute(
        'SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 '
        'AND NOT attisdropped ORDER BY attnum',
        (table,),
    ).fetchall()
    return [r[0] for r in rows]


def _photo(conn: psycopg.Connection[Any], project: uuid.UUID, n: int) -> int:
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
        "height, frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', "
        "'test')",
        (project, uuid.uuid4(), bytes([60 + n]) * 16, f'source/colour{n}.jpg'),
    )
    return int(
        _scalar(
            conn,
            'SELECT max(photo_key) FROM photos WHERE storage_key = %s',
            (f'source/colour{n}.jpg',),
        )
    )


def _seed(pg: PgDatabase) -> list[int]:
    """Two photos with colours stored by the old rule and one with none counted (the state at ``0046``);
    returns their keys."""
    project = make_project(pg)
    keys: list[int] = []
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('signals', "
            "'colour-upgrade', '1', %s) ON CONFLICT DO NOTHING",
            ('d' * 64,),
        )
        analyser = _scalar(conn, "SELECT analyser_id FROM analysers WHERE name = 'colour-upgrade'")
        for n, stored in enumerate(([3, 7], [2], None)):
            key = _photo(conn, project, n)
            conn.execute(
                'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, colours) '
                'VALUES (%s, %s, %s, 30, %s)',
                (key, project, analyser, stored),
            )
            keys.append(key)
    return keys


def test_the_installed_shape_has_the_array_its_index_and_function_and_no_colour_table(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert _scalar(conn, "SELECT to_regclass('public.photo_colours') IS NULL")
        columns = _columns(conn, 'photo_signals')
        assert 'colours' in columns
        assert 'colours_read' not in columns
        assert _scalar(conn, "SELECT to_regclass('public.ix_photo_signals_colours') IS NOT NULL")
        assert _scalar(
            conn, "SELECT to_regprocedure('public.op_photos_with_colours(smallint[])') IS NOT NULL"
        )


def test_the_upgrade_drops_the_old_colours_and_reads_every_photo_as_not_read(
    pg_own: PgDatabase,
) -> None:
    fresh = catalogue(pg_own)
    _downgrade_to(pg_own, PREVIOUS)
    keys = _seed(pg_own)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert migrate.current(pg_own.settings) == HEAD
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        columns = _columns(conn, 'photo_signals')
        assert 'colours' not in columns
        assert columns[-1] == 'colours_read'
        rows = conn.execute(
            'SELECT photo_key, colours_read, sharpness FROM photo_signals WHERE photo_key = ANY(%s)',
            (keys,),
        ).fetchall()
        assert sorted(rows) == sorted((k, False, 30.0) for k in keys)
        assert _scalar(conn, 'SELECT count(*) FROM photo_colours') == 0
        assert _scalar(
            conn, "SELECT to_regprocedure('public.op_photos_with_colours(smallint[])') IS NULL"
        )
        assert _scalar(conn, "SELECT to_regclass('public.ix_photo_signals_colours') IS NULL")
        predicate = _scalar(
            conn,
            'SELECT pg_get_expr(indpred, indrelid) FROM pg_index '
            "WHERE indexrelid = 'public.ix_photo_signals_no_colours'::regclass",
        )
        assert predicate == '(NOT colours_read)'  # pg_get_expr parenthesises a negation
    after = catalogue(pg_own)
    for kind in CATALOGUE:
        assert sorted(set(fresh[kind]) ^ set(after[kind]), key=repr) == [], kind
    migrate.check(pg_own.settings)


def test_a_photo_delete_takes_its_colour_rows_with_it(pg_own: PgDatabase) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        key = _photo(conn, project, 9)
        conn.execute(
            'INSERT INTO photo_colours (project_id, photo_key, colour, strength) '
            'VALUES (%s, %s, 3, 0.5), (%s, %s, 7, 0.25)',
            (project, key, project, key),
        )
        assert _scalar(conn, 'SELECT count(*) FROM photo_colours WHERE photo_key = %s', (key,)) == 2
        conn.execute('DELETE FROM photos WHERE photo_key = %s', (key,))
        assert _scalar(conn, 'SELECT count(*) FROM photo_colours WHERE photo_key = %s', (key,)) == 0


def test_the_downgrade_gives_back_the_array_and_the_function(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert 'colours' in _columns(conn, 'photo_signals')
        assert _scalar(conn, "SELECT to_regclass('public.photo_colours') IS NULL")
        assert _scalar(
            conn, "SELECT to_regprocedure('public.op_photos_with_colours(smallint[])') IS NOT NULL"
        )
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
