"""``0051_knowledge_graph`` on an install at ``0050_ingest_source_errors_index`` (pending the wave run: needs PostgreSQL 18).

The installed state is the fresh head with ``0051`` taken away by Alembic's downgrade; its shape (no graph tables,
no definer function, the old closed lists, no ``away_evidence``) is read from the catalogue before any row goes in,
so a downgrade that did not restore it cannot make the test pass. Upgraded, the catalogue equals a fresh head's.
The graph is derived, so nothing is filled: rows that were there stay, and the new kinds are accepted.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import as_app
from alembic import command
from alembic.script import ScriptDirectory
from fixtures.job_rows import make_project
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0050_ingest_source_errors_index'
HEAD = ScriptDirectory.from_config(migrate.alembic_config()).get_current_head()
"""The script head: the upgrade ends at whatever revision is newest, not at the one this file tests."""
GRAPH_TABLES = ('entity_relations', 'place_details', 'group_details', 'holiday_details')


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


def _analyser(conn: psycopg.Connection[Any], kind: str = 'events') -> int:
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'ON CONFLICT DO NOTHING',
        (kind, f'graph-upgrade-{kind}', '1', 'e' * 64),
    )
    return int(
        _scalar(
            conn, 'SELECT analyser_id FROM analysers WHERE name = %s', (f'graph-upgrade-{kind}',)
        )
    )


def _entity(conn: psycopg.Connection[Any], project: uuid.UUID, kind: str, analyser: int) -> int:
    return int(
        _scalar(
            conn,
            'INSERT INTO entities (project_id, kind, analyser_id, machine_name) '
            'VALUES (%s, %s, %s, %s) RETURNING entity_key',
            (project, kind, analyser, f'{kind}-{uuid.uuid4().hex[:6]}'),
        )
    )


def _relation(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    src: int,
    dst: int,
    analyser: int,
    support: list[int],
    relation: str = 'present_at',
) -> None:
    conn.execute(
        'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, support, '
        'analyser_id, built_on) VALUES (%s, %s, %s, %s, 0.5, %s, %s, current_date)',
        (project, src, relation, dst, support, analyser),
    )


def test_the_installed_shape_has_no_graph_tables_function_or_column(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        for table in GRAPH_TABLES:
            assert _scalar(conn, 'SELECT to_regclass(%s) IS NULL', (f'public.{table}',)), table
        assert _scalar(
            conn, "SELECT to_regprocedure('public.op_relations_touching(text, bigint[])') IS NULL"
        )
        assert _scalar(conn, "SELECT to_regclass('public.ix_photo_state_located_taken') IS NULL")
        assert not _scalar(
            conn,
            "SELECT EXISTS (SELECT 1 FROM pg_attribute WHERE attrelid = 'event_details'::regclass "
            "AND attname = 'away_evidence' AND NOT attisdropped)",
        )
        project = make_project(pg_own)
        analyser = _analyser(conn)
        with pytest.raises(psycopg.errors.CheckViolation):
            _entity(conn, project, 'holiday', analyser)


def test_the_upgrade_keeps_every_row_accepts_the_new_kinds_and_equals_a_fresh_head(
    pg: PgDatabase, pg_own: PgDatabase
) -> None:
    fresh = catalogue(pg)
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        person = _entity(conn, project, 'person', analyser)
        event = _entity(conn, project, 'event', analyser)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert migrate.current(pg_own.settings) == HEAD
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert (
            _scalar(
                conn, 'SELECT count(*) FROM entities WHERE entity_key = ANY(%s)', ([person, event],)
            )
            == 2
        )
        for kind in ('frequent_place', 'social_group', 'holiday'):
            _entity(conn, project, kind, analyser)
        graph = _analyser(conn, 'graph')
        assert graph > 0
        for table in GRAPH_TABLES:
            assert _scalar(conn, f'SELECT count(*) FROM {table}') == 0
    after = catalogue(pg_own)
    for kind in CATALOGUE:
        assert sorted(set(fresh[kind]) ^ set(after[kind]), key=repr) == [], kind
    migrate.check(pg_own.settings)


def test_deleting_an_entity_takes_the_relations_at_both_ends_and_its_details(
    pg_own: PgDatabase,
) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        person, other, event = (
            _entity(conn, project, k, analyser) for k in ('person', 'person', 'event')
        )
        _relation(conn, project, person, event, analyser, [event])
        _relation(conn, project, other, event, analyser, [event])
        _relation(conn, project, person, other, analyser, [event], 'with')
        _relation(conn, project, other, person, analyser, [event], 'with')
        holiday = _entity(conn, project, 'holiday', analyser)
        conn.execute(
            'INSERT INTO holiday_details (entity_key, project_id, analyser_id, holiday_key, country_code) '
            "VALUES (%s, %s, %s, 'holiday:PT:easter', 'PT')",
            (holiday, project, analyser),
        )
        assert (
            _scalar(conn, 'SELECT count(*) FROM entity_relations WHERE project_id = %s', (project,))
            == 4
        )
        conn.execute('DELETE FROM entities WHERE entity_key = %s', (person,))
        remaining = conn.execute(
            'SELECT src_key, dst_key FROM entity_relations WHERE project_id = %s', (project,)
        ).fetchall()
        assert remaining == [(other, event)]
        conn.execute('DELETE FROM entities WHERE entity_key = %s', (holiday,))
        assert (
            _scalar(conn, 'SELECT count(*) FROM holiday_details WHERE project_id = %s', (project,))
            == 0
        )


def test_a_relation_refuses_itself_an_unknown_name_a_negative_count_and_a_missing_analyser(
    pg_own: PgDatabase,
) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        a, b = (_entity(conn, project, 'person', analyser) for _ in range(2))
        with pytest.raises(psycopg.errors.CheckViolation):
            _relation(conn, project, a, a, analyser, [])
        with pytest.raises(psycopg.errors.CheckViolation):
            _relation(conn, project, a, b, analyser, [], 'friend_of')
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(
                'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, n_days, '
                "analyser_id, built_on) VALUES (%s, %s, 'with', %s, 1, -1, %s, current_date)",
                (project, a, b, analyser),
            )
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            _relation(conn, project, a, b, analyser + 10_000, [])


def test_the_definer_function_answers_the_bound_projects_relations_only(pg_own: PgDatabase) -> None:
    mine, theirs = make_project(pg_own), make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        events = [_entity(conn, mine, 'event', analyser) for _ in range(3)]
        persons = [_entity(conn, mine, 'person', analyser) for _ in range(2)]
        their_event = _entity(conn, theirs, 'event', analyser)
        their_person = _entity(conn, theirs, 'person', analyser)
        _relation(conn, mine, persons[0], events[0], analyser, [events[0]])
        _relation(conn, mine, persons[1], events[1], analyser, [events[1]])
        _relation(conn, mine, persons[0], persons[1], analyser, [events[0], events[2]], 'with')
        _relation(conn, theirs, their_person, their_event, analyser, [events[0]])
        with as_app(conn, mine) as app:
            touched = app.execute(
                'SELECT src_key, dst_key FROM public.op_relations_touching(%s, %s)',
                ('present_at', [events[0], events[2]]),
            ).fetchall()
            both = app.execute(
                'SELECT src_key, dst_key FROM public.op_relations_touching(%s, %s) ORDER BY 1, 2',
                ('with', [events[2]]),
            ).fetchall()
            none = app.execute(
                'SELECT count(*) FROM public.op_relations_touching(%s, %s)', ('present_at', [])
            ).fetchone()
        assert touched == [(persons[0], events[0])]
        assert both == [(persons[0], persons[1])]
        assert none == (0,)
        with pytest.raises(psycopg.Error), as_app(conn) as deployment:
            deployment.execute(
                'SELECT * FROM public.op_relations_touching(%s, %s)', ('present_at', [events[0]])
            )


def test_the_application_role_sees_only_its_own_projects_graph(pg_own: PgDatabase) -> None:
    mine, theirs = make_project(pg_own), make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        a, b = (_entity(conn, mine, 'person', analyser) for _ in range(2))
        c, d = (_entity(conn, theirs, 'person', analyser) for _ in range(2))
        _relation(conn, mine, a, b, analyser, [], 'with')
        _relation(conn, theirs, c, d, analyser, [], 'with')
        with as_app(conn, mine) as app:
            rows = app.execute('SELECT src_key, dst_key FROM entity_relations').fetchall()
        assert rows == [(a, b)]
        with as_app(conn, mine) as app, pytest.raises(psycopg.errors.InsufficientPrivilege):
            app.execute(
                'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, '
                "analyser_id, built_on) VALUES (%s, %s, 'with', %s, 1, %s, current_date)",
                (theirs, c, d, analyser),
            )


def test_the_downgrade_removes_the_new_kinds_and_puts_the_old_lists_back(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        analyser = _analyser(conn)
        person = _entity(conn, project, 'person', analyser)
        _entity(conn, project, 'social_group', analyser)
        _entity(conn, project, 'frequent_place', analyser)
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        kinds = {
            r[0]
            for r in conn.execute('SELECT kind FROM entities WHERE project_id = %s', (project,))
        }
        assert kinds == {'person'}
        assert _scalar(conn, 'SELECT count(*) FROM entities WHERE entity_key = %s', (person,)) == 1
        for table in GRAPH_TABLES:
            assert _scalar(conn, 'SELECT to_regclass(%s) IS NULL', (f'public.{table}',)), table
        assert _scalar(conn, "SELECT to_regclass('public.ix_photo_state_located_taken') IS NULL")
        with pytest.raises(psycopg.errors.CheckViolation):
            _entity(conn, project, 'holiday', analyser)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
