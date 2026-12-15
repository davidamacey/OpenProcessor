"""Revision 0026_memories_calendar on a real PostgreSQL: policies, checks, keys, cascades and the round trip.

The catalogue comparisons (tables, keys, indexes, policies, foreign keys) are in ``test_schema_matches_plan.py``
and ``test_storage_schema_matches_plan.py``; the migrate and drift checks are in ``test_migrations.py``. This
file proves the policy refuses another project's rows, each check refuses a bad value, the unique key refuses a
second album of one entry, a delete cascades or sets null as planned, and up, down, up leaves the same schema.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import _memories8_plan as plan
import psycopg
import pytest
from _research_seed import make_project
from _storage_seed import photo
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

BASE_HEAD = '0025_gpu_devices_by_host'


@pytest.fixture(scope='module')
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        yield connection


@pytest.fixture(scope='module')
def world(pg: PgDatabase, conn) -> dict[str, Any]:
    project = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'm8-{uuid.uuid4().hex[:8]}')
    analyser = conn.execute(
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('memories', 'm8', '1', %s) "
        'RETURNING analyser_id',
        ('0' * 64,),
    ).fetchone()[0]
    return {'a': project, 'b': other, 'analyser': analyser}


def _entity(conn, project: uuid.UUID, kind: str) -> int:
    return conn.execute(
        'INSERT INTO entities (project_id, kind) VALUES (%s, %s) RETURNING entity_key',
        (project, kind),
    ).fetchone()[0]


def _state(conn, project: uuid.UUID, entity: int, kind: str, **columns: Any) -> None:
    names = ['entity_key', 'project_id', 'kind', 'state', 'revision', 'updated_at', *columns]
    marks = ['%s', '%s', '%s', "'active'", '0', 'now()', *(['%s'] * len(columns))]
    conn.execute(
        f'INSERT INTO entity_state ({", ".join(names)}) VALUES ({", ".join(marks)})',  # nosec B608
        (entity, project, kind, *columns.values()),
    )


def _album(conn, project: uuid.UUID, **columns: Any) -> int:
    base = {'title': 't', 'kind': 'smart_album', 'rule': '{}', 'rule_version': 1, 'revision': 1}
    values = {**base, **columns}
    return conn.execute(
        f'INSERT INTO smart_albums (project_id, {", ".join(values)}) '  # nosec B608
        f'VALUES (%s, {", ".join(["%s"] * len(values))}) RETURNING smart_album_key',
        (project, *values.values()),
    ).fetchone()[0]


def _calendar_event(conn, project: uuid.UUID) -> tuple[int, int]:
    account = conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status) '
        "VALUES (%s, 'ics_file', 'a', 'active') RETURNING account_key",
        (project,),
    ).fetchone()[0]
    source = conn.execute(
        'INSERT INTO calendar_sources (project_id, account_key, external_id, title, time_zone) '
        "VALUES (%s, %s, %s, 't', 'UTC') RETURNING source_key",
        (project, account, f'c-{uuid.uuid4().hex[:6]}'),
    ).fetchone()[0]
    event = conn.execute(
        'INSERT INTO calendar_events (project_id, source_key, external_id, summary, time_zone, '
        "event_type, status, visibility, updated_at, start_at) VALUES (%s, %s, 'e', 'x', 'UTC', "
        "'default', 'confirmed', 'default', now(), now()) RETURNING calendar_event_key",
        (project, source),
    ).fetchone()[0]
    return source, event


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_another_projects_rows_are_refused_and_never_seen(
    pg: PgDatabase, world, table: str
) -> None:
    with psycopg.connect(pg.conninfo('app')) as app:
        app.execute("SELECT set_config('op.scope', 'project', true)")
        app.execute("SELECT set_config('op.project_id', %s, true)", (str(world['b']),))
        assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)  # nosec B608
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute(f'INSERT INTO {table} (project_id) VALUES (%s)', (world['a'],))  # nosec B608


@pytest.mark.parametrize(
    ('month', 'day', 'year'),
    [(13, 1, None), (0, 1, None), (1, 32, None), (1, 0, None), (None, 5, None), (5, None, None),
     (1, 1, 1849), (1, 1, 2201)],
)  # fmt: skip
def test_a_birth_date_the_checks_refuse_is_refused(conn, world, month, day, year) -> None:
    person = _entity(conn, world['a'], 'person')
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, birth_year) '
            'VALUES (%s, %s, %s, %s, %s)',
            (person, world['a'], month, day, year),
        )


def test_a_birth_date_with_or_without_a_year_and_a_missing_one_are_stored(conn, world) -> None:
    for month, day, year in ((2, 29, None), (12, 31, 2200), (1, 1, 1850), (None, None, None)):
        person = _entity(conn, world['a'], 'person')
        stored = conn.execute(
            'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, birth_year) '
            'VALUES (%s, %s, %s, %s, %s) RETURNING birth_month, birth_day, birth_year',
            (person, world['a'], month, day, year),
        ).fetchone()
        assert stored == (month, day, year)


def test_a_score_below_one_half_for_the_auto_accept_is_refused(conn, world) -> None:
    source, _ = _calendar_event(conn, world['a'])
    for bad in (0.2, 0.49, 1.01):
        with pytest.raises(errors.CheckViolation):
            conn.execute(
                'UPDATE calendar_sources SET auto_accept_min_score = %s WHERE source_key = %s',
                (bad, source),
            )
    for good in (None, 0.5, 1):
        conn.execute(
            'UPDATE calendar_sources SET auto_accept_min_score = %s WHERE source_key = %s',
            (good, source),
        )


@pytest.mark.parametrize(
    ('column', 'value'),
    [('auto_album_min_photos', 0), ('trust_offer_dismissed', 'x')],
)
def test_the_other_calendar_source_checks_refuse_a_bad_value(conn, world, column, value) -> None:
    source, _ = _calendar_event(conn, world['a'])
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            f'UPDATE calendar_sources SET {column} = %s WHERE source_key = %s',  # nosec B608
            (value, source),
        )


def test_a_match_is_decided_by_a_person_or_automatically_and_by_nothing_else(conn, world) -> None:
    _, event = _calendar_event(conn, world['a'])
    entity = _entity(conn, world['a'], 'event')
    insert = (
        'INSERT INTO calendar_matches (project_id, calendar_event_key, event_entity_key, score, '
        "reasons, state, decided_by) VALUES (%s, %s, %s, 0.9, '[]', 'accepted', %s)"
    )
    with pytest.raises(errors.CheckViolation):
        conn.execute(insert, (world['a'], event, entity, 'x'))
    conn.execute(insert, (world['a'], event, entity, 'auto'))


def test_a_memory_stage_is_draft_or_ready_and_an_old_row_reads_ready(conn, world) -> None:
    entity = _entity(conn, world['a'], 'memory')
    columns = (
        'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
        "title_source, reasons, generator_version, analyser_id{extra}) VALUES (%s, %s, '{kind}', "
        "DATE '2020-01-01', DATE '2020-01-02', 1, 'template', '[]', 'v1', %s{marks})"
    )
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            columns.format(extra=', stage', kind='event', marks=", 'x'"),
            (entity, world['a'], world['analyser']),
        )
    conn.execute(
        columns.format(extra='', kind='rediscover', marks=''),
        (entity, world['a'], world['analyser']),
    )
    row = conn.execute(
        'SELECT stage, n_new_photos, ready_at, built_at, score_terms FROM memory_details '
        'WHERE entity_key = %s',
        (entity,),
    ).fetchone()
    assert row == ('ready', 0, None, None, None)
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            columns.format(extra='', kind='nope', marks=''),
            (_entity(conn, world['a'], 'memory'), world['a'], world['analyser']),
        )


def test_a_note_holds_at_most_two_thousand_characters(conn, world) -> None:
    for text, ok in (('x' * 2000, True), ('x' * 2001, False)):
        entity = _entity(conn, world['a'], 'event')
        if ok:
            _state(conn, world['a'], entity, 'event', note=text)
        else:
            with pytest.raises(errors.CheckViolation):
                _state(conn, world['a'], entity, 'event', note=text)


@pytest.mark.parametrize(('column', 'value'), [('state', 'x'), ('mode', 'x'), ('kind', 'x')])
def test_a_smart_album_state_mode_and_kind_are_closed_lists(conn, world, column, value) -> None:
    with pytest.raises(errors.CheckViolation):
        _album(conn, world['a'], **{column: value})


def test_a_calendar_album_defaults_to_saved_and_sync_and_one_entry_has_one_album(
    conn, world
) -> None:
    _, event = _calendar_event(conn, world['a'])
    first = _album(conn, world['a'], kind='calendar_album', calendar_event_key=event)
    assert conn.execute(
        'SELECT state, mode FROM smart_albums WHERE smart_album_key = %s', (first,)
    ).fetchone() == ('saved', 'sync')
    with pytest.raises(errors.UniqueViolation):
        _album(conn, world['a'], kind='calendar_album', calendar_event_key=event)
    _album(conn, world['a'])
    _album(conn, world['a'])  # no entry, no limit


def test_deleting_a_calendar_entry_keeps_its_album_and_clears_the_key(conn, world) -> None:
    _, event = _calendar_event(conn, world['a'])
    album = _album(conn, world['a'], kind='calendar_album', calendar_event_key=event)
    conn.execute('DELETE FROM calendar_events WHERE calendar_event_key = %s', (event,))
    assert conn.execute(
        'SELECT calendar_event_key FROM smart_albums WHERE smart_album_key = %s', (album,)
    ).fetchone() == (None,)


def test_an_override_names_added_or_removed_and_goes_with_its_album_and_its_photo(
    pg: PgDatabase, conn, world
) -> None:
    album = _album(conn, world['a'])
    first, second = photo(conn, world['a'], 'm8-o1'), photo(conn, world['a'], 'm8-o2')
    third = photo(conn, world['a'], 'm8-o3')
    insert = (
        'INSERT INTO smart_album_overrides (smart_album_key, photo_key, project_id, decision) '
        'VALUES (%s, %s, %s, %s)'
    )
    with pytest.raises(errors.CheckViolation):
        conn.execute(insert, (album, first, world['a'], 'x'))
    conn.execute(insert, (album, first, world['a'], 'added'))
    conn.execute(insert, (album, second, world['a'], 'removed'))
    conn.execute(insert, (album, third, world['a'], 'pinned'))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (album, first, world['a'], 'removed'))
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (first,))
    assert conn.execute(
        'SELECT photo_key FROM smart_album_overrides WHERE smart_album_key = %s ORDER BY photo_key',
        (album,),
    ).fetchall() == [(second,), (third,)]
    conn.execute('DELETE FROM smart_albums WHERE smart_album_key = %s', (album,))
    assert conn.execute('SELECT count(*) FROM smart_album_overrides').fetchone() == (0,)


def test_the_surfacing_log_refuses_a_second_row_of_one_memory_a_day_and_goes_with_the_memory(
    conn, world
) -> None:
    memory = _entity(conn, world['a'], 'memory')
    insert = (
        'INSERT INTO memory_surfaced (project_id, surfaced_on, entity_key, slot, reason) '
        "VALUES (%s, DATE '2026-03-14', %s, 1, %s)"
    )
    with pytest.raises(errors.CheckViolation):
        conn.execute(insert, (world['a'], memory, 'x'))
    conn.execute(insert, (world['a'], memory, 'anniversary'))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], memory, 'new'))
    conn.execute('DELETE FROM entities WHERE entity_key = %s', (memory,))
    assert conn.execute(
        'SELECT count(*) FROM memory_surfaced WHERE entity_key = %s', (memory,)
    ).fetchone() == (0,)


def test_a_photo_exposure_starts_at_zero_and_goes_with_its_photo(conn, world) -> None:
    key = photo(conn, world['a'], 'm8-exposure')
    conn.execute(
        'INSERT INTO photo_exposure (photo_key, project_id) VALUES (%s, %s)', (key, world['a'])
    )
    assert conn.execute(
        'SELECT shown_count, opened_count, last_shown_at FROM photo_exposure WHERE photo_key = %s',
        (key,),
    ).fetchone() == (0, 0, None)
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (key,))
    assert conn.execute(
        'SELECT count(*) FROM photo_exposure WHERE photo_key = %s', (key,)
    ).fetchone() == (0,)


def test_a_birth_date_goes_with_its_person(conn, world) -> None:
    person = _entity(conn, world['a'], 'person')
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day) VALUES (%s, %s, 3, 14)',
        (person, world['a']),
    )
    conn.execute('DELETE FROM entities WHERE entity_key = %s', (person,))
    assert conn.execute(
        'SELECT count(*) FROM person_details WHERE entity_key = %s', (person,)
    ).fetchone() == (0,)


def test_the_two_claim_kinds_are_seeded_as_entity_kinds(conn) -> None:
    rows = conn.execute(
        'SELECT kind, subject_kind, layer, pins_geometry, asserts_object FROM claim_kinds '
        'WHERE kind = ANY(%s) ORDER BY kind',
        (list(plan.CLAIM_KINDS),),
    ).fetchall()
    assert rows == [(k, 'entity', 'entity', False, False) for k in sorted(plan.CLAIM_KINDS)]


def _snapshot(conn) -> dict[str, list[Any]]:
    queries = {
        'columns': (
            'SELECT table_name, column_name, data_type, is_nullable, column_default '
            "FROM information_schema.columns WHERE table_schema = 'public' ORDER BY 1, ordinal_position"
        ),
        'indexes': "SELECT indexname, indexdef FROM pg_indexes WHERE schemaname = 'public' ORDER BY 1",
        'constraints': (
            'SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid) FROM pg_constraint '
            "WHERE connamespace = 'public'::regnamespace ORDER BY 1, 2"
        ),
        'policies': 'SELECT tablename, policyname, qual, with_check FROM pg_policies ORDER BY 1, 2',
        'claim_kinds': 'SELECT kind, subject_kind, layer FROM claim_kinds ORDER BY 1',
    }
    return {name: conn.execute(q).fetchall() for name, q in queries.items()}


def test_down_then_up_leaves_the_same_schema_and_the_down_removes_every_object(
    pg: PgDatabase,
) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        before = _snapshot(conn)
    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with engine.connect() as connection:
        cfg.attributes['connection'] = connection
        command.downgrade(cfg, BASE_HEAD)
        connection.commit()
    engine.dispose()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        down = _snapshot(conn)
        tables = {r[0] for r in down['columns']}
        assert not plan.TABLES & tables
        columns = {(r[0], r[1]) for r in down['columns']}
        for table, added in plan.ADDED_COLUMNS.items():
            assert not {(table, c) for c in added} & columns
        assert not {r[0] for r in down['claim_kinds']} & set(plan.CLAIM_KINDS)
        old = {r[1]: r[2] for r in down['constraints']}
        for (_table, name), values in plan.PREVIOUS_LISTS.items():
            assert all(f"'{v}'" in old[name] for v in values), name
            assert not any(
                v in old[name] for v in set(plan.CLOSED_LISTS[_table, name]) - set(values)
            )
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _snapshot(conn) == before
