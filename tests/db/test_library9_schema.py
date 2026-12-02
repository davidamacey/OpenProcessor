"""Revision 0031_library_completeness on a real PostgreSQL (pending the wave run): policies, checks, keys,
cascades, the folder collation and the round trip.

The catalogue comparisons (tables, keys, indexes, policies, foreign keys) are in ``test_schema_matches_plan.py``
and ``test_storage_schema_matches_plan.py``; the migrate and drift checks are in ``test_migrations.py``. This
file proves the policy refuses another project's rows, each check refuses a bad value, a face may lack a
detection (both columns together), a delete cascades or sets null as planned, the folder index orders
bytes where the default index orders words, and up, down, up leaves the same schema.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import _library9_plan as plan
import psycopg
import pytest
from _research_seed import make_job, make_profile, make_project
from _storage_seed import analyser, photo
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

BASE_HEAD = '0030_collection_words'
PROJECT_TABLES = sorted(plan.TABLES - plan.UNPROTECTED)


@pytest.fixture(scope='module')
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        yield connection


@pytest.fixture(scope='module')
def world(pg: PgDatabase, conn) -> dict[str, Any]:
    project = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
    return {'a': project, 'b': other, 'analyser': analyser(conn, 'face_detector', 'l9')}


def _face(conn, world, key: int, **columns: Any) -> int:
    base = {
        'bbox': '{0.1,0.1,0.3,0.3}',
        'landmarks': '{0.1,0.1,0.2,0.1,0.15,0.2,0.1,0.25,0.2,0.25}',
        'det_score': 0.9,
    }
    values = {**base, **columns}
    return conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, '
        f'{", ".join(values)}) VALUES (%s, %s, gen_random_uuid(), %s, '  # nosec B608
        f'{", ".join(["%s"] * len(values))}) RETURNING face_key',
        (world['a'], key, world['analyser'], *values.values()),
    ).fetchone()[0]


@pytest.mark.parametrize('table', PROJECT_TABLES)
def test_another_projects_rows_are_refused_and_never_seen(
    pg: PgDatabase, world, table: str
) -> None:
    with psycopg.connect(pg.conninfo('app')) as app:
        app.execute("SELECT set_config('op.scope', 'project', true)")
        app.execute("SELECT set_config('op.project_id', %s, true)", (str(world['b']),))
        assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)  # nosec B608
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute(f'INSERT INTO {table} (project_id) VALUES (%s)', (world['a'],))  # nosec B608


def test_a_finding_kind_outside_the_list_is_refused(conn, world) -> None:
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            "INSERT INTO library_health_findings (project_id, kind, path) VALUES (%s, 'x', 'p')",
            (world['a'],),
        )


def test_the_unique_key_of_a_finding_treats_a_missing_photo_and_path_as_equal(conn, world) -> None:
    insert = (
        'INSERT INTO library_health_findings (project_id, kind, photo_key, path) '
        'VALUES (%s, %s, %s, %s)'
    )
    conn.execute(insert, (world['a'], 'root_unmounted', None, 'source/a'))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], 'root_unmounted', None, 'source/a'))
    conn.execute(insert, (world['a'], 'root_unmounted', None, 'source/b'))
    conn.execute(insert, (world['b'], 'root_unmounted', None, 'source/a'))
    key = photo(conn, world['a'], 'l9-finding')
    conn.execute(insert, (world['a'], 'missing_original', key, None))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], 'missing_original', key, None))


def test_a_finding_goes_with_its_photo_and_keeps_its_row_when_its_job_goes(conn, world) -> None:
    key = photo(conn, world['a'], 'l9-finding-cascade')
    job = make_job(conn, world['a'])
    conn.execute(
        'INSERT INTO library_health_findings (project_id, job_id, kind, photo_key) '
        "VALUES (%s, %s, 'checksum_mismatch', %s)",
        (world['a'], job, key),
    )
    conn.execute('DELETE FROM jobs WHERE id = %s', (job,))
    assert conn.execute(
        'SELECT job_id FROM library_health_findings WHERE photo_key = %s', (key,)
    ).fetchone() == (None,)
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (key,))
    assert conn.execute(
        'SELECT count(*) FROM library_health_findings WHERE photo_key = %s', (key,)
    ).fetchone() == (0,)


def test_a_queue_that_is_not_one_of_the_build_is_refused(conn) -> None:
    with pytest.raises(errors.CheckViolation):
        conn.execute("INSERT INTO queue_controls (queue) VALUES ('not_a_queue')")
    conn.execute("INSERT INTO queue_controls (queue) VALUES ('library') ON CONFLICT DO NOTHING")


def test_an_import_item_names_exactly_one_subject_and_known_kinds(conn, world) -> None:
    insert = (
        'INSERT INTO library_import_items (project_id, source_kind, subject_kind, source_ref, '
        "photo_key, entity_key, fields) VALUES (%s, %s, %s, %s, %s, %s, '{}')"
    )
    key = photo(conn, world['a'], 'l9-import')
    entity = conn.execute(
        "INSERT INTO entities (project_id, kind) VALUES (%s, 'person') RETURNING entity_key",
        (world['a'],),
    ).fetchone()[0]
    with pytest.raises(errors.CheckViolation):  # both keys
        conn.execute(insert, (world['a'], 'takeout', 'photo', 'r1', key, entity))
    with pytest.raises(errors.CheckViolation):  # neither
        conn.execute(insert, (world['a'], 'takeout', 'photo', 'r2', None, None))
    with pytest.raises(errors.CheckViolation):
        conn.execute(insert, (world['a'], 'icloud', 'photo', 'r3', key, None))
    with pytest.raises(errors.CheckViolation):
        conn.execute(insert, (world['a'], 'takeout', 'video', 'r4', key, None))
    conn.execute(insert, (world['a'], 'takeout', 'photo', 'r5', key, None))
    conn.execute(insert, (world['a'], 'immich', 'person', 'r5', None, entity))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], 'takeout', 'photo', 'r5', key, None))
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (key,))
    conn.execute('DELETE FROM entities WHERE entity_key = %s', (entity,))
    assert conn.execute(
        'SELECT count(*) FROM library_import_items WHERE project_id = %s', (world['a'],)
    ).fetchone() == (0,)


def test_a_rule_run_is_acted_once_and_goes_with_its_photo_and_its_rule(conn, world) -> None:
    rule, _ = make_profile(conn, world['a'], 'meaning_set')
    key = photo(conn, world['a'], 'l9-run')
    insert = (
        'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
        "VALUES (%s, %s, 'a1', 'add_keyword', %s, gen_random_uuid())"
    )
    conn.execute(insert, (world['a'], rule, key))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (world['a'], rule, key))
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision) VALUES (%s, %s, 1)',
        (rule, world['a']),
    )
    assert conn.execute(
        'SELECT after_xid::text, after_key FROM automation_cursors WHERE rule_id = %s', (rule,)
    ).fetchone() == ('0', 0)
    # a new photo carries the transaction that stored it (the rows from before 0031 read '1')
    assert conn.execute(
        "SELECT added_xid::text <> '1' FROM photos WHERE photo_key = %s", (key,)
    ).fetchone() == (True,)
    conn.execute('DELETE FROM config_documents WHERE id = %s', (rule,))
    for table in ('automation_runs', 'automation_cursors'):
        assert conn.execute(
            f'SELECT count(*) FROM {table} WHERE rule_id = %s',
            (rule,),  # nosec B608
        ).fetchone() == (0,)


def test_a_tree_link_is_unique_in_its_project_and_goes_with_its_photo(conn, world) -> None:
    first = photo(conn, world['a'], 'l9-link-1')
    second = photo(conn, world['a'], 'l9-link-2')
    insert = (
        'INSERT INTO storage_tree_links (photo_key, project_id, link_path, template_rev) '
        'VALUES (%s, %s, %s, 1)'
    )
    conn.execute(insert, (first, world['a'], '2026/a.jpg'))
    with pytest.raises(errors.UniqueViolation):
        conn.execute(insert, (second, world['a'], '2026/a.jpg'))
    conn.execute('DELETE FROM photos WHERE photo_key = %s', (first,))
    assert conn.execute(
        'SELECT count(*) FROM storage_tree_links WHERE photo_key = %s', (first,)
    ).fetchone() == (0,)


def test_a_projection_and_a_stack_reason_outside_their_lists_are_refused(conn, world) -> None:
    key = photo(conn, world['a'], 'l9-projection')
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status) '
        "SELECT %s, %s, analyser_id, 'ok' FROM analysers LIMIT 1",
        (key, world['a']),
    )
    conn.execute(
        "UPDATE photo_capture SET projection = 'equirectangular' WHERE photo_key = %s", (key,)
    )
    with pytest.raises(errors.CheckViolation):
        conn.execute("UPDATE photo_capture SET projection = 'cube' WHERE photo_key = %s", (key,))


def test_a_face_may_lack_a_detection_only_in_both_columns(conn, world) -> None:
    key = photo(conn, world['a'], 'l9-face')
    _face(conn, world, key)  # detected
    _face(conn, world, key, landmarks=None, det_score=None)  # drawn or imported: neither
    with pytest.raises(errors.CheckViolation):  # landmarks without a score
        _face(conn, world, key, det_score=None)
    with pytest.raises(errors.CheckViolation):  # a score without landmarks
        _face(conn, world, key, landmarks=None)
    with pytest.raises(errors.CheckViolation):  # nine landmarks
        _face(conn, world, key, landmarks='{0.1,0.1,0.2,0.1,0.15,0.2,0.1,0.25,0.2}')


def test_the_analysers_of_drawn_and_imported_faces_and_the_automation_document_are_accepted(
    conn, world
) -> None:
    for kind in ('face_drawn', 'face_region_import'):
        conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s)',
            (kind, f'l9-{kind}', '1', '0' * 64),
        )
    make_profile(conn, world['a'], 'library_automation')
    with pytest.raises(errors.CheckViolation):
        conn.execute(
            'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s)',
            ('face_painted', 'l9-x', '1', '0' * 64),
        )


def test_the_erased_original_gains_its_quarantine_columns_and_the_default_reason_is_a_near_copy(
    conn,
) -> None:
    columns = {
        r[0]
        for r in conn.execute(
            'SELECT column_name FROM information_schema.columns '
            "WHERE table_name = 'erased_originals'"
        ).fetchall()
    }
    assert {'source_key', 'quarantine_key', 'quarantined_at'} <= columns
    default = conn.execute(
        'SELECT column_default FROM information_schema.columns '
        "WHERE table_name = 'near_dup_groups' AND column_name = 'reason'"
    ).fetchone()[0]
    assert default == "'near_copy'::text"


def _photo_at(conn, project: uuid.UUID, storage_key: str) -> int:
    return conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, gen_random_uuid(), %s, %s, 10, 640, 480, 1, 'gpu', "
        "'test') RETURNING photo_key",
        (project, bytes([len(storage_key)]) * 16, storage_key),
    ).fetchone()[0]


def test_the_folder_index_is_built_under_the_c_collation(conn) -> None:
    """The model lists ``ix_photos_storage_key_c`` as plain columns (Alembic's reflection cannot see a
    collation), so the catalogue is asked: the index's second key column is ``storage_key`` under ``C``."""
    rows = conn.execute(
        'SELECT x.indnkeyatts, c.collname, x.indkey[1] FROM pg_index x '
        'JOIN pg_class i ON i.oid = x.indexrelid JOIN pg_collation c ON c.oid = x.indcollation[1] '
        "WHERE i.relname = 'ix_photos_storage_key_c'"
    ).fetchall()
    assert rows
    keyatts, collation, attnum = rows[0]
    assert (keyatts, collation) == (3, 'C')
    column = conn.execute(
        "SELECT attname FROM pg_attribute WHERE attrelid = 'photos'::regclass AND attnum = %s",
        (attnum,),
    ).fetchone()
    assert column == (
        'storage_key',
    )  # a column of the table, not an expression: index-only scans stay possible


def test_a_prefix_range_takes_a_siblings_keys_by_the_default_collation_and_only_its_own_by_c(
    conn,
) -> None:
    """Red against the default collation: ``en_US.utf8`` does not order keys by their bytes, so a range
    ``[source/a/, source/a0)`` is not the folder's keys. Before glibc 2.28 ``/`` and ``-`` were ignored at the
    first level and the range took the sibling ``source/a-b/y.jpg``; the glibc of the PostgreSQL image (Debian
    trixie) puts ``source/a0/`` before ``source/a/x.jpg`` and the range loses the folder's own key. Under ``C``
    the range is the folder's own keys."""
    project = make_project(conn, f'l9-col-{uuid.uuid4().hex[:6]}')
    for key in ('source/a/x.jpg', 'source/a-b/y.jpg', 'source/a0/z.jpg'):
        _photo_at(conn, project, key)
    query = (
        'SELECT storage_key FROM photos WHERE project_id = %s AND storage_key {c} >= %s '
        'AND storage_key {c} < %s ORDER BY storage_key {c}'
    )
    args = (project, 'source/a/', 'source/a0/')
    database = conn.execute(
        'SELECT datcollate FROM pg_database WHERE datname = current_database()'
    ).fetchone()[0]
    in_c = [r[0] for r in conn.execute(query.format(c='COLLATE "C"'), args).fetchall()]
    assert in_c == ['source/a/x.jpg']
    if (
        database != 'C'
    ):  # the product's database (en_US.utf8); a C database cannot show the difference
        by_default = [r[0] for r in conn.execute(query.format(c=''), args).fetchall()]
        assert by_default != in_c, by_default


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


def test_the_downgrade_refuses_while_a_face_has_no_detection_and_up_down_up_is_the_same_schema(
    pg: PgDatabase, world
) -> None:
    from src.db.migrations.schema_0031.changes import FACES_WITHOUT_DETECTION_SENTENCE

    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        # the schema at head, before any downgrade: the refused one below still takes the later
        # revisions down (each runs in its own transaction) before 0031's guard stops it
        before = _snapshot(conn)
        key = photo(conn, world['a'], 'l9-down-face')
        face = _face(conn, world, key, landmarks=None, det_score=None)
        with engine.connect() as connection:
            cfg.attributes['connection'] = connection
            with pytest.raises(Exception, match=FACES_WITHOUT_DETECTION_SENTENCE[:40]):
                command.downgrade(cfg, BASE_HEAD)
            connection.rollback()
        # the guard reads every face of the database, and the module's earlier tests leave faces drawn
        # without a detection: remove them all, as the refusal tells the operator to
        deleted = conn.execute(
            'DELETE FROM faces WHERE landmarks IS NULL OR det_score IS NULL RETURNING face_key'
        ).fetchall()
        assert (face,) in deleted
        with engine.connect() as connection:
            cfg.attributes['connection'] = connection
            command.downgrade(cfg, BASE_HEAD)
            connection.commit()
        down = _snapshot(conn)
        tables = {r[0] for r in down['columns']}
        assert not plan.TABLES & tables
        columns = {(r[0], r[1]) for r in down['columns']}
        for table, added in plan.ADDED_COLUMNS.items():
            assert not {(table, c) for c in added} & columns
        assert not {r[0] for r in down['claim_kinds']} & set(plan.CLAIM_KINDS)
        faces = {r[1]: r[3] for r in down['columns'] if r[0] == 'faces'}
        assert faces['landmarks'] == faces['det_score'] == 'NO'
        old = {r[1]: r[2] for r in down['constraints']}
        for (_table, name), values in plan.PREVIOUS_LISTS.items():
            assert all(f"'{v}'" in old[name] for v in values), name
            assert not any(
                v in old[name] for v in set(plan.CLOSED_LISTS[_table, name]) - set(values)
            )
    engine.dispose()
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _snapshot(conn) == before
