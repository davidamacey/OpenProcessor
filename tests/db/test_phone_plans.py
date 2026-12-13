"""Plans of the statements chapter 16 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (S1 to S11 of the chapter's interface), with
its own imports. Every plan is explained as the application role under row-level security
(``_app_plan``) and must name its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from fixtures.seed_cache import Seed, seed_handle


pytestmark = pytest.mark.db


# --- lane B16: S5, S6, S7, S8 over the tables of revision 0039 -------------------------------------------

MARK_ROWS = 500_000
DEVICES = 50
OTHER_DEVICES = 5_000
PHOTO_ROWS = 200_000

S5_READ = (
    'SELECT kind, ack_xid, ack_key1, ack_key2 FROM phone_sync_checkpoints '
    'WHERE device_key = %(device)s ORDER BY kind'
)
S5_UPSERT = (
    'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, ack_key2) '
    "VALUES (%(device)s, %(project)s, 1, '5'::xid8, 7, 0) ON CONFLICT (device_key, kind) DO UPDATE "
    'SET ack_xid = EXCLUDED.ack_xid, ack_key1 = EXCLUDED.ack_key1, ack_key2 = EXCLUDED.ack_key2, '
    'updated_at = now()'
)
S6_PAGE = (
    'SELECT device_key, device_id, name, last_seen_at FROM phone_devices WHERE project_id = %(project)s '
    'AND (last_seen_at, device_key) < (%(seen)s, %(after)s) '
    'ORDER BY last_seen_at DESC, device_key DESC LIMIT 100'
)
S7_PRESENT = (
    'SELECT image_id FROM photos WHERE project_id = %(project)s AND image_id = ANY(%(ids)s::uuid[])'
)
S8_PRUNE = (
    'DELETE FROM phone_sync_marks WHERE (project_id, kind, key1, key2) IN ('
    'SELECT project_id, kind, key1, key2 FROM phone_sync_marks WHERE project_id = %(project)s '
    'AND deleted AND sync_xid < %(cutoff)s::xid8 ORDER BY sync_xid LIMIT 10000)'
)
S8_FLOOR = (
    'INSERT INTO phone_sync_floors (project_id, pruned_below) VALUES (%(project)s, %(horizon)s::xid8) '
    'ON CONFLICT (project_id) DO UPDATE SET pruned_below = EXCLUDED.pruned_below'
)


def _seed_phone(conn: psycopg.Connection) -> dict[str, Any]:
    from _plan_seed import analyse
    from _research_seed import make_project

    project = make_project(conn, f'b16-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'b16-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for owner, devices in ((project, DEVICES), (other, OTHER_DEVICES)):
        conn.execute(
            'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, deleted, sync_xid) '
            'SELECT %(p)s, 1, g, 0, gen_random_uuid(), g %% 10 = 0, (1000 + g)::text::xid8 '
            'FROM generate_series(1, %(n)s) g',
            {'p': owner, 'n': MARK_ROWS},
        )
        conn.execute(
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
            'height, frame, decode_route, source) SELECT %(p)s, gen_random_uuid(), '
            "decode(md5(g::text), 'hex'), 'p/' || g, 10, 4, 3, 1, 'gpu', 'upload' "
            'FROM generate_series(1, %(n)s) g',
            {'p': owner, 'n': PHOTO_ROWS},
        )
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
            'SELECT photo_key, project_id, 1, now() FROM photos WHERE project_id = %(p)s',
            {'p': owner},
        )
        conn.execute(
            'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
            'os_version, app_version, last_seen_at) SELECT %(p)s, gen_random_uuid(), '
            "gen_random_uuid(), 'phone ' || g, 'ios', '26.1', '1.0', "
            "now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
            {'p': owner, 'n': devices},
        )
        conn.execute(
            'INSERT INTO phone_sync_checkpoints (device_key, project_id, kind, ack_xid, ack_key1, '
            "ack_key2) SELECT d.device_key, d.project_id, k, '1000'::xid8, 0, 0 FROM phone_devices d "
            'CROSS JOIN generate_series(1, 3) k WHERE d.project_id = %(p)s',
            {'p': owner},
        )
    conn.execute('SET session_replication_role = DEFAULT')
    analyse(
        conn,
        'phone_sync_marks',
        'photos',
        'photo_state',
        'phone_devices',
        'phone_sync_checkpoints',
    )
    found = conn.execute(
        'SELECT min(device_key) FROM phone_devices WHERE project_id = %s', (project,)
    ).fetchone()
    assert found is not None
    return {'project': str(project), 'device': found[0]}


@pytest.fixture(scope='module')
def phone_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID, int]]:
    """A library of :data:`MARK_ROWS` marks (one in ten a tombstone), :data:`PHOTO_ROWS` photos and
    :data:`DEVICES` devices with their checkpoints, beside a neighbour that holds as many marks and photos
    and :data:`OTHER_DEVICES` devices; triggers off while seeding (``session_replication_role``)."""
    handle = seed_handle(pg, PG_SEED)['phone']
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, uuid.UUID(handle['project']), handle['device']


def _phone_plan(conn: Any, project: uuid.UUID, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(
        conn, 'EXPLAIN ' + statement, {'project': project, **params}, project=project
    )
    return '\n'.join(r[0] for r in rows.fetchall())


def test_s5_a_device_s_checkpoints_are_read_and_upserted_by_the_primary_key(phone_seed) -> None:
    conn, project, device = phone_seed
    read = _phone_plan(conn, project, S5_READ, {'device': device})
    assert 'pk_phone_sync_checkpoints' in read, read
    upsert = _phone_plan(conn, project, S5_UPSERT, {'device': device})
    assert 'Conflict Arbiter Indexes: pk_phone_sync_checkpoints' in upsert, upsert
    assert 'Seq Scan on phone_sync_checkpoints' not in read + upsert


def test_s6_the_phones_list_walks_the_seen_index(phone_seed) -> None:
    import datetime as dt

    conn, project, _device = phone_seed
    found = _phone_plan(conn, project, S6_PAGE, {'seen': dt.datetime.now(dt.UTC), 'after': 2**62})
    assert 'ix_phone_devices_seen' in found, found
    assert 'Sort' not in found, found
    assert 'Seq Scan on phone_devices' not in found, found


def test_s7_presence_reads_the_image_id_key(phone_seed) -> None:
    conn, project, _device = phone_seed
    ids = [str(uuid.uuid4()) for _ in range(1_000)]
    found = _phone_plan(conn, project, S7_PRESENT, {'ids': ids})
    assert 'uq_photos_image_id' in found, found
    assert 'Seq Scan on photos' not in found, found


def test_s8_the_prune_walks_the_tombstone_index_and_sets_the_floor_by_key(phone_seed) -> None:
    conn, project, _device = phone_seed
    prune = _phone_plan(conn, project, S8_PRUNE, {'cutoff': str(1000 + MARK_ROWS // 2)})
    assert 'ix_phone_sync_marks_pruned' in prune, prune
    assert 'Seq Scan on phone_sync_marks' not in prune, prune
    floor = _phone_plan(conn, project, S8_FLOOR, {'horizon': '9000'})
    assert 'Conflict Arbiter Indexes: pk_phone_sync_floors' in floor, floor


# --- lane L-DV: S9, verify's read of the SHA-256 and storage key ------------------------------------------

S9_VERIFY = (
    'SELECT p.image_id, p.content_sha256, p.storage_key, (s.trashed_at IS NOT NULL) AS trashed '
    'FROM photos p LEFT JOIN photo_state s ON s.photo_key = p.photo_key '
    'WHERE p.project_id = %(project)s AND p.image_id = ANY(%(ids)s::uuid[])'
)


def test_s9_verify_reads_the_image_id_key_and_no_more_than_the_asked_ids(phone_seed) -> None:
    conn, project, _device = phone_seed
    ids = [str(uuid.uuid4()) for _ in range(500)]
    found = _phone_plan(conn, project, S9_VERIFY, {'ids': ids})
    assert 'uq_photos_image_id' in found, found
    assert 'Seq Scan on photos' not in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'JIT' not in found, found


def test_s9b_verify_reads_the_clips_of_the_asked_ids_through_the_image_id_key(phone_seed) -> None:
    from _plan_seed import analyse

    from src.db.repos.phone_devices import VERIFY_MEMBERS_SQL

    conn, project, _device = phone_seed
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes, content_sha256) '
        "SELECT photo_key, project_id, 'motion', 'm/' || photo_key, 10, decode(md5(photo_key::text), 'hex') "
        'FROM photos WHERE project_id = %(p)s AND photo_key %% 2 = 0',
        {'p': project},
    )
    conn.execute('SET session_replication_role = DEFAULT')
    analyse(conn, 'photo_files')
    ids = [str(uuid.uuid4()) for _ in range(500)]
    # the repository's own statement; the application sends the ids typed as uuid[]
    statement = _named(VERIFY_MEMBERS_SQL.text.replace(':ids', ':ids::uuid[]'))
    found = _phone_plan(conn, project, statement, {'ids': ids})
    assert 'uq_photos_image_id' in found, found
    assert 'pk_photo_files' in found, found
    assert 'Seq Scan on photos' not in found, found
    assert 'Seq Scan on photo_files' not in found, found
    assert 'JIT' not in found, found


# --- lane L-SF: S1 to S4, S8's cutoff, S10, S11 and the stack marks --------------------------------------

FEED_MARKS_PER_PHOTO = 1
FEED_MEMBER_MARKS = 100_000


def _named(statement: str) -> str:
    """A ``:name`` statement of the repository as psycopg's ``%(name)s`` (``::`` casts kept)."""
    import re

    return re.sub(r'(?<!:):([a-z_][a-z_0-9]*)', r'%(\1)s', statement)


def _seed_feed(conn: psycopg.Connection) -> dict[str, Any]:
    import _library_query_seed as library_seed
    from _plan_seed import analyse
    from _research_seed import make_profile

    project = library_seed.seed_library_query(conn)
    conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
    # H5: the seed already wrote a capture row for every photo; the feed reads its hdr_kind
    conn.execute("UPDATE photo_capture SET hdr_kind = 'none' WHERE project_id = %s", (project,))
    # the triggers of revision 0039 marked every photo and member the seed wrote; the planned marks
    # (their transaction ids and tombstones) replace them
    conn.execute('DELETE FROM phone_sync_marks WHERE project_id = %s', (project,))
    conn.execute(
        'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, deleted, sync_xid) '
        'SELECT p.project_id, 1, p.photo_key, 0, p.image_id, mod(p.photo_key, 50) = 0, '
        '(1000 + p.photo_key)::text::xid8 FROM photos p WHERE p.project_id = %s ORDER BY p.photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO phone_sync_marks (project_id, kind, key1, key2, wire1, wire2, deleted, sync_xid) '
        'SELECT m.project_id, 3, m.entity_key, m.subject_key, e.entity_id, p.image_id, false, '
        '(1000 + m.subject_key)::text::xid8 FROM membership_state m '
        'JOIN entities e ON e.entity_key = m.entity_key JOIN photos p ON p.photo_key = m.subject_key '
        "WHERE m.project_id = %s AND m.subject_kind = 'photo' "
        'ORDER BY m.entity_key, m.subject_key LIMIT %s',
        (project, FEED_MEMBER_MARKS),
    )
    profile = make_profile(conn, project, 'near_dup_profile')
    runs = []
    for status in ('superseded', 'current'):
        run = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
            "'image', 'full', %s, '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, status, *profile),
        ).fetchone()
        assert run is not None
        runs.append(str(run[0]))
        conn.execute(
            'WITH ks AS (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
            'WHERE project_id = %(project)s ORDER BY photo_key LIMIT 20000), '
            'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
            'member_count, min_edge_cosine, min_cosine_to_rep) '
            "SELECT %(run)s, 'dedup', gen_random_uuid(), a.photo_key, 2, 0.99, 0.99 FROM ks a "
            'WHERE a.r %% 2 = 1 RETURNING id, representative_id) '
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
            "cosine_to_rep, project_id) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, "
            '1.0, %(project)s FROM g',
            {'project': project, 'run': run[0]},
        )
    analyse(
        conn,
        'phone_sync_marks',
        'near_dup_runs',
        'near_dup_groups',
        'near_dup_members',
        'photo_capture',
    )
    return {'project': str(project), 'runs': runs}


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    """Both worlds in one database, the phone one first: the order the tests ask for them in."""
    return {'phone': _seed_phone(conn), 'feed': _seed_feed(conn)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def feed_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID]]:
    """The shared library seed (100,000 photos, their state, albums and memberships beside a neighbour
    of 200,000), with a mark for every photo and for up to :data:`FEED_MEMBER_MARKS` album members, a
    current image-level near-duplicate run of 10,000 groups and a superseded one."""
    handle = seed_handle(pg, PG_SEED)['feed']
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.near_dup_runs = handle['runs']  # type: ignore[attr-defined]  # ``conn.info`` is a new object on every access
        yield conn, uuid.UUID(handle['project'])


def _feed_plan(conn: Any, project: uuid.UUID, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(
        conn, 'EXPLAIN ' + _named(statement), {'project': project, **params}, project=project
    )
    return '\n'.join(r[0] for r in rows.fetchall())


def _person_scope(project: uuid.UUID) -> Any:
    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.library_visibility import ActiveRule

    rule = ActiveRule(1, 'person', 'hide', {'entity_key': 1}, person_key=1)
    return LibraryScope(project_id=project, location_policy='store', exclusion_rules=(rule,))


def test_s1_a_feed_page_walks_the_feed_index_in_order(feed_seed) -> None:
    from src.db.repos import phone_sync

    conn, project = feed_seed
    params = {'kind': 1, 'xid': '50000', 'key1': 0, 'key2': 0, 'horizon': '90000', 'limit': 1000}
    found = _feed_plan(conn, project, phone_sync.S1_PAGE, params)
    assert 'ix_phone_sync_marks_feed' in found, found
    assert 'Sort' not in found, found
    assert 'Seq Scan on phone_sync_marks' not in found, found


def test_s2_a_photo_page_reads_the_view_and_the_extras_by_the_primary_key(feed_seed) -> None:
    from src.db.queries.library_filter.exclusions import subset_sql
    from src.db.repos import phone_sync
    from src.services.phone.view import phone_where

    conn, project = feed_seed
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1000',
            (project,),
        )
    ]
    where, params = phone_where(_person_scope(project))
    view = _feed_plan(conn, project, subset_sql(where), {**params, 'keys': keys})
    assert 'pk_photo_state' in view or 'ix_photo_state_added' in view, view
    assert 'Seq Scan on photo_state' not in view, view
    assert 'Seq Scan on faces' not in view, view
    assert 'Seq Scan on analysis_ledger' not in view, view
    run = str(conn.near_dup_runs[-1])
    extras = _feed_plan(conn, project, phone_sync.S2_EXTRAS, {'keys': keys, 'run': run})
    assert 'pk_near_dup_members' in extras, extras
    assert 'Seq Scan on photo_state' not in extras, extras
    assert 'Seq Scan on near_dup_members' not in extras, extras
    assert 'pk_photos' in extras, extras  # content_etag: the photo row by primary key
    assert 'Seq Scan on photos' not in extras, extras
    assert 'pk_photo_capture' in extras, extras  # H5: hdr_kind, the capture row by primary key
    assert 'Seq Scan on photo_capture' not in extras, extras


def test_s3_an_album_page_reads_the_albums_and_their_counts_by_key(feed_seed) -> None:
    from src.db.repos import library_albums
    from src.services.phone.view import phone_where

    conn, project = feed_seed
    albums = [
        r[0]
        for r in conn.execute(
            "SELECT entity_key FROM entity_state WHERE project_id = %s AND kind = 'album' "
            'ORDER BY entity_key LIMIT 100',
            (project,),
        )
    ]
    where, params = phone_where(_person_scope(project))
    rows_sql = library_albums._rows_sql('entity_state', where) + library_albums._BY_KEYS
    rows = _feed_plan(conn, project, rows_sql, {**params, 'keys': albums})
    assert 'pk_entity_state' in rows, rows
    assert 'Seq Scan on entity_state' not in rows, rows
    assert 'Seq Scan on photo_state' not in rows, rows
    kept = ''.join(f' AND {w}' for w in where)
    counts = _feed_plan(
        conn,
        project,
        library_albums._VISIBLE_MEMBERS.format(kept=kept),
        {**params, 'albums': albums},
    )
    assert 'Seq Scan on membership_state' not in counts, counts
    assert 'Seq Scan on photo_state' not in counts, counts


def test_s4_an_album_member_page_reads_the_memberships_by_the_primary_key(feed_seed) -> None:
    from src.db.repos import phone_sync

    conn, project = feed_seed
    pairs = conn.execute(
        'SELECT entity_key, subject_key FROM membership_state WHERE project_id = %s '
        "AND subject_kind = 'photo' ORDER BY entity_key, subject_key LIMIT 1000",
        (project,),
    ).fetchall()
    found = _feed_plan(
        conn,
        project,
        phone_sync.S4_MEMBERS,
        {'albums': [a for a, _ in pairs], 'photos': [p for _, p in pairs]},
    )
    assert 'pk_membership_state' in found, found
    assert 'Seq Scan on membership_state' not in found, found


def test_s5_an_ack_reads_the_floor_by_key_and_moves_the_checkpoint_by_key(phone_seed) -> None:
    from src.db.repos import phone_sync

    conn, project, device = phone_seed
    params = {'device': device, 'kind': 1, 'xid': '9000', 'key1': 1, 'key2': 0}
    found = _phone_plan(conn, project, _named(phone_sync.S5_UPSERT), params)
    assert 'Conflict Arbiter Indexes: pk_phone_sync_checkpoints' in found, found
    assert 'Seq Scan on phone_sync_floors' not in found, found


def test_s8_the_cutoff_reads_the_library_s_checkpoints_by_the_project_index(phone_seed) -> None:
    from src.db.repos import phone_sync

    conn, project, _device = phone_seed
    found = _phone_plan(conn, project, _named(phone_sync.S8_CUTOFF), {'days': 60})
    assert 'Seq Scan on phone_sync_checkpoints' not in found, found
    prune = _phone_plan(
        conn, project, _named(phone_sync.S8_PRUNE), {'cutoff': '9000', 'batch': 10_000}
    )
    assert 'ix_phone_sync_marks_pruned' in prune, prune


def test_s10_a_rule_s_photos_walk_photo_state_in_key_order_and_mark_by_key(feed_seed) -> None:
    from src.db.queries.item_filter.scope import Binder
    from src.db.queries.library_filter.exclusions import ExclusionSql
    from src.db.repos import phone_sync
    from src.domain.library_visibility import view_clauses

    conn, project = feed_seed
    scope = _person_scope(project)
    b = Binder(prefix='pm')
    tests = [f'NOT ({w})' for w in view_clauses(scope.exclusion_rules, ExclusionSql(scope, b))]
    covered = phone_sync.S10_COVERED.format(tests=' OR '.join(tests))
    walk = _feed_plan(conn, project, covered, {**b.params, 'after': 0, 'limit': 5000})
    assert 'pk_photo_state' in walk or 'ix_photo_state_added' in walk, walk
    assert 'Sort' not in walk.split('->')[0], walk
    keys = list(range(1, 5001))
    marks = _feed_plan(conn, project, phone_sync.MARK_PHOTOS, {'keys': keys})
    assert 'Seq Scan on photos' not in marks, marks
    assert 'Conflict Arbiter Indexes: pk_phone_sync_marks' in marks, marks
    members = _feed_plan(conn, project, phone_sync.MARK_MEMBERS, {'keys': keys})
    assert 'ix_phone_sync_marks_member_photo' in members, members


def test_the_stack_marks_read_both_runs_by_the_members_primary_key(feed_seed) -> None:
    from src.db.repos import phone_sync

    conn, project = feed_seed
    previous, current = (str(r) for r in conn.near_dup_runs)
    found = _feed_plan(
        conn, project, phone_sync.STACK_CHANGES, {'run': current, 'previous': previous}
    )
    assert found.count('pk_near_dup_members') >= 2, found
    assert 'Seq Scan on near_dup_members' not in found, found


def test_up_the_device_of_an_upload_is_found_by_its_wire_id_key(phone_seed) -> None:
    from src.db.repos.phone_devices import BY_ID_SQL

    conn, project, _device = phone_seed
    found = _phone_plan(conn, project, _named(str(BY_ID_SQL)), {'device': uuid.uuid4()})
    assert 'uq_phone_devices_device_id' in found, found
    assert 'Seq Scan on phone_devices' not in found, found
