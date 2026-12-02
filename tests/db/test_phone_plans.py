"""Plans of the statements chapter 16 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (S1 to S11 of the chapter's interface), with
its own imports. Every plan is explained as the application role under row-level security
(``_app_plan``) and must name its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _app_plan import app_explain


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


@pytest.fixture(scope='module')
def phone_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID, int]]:
    """A library of :data:`MARK_ROWS` marks (one in ten a tombstone), :data:`PHOTO_ROWS` photos and
    :data:`DEVICES` devices with their checkpoints, beside a neighbour that holds as many marks and photos
    and :data:`OTHER_DEVICES` devices; triggers off while seeding (``session_replication_role``)."""
    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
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
        analyse(conn, 'phone_sync_marks', 'photos', 'phone_devices', 'phone_sync_checkpoints')
        found = conn.execute(
            'SELECT min(device_key) FROM phone_devices WHERE project_id = %s', (project,)
        ).fetchone()
        assert found is not None
        yield conn, project, found[0]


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
