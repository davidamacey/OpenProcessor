"""Plans of the statements of ``src/db/repos/phone_uploads.py`` (Q1 to Q8 of the plan
``docs/design/phone_async_ingest_plan.md`` section 5; pending the wave run: needs PostgreSQL 18).

Each case explains the statement the repository sends (read from the module, so a changed statement is the one
planned) as the application role under row-level security (``_app_plan``), on a library of 2,000 live uploads and 500
refused ones beside 19 neighbours of the same size (50,000 rows). It must name its index, hold no JIT section and no
sequential scan of ``phone_uploads``. The erasure's delete of a refused upload is explained at the end.
"""

from __future__ import annotations

import datetime as dt
import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _site_plan import plan_of

from src.db.repos import erasure, phone_uploads as repo


pytestmark = pytest.mark.db

LIBRARIES = 20
DEVICES = 50
LIVE = 2_000
ORIGINALS = 1_700
"""Of the live rows: 1,400 ``queued`` and 300 ``processing`` originals, then 300 ``waiting`` motion members."""
PROCESSING = 300
FAILED = 500
PAGE = 100
DRAIN = uuid.UUID('00000000-0000-0000-0000-0000000000d1')


_SEED = """
INSERT INTO phone_uploads (project_id, device_key, role, content_sha256, imohash, size_bytes, kept_key, image_id,
                           of_image_id, state, due_at, job_id, last_error_code, last_error_message)
SELECT %(p)s, d.keys[1 + g %% %(devices)s],
       CASE WHEN g BETWEEN %(originals)s + 1 AND %(live)s THEN 'motion' ELSE 'original' END,
       sha256(convert_to(%(p)s::text || ':' || g, 'UTF8')), md5(%(p)s::text || ':' || g), 1000 + g, 'k/' || g,
       CASE WHEN g BETWEEN %(originals)s + 1 AND %(live)s THEN NULL ELSE md5(%(p)s::text || '#' || g)::uuid END,
       CASE WHEN g BETWEEN %(originals)s + 1 AND %(live)s
            THEN md5(%(p)s::text || '#' || (g - %(originals)s))::uuid END,
       CASE WHEN g > %(live)s THEN 'failed'
            WHEN g BETWEEN %(originals)s + 1 AND %(live)s THEN 'waiting'
            WHEN g > %(originals)s - %(processing)s THEN 'processing'
            ELSE 'queued' END,
       now() - (g || ' seconds')::interval,
       CASE WHEN g > %(originals)s - %(processing)s AND g <= %(originals)s THEN %(drain)s END,
       CASE WHEN g > %(live)s THEN 'format_undetected' END,
       CASE WHEN g > %(live)s THEN 'The server could not read this file.' END
FROM generate_series(1, %(live)s + %(failed)s) g,
     (SELECT array_agg(device_key ORDER BY device_key) AS keys FROM phone_devices WHERE project_id = %(p)s) d
"""


@pytest.fixture(scope='module')
def uploads_seed(
    pg: Any,
) -> Iterator[tuple[Any, uuid.UUID, list[int], list[bytes], list[uuid.UUID]]]:
    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project

    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        projects = [make_project(conn, f'u82-{uuid.uuid4().hex[:8]}') for _ in range(LIBRARIES)]
        for p in projects:
            conn.execute(
                'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, os_version, '
                "app_version) SELECT %s, gen_random_uuid(), gen_random_uuid(), 'phone ' || g, 'ios', '26.1', "
                "'1.0' FROM generate_series(1, %s) g",
                (p, DEVICES),
            )
            conn.execute(
                _SEED,
                {
                    'p': p,
                    'devices': DEVICES,
                    'originals': ORIGINALS,
                    'live': LIVE,
                    'processing': PROCESSING,
                    'failed': FAILED,
                    'drain': DRAIN,
                },
            )
        conn.execute('VACUUM (ANALYZE) phone_uploads')
        analyse(conn, 'phone_devices')
        project = projects[0]
        devices = [
            r[0]
            for r in conn.execute(
                'SELECT device_key FROM phone_devices WHERE project_id = %s ORDER BY device_key LIMIT %s',
                (project, PAGE),
            )
        ]
        rows = conn.execute(
            'SELECT content_sha256, image_id FROM phone_uploads WHERE project_id = %s '
            "AND role = 'original' AND state = 'queued' ORDER BY upload_key LIMIT %s",
            (project, PAGE),
        ).fetchall()
        yield conn, project, devices, [bytes(r[0]) for r in rows], [r[1] for r in rows]


def _uses(found: str, index: str) -> None:
    assert index in found, found
    assert 'Seq Scan on phone_uploads' not in found, found


def test_q1_the_insert_arbitrates_on_the_content_key(uploads_seed) -> None:
    conn, project, devices, _shas, _ids = uploads_seed
    found = plan_of(
        conn,
        str(repo.INSERT_SQL),
        {
            'project': project,
            'device': devices[0],
            'role': 'original',
            'sha': bytes(32),
            'imohash': 'a' * 32,
            'size': 10,
            'kept': 'k',
            'extension': '',
            'image': uuid.uuid4(),
            'of': None,
            'local_ref': None,
            'client_name': None,
            'state': 'queued',
        },
        project=project,
    )
    assert 'Conflict Arbiter Indexes: uq_phone_uploads_content' in found, found


def test_q2_an_original_by_its_id_is_read_and_locked_by_the_partial_unique_index(
    uploads_seed,
) -> None:
    conn, project, _devices, _shas, ids = uploads_seed
    found = plan_of(
        conn, str(repo.LOCK_ORIGINAL_SQL), {'project': project, 'image': ids[0]}, project=project
    )
    _uses(found, 'uq_phone_uploads_original_id')
    found = plan_of(
        conn, str(repo.LIVE_ORIGIN_IDS_SQL), {'project': project, 'ids': ids}, project=project
    )
    _uses(found, 'uq_phone_uploads_original_id')


def test_q3_the_claim_and_the_due_probe_walk_the_due_index_in_order(uploads_seed) -> None:
    conn, project, _devices, _shas, _ids = uploads_seed
    claim = plan_of(
        conn, str(repo.CLAIM_SQL), {'project': project, 'job': DRAIN, 'n': 4}, project=project
    )
    _uses(claim, 'ix_phone_uploads_due')
    walk = claim[
        claim.index('CTE due') : claim.index('Nested Loop')
    ]  # past it only the claimed rows
    assert 'LockRows' in walk, claim
    assert 'Sort' not in walk, claim
    _uses(
        plan_of(conn, str(repo.HAS_DUE_SQL), {'project': project}, project=project),
        'ix_phone_uploads_due',
    )


def test_q4_the_members_of_an_original_are_found_by_the_waiting_index(uploads_seed) -> None:
    conn, project, _devices, _shas, ids = uploads_seed
    release = plan_of(
        conn, str(repo.RELEASE_MEMBERS_SQL), {'project': project, 'ids': ids}, project=project
    )
    _uses(release, 'ix_phone_uploads_waiting')
    fail = plan_of(
        conn,
        str(repo.FAIL_MEMBERS_SQL),
        {'project': project, 'ids': ids, 'code': 'upload_original_not_stored', 'message': 'm'},
        project=project,
    )
    _uses(fail, 'ix_phone_uploads_waiting')


def test_q5_a_page_of_devices_is_two_reads_on_the_device_index(uploads_seed) -> None:
    conn, project, devices, _shas, ids = uploads_seed
    _uses(
        plan_of(
            conn,
            str(repo.DEVICE_COUNTS_SQL),
            {'project': project, 'keys': devices},
            project=project,
        ),
        'ix_phone_uploads_device',
    )
    _uses(
        plan_of(
            conn, str(repo.DEVICE_NOTES_SQL), {'project': project, 'keys': devices}, project=project
        ),
        'ix_phone_uploads_device',
    )
    _uses(
        plan_of(
            conn,
            str(repo.DELETE_FAILED_OF_DEVICE_SQL),
            {'project': project, 'device': devices[0]},
            project=project,
        ),
        'ix_phone_uploads_device',
    )
    _uses(
        plan_of(
            conn,
            str(repo.DELETE_FAILED_ORPHANS_SQL),
            {'project': project, 'before': dt.datetime.now(dt.UTC)},
            project=project,
        ),
        'ix_phone_uploads_device',
    )
    _uses(
        plan_of(
            conn,
            str(repo.RETRY_GIVEN_UP_SQL),
            {
                'project': project,
                'before': dt.datetime.now(dt.UTC),
                'code': 'processing_failed',
                'crashes': 2,
            },
            project=project,
        ),
        'ix_phone_uploads_device',
    )
    _uses(
        plan_of(
            conn,
            str(repo.MEMBERS_WAIT_AGAIN_SQL),
            {'project': project, 'ids': ids, 'code': 'upload_original_not_stored'},
            project=project,
        ),
        'ix_phone_uploads_device',
    )


def test_q6_the_live_count_is_bounded_and_reads_an_index(uploads_seed) -> None:
    conn, project, _devices, _shas, _ids = uploads_seed
    found = plan_of(
        conn, str(repo.LIVE_COUNT_SQL), {'project': project, 'cap': 2000}, project=project
    )
    assert 'Limit' in found, found
    assert 'Seq Scan on phone_uploads' not in found, found
    assert 'Index' in found, found


def test_q7_verify_reads_the_rows_of_a_set_of_hashes_by_the_content_key(uploads_seed) -> None:
    conn, project, _devices, shas, _ids = uploads_seed
    _uses(
        plan_of(
            conn, str(repo.BY_CONTENT_SQL), {'project': project, 'shas': shas}, project=project
        ),
        'uq_phone_uploads_content',
    )


def test_q8_the_rows_of_a_dead_drain_are_found_by_the_processing_index(uploads_seed) -> None:
    conn, project, _devices, _shas, _ids = uploads_seed
    reset = plan_of(
        conn,
        str(repo.RESET_DEAD_SQL),
        {
            'project': project,
            'max_crashes': 3,
            'code': 'processing_failed',
            'message': 'm',
        },
        project=project,
    )
    _uses(reset, 'ix_phone_uploads_processing')
    _uses(
        plan_of(conn, str(repo.HAS_OPEN_SQL), {'project': project}, project=project),
        'ix_phone_uploads_due',
    )
    finish = plan_of(
        conn,
        str(repo.FINISH_STORED_SQL),
        {'project': project, 'job': DRAIN, 'keys': [1, 2, 3]},
        project=project,
    )
    assert 'pk_phone_uploads' in finish, finish


def test_the_statements_that_settle_one_claimed_row_find_it_by_its_primary_key(
    uploads_seed,
) -> None:
    conn, project, _devices, _shas, _ids = uploads_seed
    requeue = plan_of(
        conn,
        str(repo.REQUEUE_FAILED_SQL),
        {'project': project, 'key': 1, 'state': 'queued'},
        project=project,
    )
    assert 'pk_phone_uploads' in requeue, requeue
    defer = plan_of(
        conn,
        str(repo.DEFER_SQL),
        {
            'project': project,
            'job': DRAIN,
            'keys': [1, 2, 3],
            'pause': 30,
            'code': 'c',
            'message': 'm',
        },
        project=project,
    )
    assert 'pk_phone_uploads' in defer, defer
    fail = plan_of(
        conn,
        str(repo.FAIL_SQL),
        {
            'project': project,
            'job': DRAIN,
            'keys': [1, 2, 3],
            'codes': ['c', 'c', 'c'],
            'messages': ['m', 'm', 'm'],
        },
        project=project,
    )
    assert 'pk_phone_uploads' in fail, fail


def test_the_erasure_statement_that_names_a_refused_upload_uses_the_partial_unique_index(
    uploads_seed,
) -> None:
    conn, project, _devices, _shas, ids = uploads_seed
    refused = plan_of(
        conn, str(erasure._EXPLICIT['phone_uploads']), {'p': project, 'wires': ids}, project=project
    )
    _uses(refused, 'uq_phone_uploads_original_id')


def test_the_erasure_count_of_an_original_reads_the_uploads_by_the_content_key(
    uploads_seed,
) -> None:
    conn, project, _devices, shas, _ids = uploads_seed
    found = plan_of(
        conn,
        str(erasure._ROWS_NAMING_ORIGINAL),
        {'p': project, 'hexes': [s.hex() for s in shas], 'shas': list(shas)},
        project=project,
    )
    assert 'uq_phone_uploads_content' in found, found
    assert 'Seq Scan on phone_uploads' not in found, found
