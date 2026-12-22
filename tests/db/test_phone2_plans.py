"""Plans of the statements chapter 17 adds (pending the wave run: needs PostgreSQL 18).

Each lane appends one function for each statement it adds (H1 to H6 of the chapter's interface, section 4),
with its own imports: H1 the hints of a page of photos, H2 the upsert of a batch of hints, H3 the memories
that want a draft for a device, H4 the draft of a memory, H5 the ``hdr_kind`` of a page of photos (inside
chapter 16's S2), H6 the shared albums a principal may read. Every plan is explained as the application
role under row-level security (``_app_plan``) at 500,000 photos (``OP_CH2_SEED_DATABASE``) and must name
its index, hold no JIT section and no sequential scan of a large table.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from _site_plan import capturing, check_captured, explain, undone_session


pytestmark = pytest.mark.db

# --- lane B17: H1, H2, H4 over the tables of revision 0048 -----------------------------------------------
#
# H1 is written here and H1 of the repository is checked against it below; H2, H4 and the device names are the
# repository's own constants, so a change to a statement is a change of its plan.

PHOTO_ROWS = 100_000
HINT_KINDS = (
    'labels',
    'quality',
)  # the purge reads 'quality' (the faces purge), so the world holds it
MEMORY_ROWS = 20_000
PAGE = 200
DEVICE_ROWS = 2_000

H1_PAGE = (
    'SELECT photo_key, kind, device_key, model, payload, at FROM phone_hints '
    'WHERE photo_key = ANY(%(photos)s) ORDER BY photo_key, kind'
)


@pytest.fixture(scope='module')
def hint_seed(pg: Any) -> Iterator[tuple[Any, uuid.UUID, list[int], int]]:
    """A library of :data:`PHOTO_ROWS` photos with two hints each and :data:`MEMORY_ROWS` memories with a draft,
    beside a neighbour that holds as many; triggers off while seeding (``session_replication_role``)."""
    import psycopg
    from _plan_seed import analyse
    from _research_seed import make_project
    from _storage_seed import analyser as library_analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'b17-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'b17-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for owner in (project, other):
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                'height, frame, decode_route, source) SELECT %(p)s, gen_random_uuid(), '
                "decode(md5(g::text), 'hex'), 'p/' || g, 10, 4, 3, 1, 'gpu', 'upload' "
                'FROM generate_series(1, %(n)s) g',
                {'p': owner, 'n': PHOTO_ROWS},
            )
            conn.execute(
                'INSERT INTO phone_hints (photo_key, kind, project_id, model, payload) '
                "SELECT p.photo_key, k, p.project_id, 'Vision, iOS 26.1', '{\"labels\": []}'::jsonb "
                'FROM photos p CROSS JOIN unnest(%(kinds)s::text[]) k WHERE p.project_id = %(p)s',
                {'p': owner, 'kinds': list(HINT_KINDS)},
            )
            conn.execute(
                'INSERT INTO phone_devices (project_id, device_id, credential_ref, name, platform, '
                'os_version, app_version) SELECT %(p)s, gen_random_uuid(), gen_random_uuid(), '
                "'phone ' || g, 'ios', '26.1', '1.0' FROM generate_series(1, %(n)s) g",
                {'p': owner, 'n': DEVICE_ROWS},
            )
            conn.execute(
                "INSERT INTO entities (project_id, kind) SELECT %(p)s, 'memory' "
                'FROM generate_series(1, %(n)s)',
                {'p': owner, 'n': MEMORY_ROWS},
            )
            conn.execute(
                'INSERT INTO memory_title_drafts (memory_entity_key, project_id, draft, facts_revision, '
                "state) SELECT entity_key, project_id, 'draft ' || entity_key, 1, 'offered' "
                "FROM entities WHERE project_id = %(p)s AND kind = 'memory'",
                {'p': owner},
            )
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
            "SELECT entity_key, project_id, 'memory', 'm' || entity_key, 'suggested', 2, now() "
            "FROM entities WHERE kind = 'memory'"
        )
        conn.execute(
            'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, score, '
            "title_source, reasons, generator_version, analyser_id) SELECT entity_key, project_id, 'period', "
            "DATE '2026-01-01', DATE '2026-01-08', 1.0, 'template', '[]', 'plan', %s FROM entities "
            "WHERE kind = 'memory'",
            (library_analyser(conn),),
        )
        # the other libraries of a deployment: eight more hold hints of their own, so the project is a tenth of
        # the table and a purge of a kind reads it through the project index, not the whole table
        conn.execute(
            'INSERT INTO phone_hints (photo_key, kind, project_id, model, payload) '
            "SELECT 3000000000 + n * 1000000 + g, k, md5('hint-neighbour-' || n)::uuid, 'Vision, iOS 26.1', "
            '\'{"labels": []}\'::jsonb FROM generate_series(1, 8) n '
            'CROSS JOIN generate_series(1, %(n)s) g CROSS JOIN unnest(%(kinds)s::text[]) k',
            {'n': PHOTO_ROWS, 'kinds': list(HINT_KINDS)},
        )
        conn.execute('SET session_replication_role = DEFAULT')
        analyse(
            conn,
            'photos',
            'phone_hints',
            'phone_devices',
            'entities',
            'entity_state',
            'memory_details',
            'memory_title_drafts',
        )
        photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, PAGE),
            )
        ]
        memory = conn.execute(
            "SELECT min(entity_key) FROM entities WHERE project_id = %s AND kind = 'memory'",
            (project,),
        ).fetchone()
        assert memory is not None
        yield conn, project, photos, memory[0]


def test_h1_the_hints_of_a_page_of_photos_walk_the_primary_key(hint_seed) -> None:
    conn, project, photos, _memory = hint_seed
    found = explain(conn, H1_PAGE, {'photos': photos}, project=project)
    assert 'pk_phone_hints' in found, found
    assert 'Seq Scan on phone_hints' not in found, found


def test_h2_the_upsert_of_a_batch_of_hints_names_the_primary_key_as_its_arbiter(hint_seed) -> None:
    import json

    from src.db.repos import phone_hints

    conn, project, photos, _memory = hint_seed
    rows = [
        {'photo_key': p, 'kind': 'labels', 'model': 'Vision, iOS 26.1', 'payload': {'labels': []}}
        for p in photos
    ]
    statement = (
        phone_hints.UPSERT_HINTS.replace(':project', '%(project)s')
        .replace(':device', '%(device)s')
        .replace('CAST(:rows AS jsonb)', '%(rows)s::jsonb')
    )
    found = explain(
        conn,
        statement,
        {'rows': json.dumps(rows), 'project': project, 'device': None},
        project=project,
    )
    assert 'Conflict Arbiter Indexes: pk_phone_hints' in found, found


def test_h4_the_draft_of_a_memory_is_read_by_the_primary_key(hint_seed) -> None:
    from src.db.repos import phone_hints

    conn, project, _photos, memory = hint_seed
    found = explain(
        conn,
        phone_hints.DRAFT_OF_MEMORY.replace(':memory', '%(memory)s'),
        {'memory': memory},
        project=project,
    )
    assert 'pk_memory_title_drafts' in found, found
    assert 'Seq Scan on memory_title_drafts' not in found, found


def test_the_names_of_the_phones_that_sent_hints_are_read_by_the_primary_key(hint_seed) -> None:
    from src.db.repos import phone_hints

    conn, project, _photos, _memory = hint_seed
    statement = phone_hints.DEVICE_NAMES.replace('CAST(:keys AS bigint[])', '%(keys)s')
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT device_key FROM phone_devices WHERE project_id = %s ORDER BY device_key LIMIT 5',
            (project,),
        )
    ]
    found = explain(conn, statement, {'keys': keys}, project=project)
    assert 'pk_phone_devices' in found, found
    assert 'Seq Scan on phone_devices' not in found, found


def test_h1_in_the_repository_is_the_statement_this_file_explains(hint_seed) -> None:
    from src.db.repos import phone_hints

    conn, project, photos, _memory = hint_seed
    found = explain(
        conn,
        phone_hints.HINTS_OF_PHOTOS.replace('CAST(:photos AS bigint[])', '%(photos)s'),
        {'photos': photos},
        project=project,
    )
    assert 'pk_phone_hints' in found, found


def test_h3_the_memories_that_want_a_draft_walk_the_primary_keys_in_key_order(hint_seed) -> None:
    from src.db.repos import phone_hints

    conn, project, _photos, memory = hint_seed
    statement = (
        phone_hints.MEMORIES_WANTING_DRAFTS.replace(':project', '%(project)s')
        .replace(':after', '%(after)s')
        .replace(':limit', '%(limit)s')
    )
    found = explain(
        conn, statement, {'project': project, 'after': memory, 'limit': 51}, project=project
    )
    assert 'pk_memory_details' in found, found
    assert 'pk_entity_state' in found, found
    assert 'pk_memory_title_drafts' in found, found
    assert 'Seq Scan on memory_details' not in found, found
    assert 'Sort' not in found, found


def test_the_draft_statements_of_the_service_use_the_keys(hint_seed) -> None:
    import json

    from src.db.repos import phone_hints

    conn, project, _photos, memory = hint_seed
    rows = [{'memory_id': str(uuid.uuid4()), 'draft': 'x', 'revision': 2}]
    store = (
        phone_hints.STORE_DRAFTS.replace(':project', '%(project)s')
        .replace(':device', '%(device)s')
        .replace('CAST(:rows AS jsonb)', '%(rows)s::jsonb')
    )
    found = explain(
        conn, store, {'project': project, 'device': None, 'rows': json.dumps(rows)}, project=project
    )
    assert 'uq_entities_entity_id' in found, found
    assert 'Conflict Arbiter Indexes: pk_memory_title_drafts' in found, found
    state = phone_hints.SET_DRAFT_STATE.replace(':state', '%(state)s').replace(
        ':memory', '%(memory)s'
    )
    found = explain(conn, state, {'state': 'used', 'memory': memory}, project=project)
    assert 'pk_memory_title_drafts' in found, found
    conn.execute(
        'SET enable_seqscan = off'
    )  # the project is half the table: show the index the plan can use
    forget = phone_hints.DELETE_DRAFTS.replace(':project', '%(project)s')
    found = explain(conn, forget, {'project': project}, project=project)
    assert 'ix_memory_title_drafts_project_id' in found, found
    conn.execute('RESET enable_seqscan')


def test_the_purge_statements_of_hints_use_the_project_index_and_the_primary_key(hint_seed) -> None:
    from src.db.repos import phone_hints

    conn, project, _photos, _memory = hint_seed
    conn.execute(
        'SET enable_seqscan = off'
    )  # the project is half the table: show the index the plan can use
    chunk = (
        phone_hints.DELETE_KINDS_CHUNK.replace(':project', '%(project)s')
        .replace('CAST(:kinds AS text[])', '%(kinds)s')
        .replace(':limit', '%(limit)s')
    )
    found = explain(
        conn, chunk, {'project': project, 'kinds': ['quality'], 'limit': 100}, project=project
    )
    assert 'ix_phone_hints_project_id' in found, found
    holding = phone_hints.PROJECTS_HOLDING_KINDS.replace('CAST(:kinds AS text[])', '%(kinds)s')
    found = explain(conn, holding, {'kinds': ['quality']}, project=project)
    assert 'ix_phone_hints_project_id' in found, found


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_hint_and_draft_functions_read_their_keys_on_a_filled_world(hint_seed) -> None:
    """The hint and title-draft functions of ``phone_hints`` over hints of every photo and a draft of every
    memory, each run in a rolled-back transaction as the application role."""
    from src.db.repos import phone_hints

    conn, project, photos, memory = hint_seed
    device = conn.execute(
        'SELECT min(device_key) FROM phone_devices WHERE project_id = %s', (project,)
    ).fetchone()[0]
    row = {'photo_key': photos[0], 'kind': 'labels', 'model': 'm', 'payload': {}}
    with capturing() as deployment:
        async with undone_session(None) as session:
            deployment.step('projects holding hints', 'ix_phone_hints_project_id')
            await phone_hints.projects_holding(session, ['quality'])
    check_captured(conn, deployment, project=None, large={'phone_hints'})
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('hints of photos', 'pk_phone_hints')
            await phone_hints.hints_of(session, photos)
            recorder.step('device names', 'pk_phone_devices')
            await phone_hints.device_names(session, [device])
            recorder.step('upsert hints', 'pk_phone_hints')
            await phone_hints.upsert_hints(session, project, device, [row])
            recorder.step('delete the hints of kinds', 'ix_phone_hints_project_id')
            await phone_hints.delete_kinds(session, project, ['quality'], 100)
            recorder.step(
                'memories wanting drafts',
                ['pk_memory_details', 'pk_entity_state', 'pk_memory_title_drafts'],
            )
            await phone_hints.memories_wanting_drafts(session, project, memory, 51)
            recorder.step('draft of a memory', 'pk_memory_title_drafts')
            await phone_hints.draft_of(session, memory)
            recorder.step('store drafts', 'uq_entities_entity_id')
            await phone_hints.store_drafts(
                session,
                project,
                device,
                [{'memory_id': str(uuid.uuid4()), 'draft': 'd', 'revision': 2}],
            )
            recorder.step('set the state of a draft', 'pk_memory_title_drafts')
            await phone_hints.set_draft_state(session, memory, 'used')
    check_captured(
        conn,
        recorder,
        project=project,
        large={
            'phone_hints',
            'memory_title_drafts',
            'memory_details',
            'entity_state',
            'phone_devices',
        },
    )
    with capturing() as forgotten:
        async with undone_session(project) as session:
            forgotten.step('forget the drafts', 'ix_memory_title_drafts_project_id')
            await phone_hints.forget_drafts(session, project)
    conn.execute(
        'SET enable_seqscan = off'
    )  # the project is half the table: show the index the plan can use
    check_captured(conn, forgotten, project=project, large={'memory_title_drafts'})
    conn.execute('RESET enable_seqscan')
