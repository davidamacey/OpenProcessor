"""Combine on the record: the world the combine tests seed sources with (needs PostgreSQL 18; pending
the wave run), and the plans of the reads a combine makes (added with the plan tests)."""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project, seed_item_rows, seed_photos
from _site_plan import assert_plan, plan_of
from _storage_seed import analyser
from fixtures.job_rows import sql
from fixtures.seed_cache import Seed, seed_handle
from projects.combine.world import RecordWorld
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.db.repos import combine_reads as reads
from src.db.repos.claims import _OF_PHOTOS, combine_origin_claims_statement
from src.db.repos.near_dup_holdout import _COHORT_SQL, NO_CLASS_STRATUM
from src.db.repos.photo_provenance import provenance_of_photos_statement
from src.db.repos.photos import NewPhoto, PhotoIdentity, photos_by_sha256_statement
from src.db.repos.vector_stream import vector_rows_select_sql
from src.db.session import async_session_factory, project_tx
from src.services.curation.ingest_index import store_new_photos
from src.services.projects.combine import source


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

ROWS = 100_000
"""Photos, and items, in each of the two seeded projects."""
PAGE = 200
FROZEN_EVERY = 20

TIMEOUT_S = 1200
pytestmark = [
    pytest.mark.db,
    # the module's seed (2 x ROWS photos and items, ``PG_SEED``) is built on the first run of a cold
    # cache: about 130 s alone, past the default 400 s under -n 2 load; this is a bound on that
    # setup (about 9x headroom over the alone run), not on any measured statement
    pytest.mark.timeout(TIMEOUT_S),
]


@pytest.fixture
def record_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pg_env: Any,
    bound_async_engine: Any,
    api_async_engine: Any,
) -> RecordWorld:
    """Projects get unique slugs, so the module's big plan-test projects stay (the ``pg_registry``
    fixture would truncate them)."""
    return RecordWorld(tmp_path, monkeypatch, pg_env)


def _photo(n: int, *, image: int | None = None, **extra: Any) -> NewPhoto:
    return NewPhoto(
        image_id=f'{image or n:032x}',
        imohash=bytes([n]) * 16,
        content_sha256=bytes([n]) * 32,
        storage_key=f'source/{n}.jpg',
        size_bytes=10,
        width=4,
        height=3,
        frame=1,
        decode_route='gpu',
        source='test',
        **extra,
    )


@pytest.mark.asyncio
async def test_store_new_photos_decides_each_row_and_keeps_the_source_columns(
    record_world: RecordWorld,
) -> None:
    record = await record_world.project('store-a', ['car'])
    assert record.id is not None
    assert record.lock_key is not None
    first = _photo(1, client_metadata={'k': 1}, source_state='missing')
    plain = _photo(2)
    async with async_session_factory()() as session, project_tx(session, record.id):
        answer = await store_new_photos(session, record.id, record.lock_key, [first, plain, plain])
    assert set(answer.stored) == {first.image_id, plain.image_id}
    assert (answer.duplicate, answer.taken, answer.raced) == ({}, set(), set())

    same_bytes = _photo(1, image=9)  # the project holds these bytes under another id
    other_bytes = _photo(3, image=2)  # an id the project holds for other bytes
    async with async_session_factory()() as session, project_tx(session, record.id):
        again = await store_new_photos(
            session, record.id, record.lock_key, [same_bytes, other_bytes, _photo(4)]
        )
    assert again.duplicate == {same_bytes.image_id: first.image_id}
    assert again.taken == {other_bytes.image_id}
    assert set(again.stored) == {_photo(4).image_id}

    # an unframed photo is checked for duplicate and taken first, and answered unframed otherwise
    held_unframed = PhotoIdentity(_photo(1, image=8).image_id, bytes([1]) * 16, bytes([1]) * 32)
    clash = PhotoIdentity(plain.image_id, bytes([6]) * 16, bytes([6]) * 32)
    fresh = PhotoIdentity(_photo(7).image_id, bytes([7]) * 16, bytes([7]) * 32)
    async with async_session_factory()() as session, project_tx(session, record.id):
        third = await store_new_photos(
            session, record.id, record.lock_key, [], [held_unframed, clash, fresh]
        )
    assert third.duplicate == {held_unframed.image_id: first.image_id}
    assert third.taken == {clash.image_id}
    assert third.unframed == {fresh.image_id}
    assert third.stored == {}

    rows = sql(
        record_world.pg,
        'SELECT source_state, client_metadata::text, client_metadata IS NULL FROM photos '
        'WHERE project_id = %s ORDER BY photo_key',
        record.id,
    )
    assert rows == [
        ('missing', '{"k": 1}', False),
        ('present', None, True),
        ('present', None, True),
    ]


@pytest.mark.asyncio
async def test_the_world_seeds_sources_through_the_real_paths(record_world: RecordWorld) -> None:
    world = record_world
    await world.project('src-a', ['car', 'truck'])
    await world.project('src-b', ['truck', 'car'])
    assert world.registry_ids('src-a')['car'] != world.registry_ids('src-b')['car']

    image, (labelled, frozen, machine) = await world.add_image(
        'src-a',
        items=[
            {'bbox': [0.1, 0.1, 0.4, 0.4], 'cls': 'truck'},
            {'bbox': [0.5, 0.5, 0.9, 0.9], 'cls': 'car', 'holdout': True},
            {'bbox': [0.2, 0.6, 0.4, 0.9]},
        ],
    )
    drawn = await world.draw('src-a', image, [0.6, 0.1, 0.9, 0.3], 'car')
    items = world.items('src-a')
    assert set(items) == {labelled, frozen, machine, drawn}
    assert items[labelled]['class_name'] == 'truck'
    assert items[labelled]['class_source'] == 'human'
    assert items[frozen]['test_holdout'] is True
    assert items[machine]['class_name'] is None
    assert items[drawn]['class_validated'] is True
    assert {d['image_id'] for d in items.values()} == {image}

    await world.import_dataset(
        'src-b',
        {
            'train': {'one': ['0 0.5 0.5 0.2 0.2'], 'blank': []},
            'test': {'two': ['1 0.4 0.4 0.2 0.2']},
        },
        ['truck', 'car'],
    )
    photos = world.images('src-b')
    assert sorted(p['dataset_split'] for p in photos.values()) == ['test', 'train', 'train']
    assert [p['import_label_state'] for p in photos.values()].count('negative') == 1
    assert {d['class_name'] for d in world.items('src-b').values()} == {'truck', 'car'}

    # a project's reads never show another project's rows
    assert not set(items) & set(world.items('src-b'))
    before = world.snapshot('src-a')
    assert before['photos'] == 1
    assert before['items'] == 4
    assert world.snapshot('src-a') == before


# ---- isolation: a source is read in one read-only snapshot and never shows another project ----


@pytest.mark.asyncio
async def test_a_write_inside_a_source_pages_transaction_is_refused(
    record_world: RecordWorld,
) -> None:
    record = await record_world.project('iso-a', ['car'])
    async with async_session_factory()() as session, project_tx(session, record.id):
        await session.connection(execution_options=dict(source.READ_ONLY_SNAPSHOT))
        with pytest.raises(DBAPIError) as refused:
            await session.execute(
                text('INSERT INTO class_registries (project_id, next_class_id) VALUES (:p, 1)'),
                {'p': record.id},
            )
    assert getattr(refused.value.orig, 'sqlstate', None) == '25006'


@pytest.mark.asyncio
async def test_a_source_read_never_returns_another_projects_rows(
    record_world: RecordWorld,
) -> None:
    mine = await record_world.project('iso-b', ['car'])
    await record_world.project('iso-c', ['car'])
    box = {'bbox': [0.1, 0.1, 0.5, 0.5], 'cls': 'car'}
    image, _ = await record_world.add_image('iso-b', items=[box])
    await record_world.add_image('iso-c', items=[box])
    await record_world.add_image('iso-c', items=[box])
    page = await source.read_page(mine, after=0, limit=50, include='all', with_vectors=False)
    assert [p.image_id for p in page.photos] == [image]
    assert page.exhausted
    assert {i.keys.photo_key for p in page.photos for i in p.items} == {page.photos[0].photo_key}


# ---- plans: each read names its index and reads no large table in full ----
# The seed is two projects of ROWS photos and items; ANALYZE runs after it and no planner option is
# set. A plan that would need ten million rows to show its index is a gate item (the chapter's size).


def _seed_big(conn: psycopg.Connection) -> dict[str, Any]:
    """Two projects of ROWS photos, one item each (half validated, a quarter by a person), a class
    claim per item, a frozen claim on every FROZEN_EVERY-th (a tenth of them withdrawn), a combine
    provenance row on four photos in ten, and one row of every result table on one item in ten."""
    det = analyser(conn)
    # The first project's id sorts above the second's. pg_stats takes ``project_id``'s correlation
    # from that order (+1.0 when the first block is the smaller id, -0.5 when it is the larger),
    # and the planner costs the project-led ``ix_detections_class_name`` (a skip scan: one
    # analyser, a few class names) by it: random ids made ``detections`` flip between that
    # index and ``uq_detections_item_analyser`` from one run to the next.
    projects = sorted((new_project(conn) for _ in range(2)), reverse=True)
    seed_photos(conn, projects, ROWS)  # keys alternate between the projects
    frozen = {}
    for project in projects:
        frozen[project] = _seed(conn, project, det)
    # vacuum once so the planner's page and visibility numbers are the settled ones, not
    # whatever autovacuum has reached; the same pass analyses every table the plans read
    conn.execute('VACUUM (ANALYZE)')
    target = projects[1]
    floors = conn.execute(
        'SELECT (SELECT min(photo_key) FROM photos WHERE project_id = %s), '
        '(SELECT min(item_key) FROM items WHERE project_id = %s)',
        (target, target),
    ).fetchone()
    assert floors is not None
    return {
        'a': str(target),
        'frozen_op': {str(project): str(op) for project, op in frozen.items()},
        'photo_floor': floors[0],
        'item_floor': floors[1],
    }


PG_SEED = Seed(
    _seed_big,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'label_operations',
        'claims',
        'photo_provenance',
        'detections',
        'class_opinions',
        'item_region_results',
        'probe_predictions',
        'item_scores',
        'item_projections',
        'assist_answers',
        'item_notes',
        'region_boxes',
        'box_texts',
        'photo_capture',
        'photo_derivatives',
        'analysis_ledger',
        'photo_state',
    ),
)


@pytest.fixture(scope='module')
def big(pg: Any) -> Iterator[Any]:
    """The seeded world (``_seed_big``) with a connection on it."""
    from types import SimpleNamespace

    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        target = uuid.UUID(handle['a'])
        yield SimpleNamespace(
            conn=conn,
            a=target,
            frozen_op={uuid.UUID(k): uuid.UUID(v) for k, v in handle['frozen_op'].items()},
            photo_floor=handle['photo_floor'],
            item_floor=handle['item_floor'],
        )


def _seed(conn: Any, project: uuid.UUID, det: int) -> uuid.UUID:
    seed_item_rows(conn, project)
    # the rewrite is part of the world the R1 plan is asserted on (it leaves the photos heap
    # larger than its live rows, so the planner takes the project index over a primary-key walk)
    conn.execute(
        "UPDATE photos SET content_sha256 = decode(md5(photo_key::text) || md5(photo_key::text || 'x'), 'hex') "
        'WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        "UPDATE item_state SET class_source = 'human' "
        'WHERE project_id = %s AND class_validated AND item_key %% 4 < 2',
        (project,),
    )
    ops = [uuid.uuid4() for _ in range(30)]
    frozen_op = uuid.uuid4()
    for op in (*ops, frozen_op):
        conn.execute(
            'INSERT INTO label_operations (id, project_id, kind, status, params, created_by) '
            "VALUES (%s, %s, 'combine', 'written', '{}', 'test')",
            (op, project),
        )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
        'subject_crop_id, subject_bbox, subject_frame, payload) '
        "SELECT project_id, 'human', 'api', (%s::uuid[])[1 + photo_key %% 30], 'class_set', 'item', "
        "photo_key, crop_id, '{0.1,0.1,0.5,0.5}'::real[], 1, %s::jsonb FROM items WHERE project_id = %s",
        (
            ops,
            '{"class_name": "car", "label_source": "human", "via": "single", "labeler": "human"}',
            project,
        ),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, photo_key, '
        'subject_crop_id, subject_bbox, subject_frame, payload) '
        "SELECT project_id, 'combine', 'combine:job', %s, 'holdout_frozen', 'item', photo_key, "
        "crop_id, '{0.1,0.1,0.5,0.5}'::real[], 1, %s::jsonb FROM items "
        'WHERE project_id = %s AND item_key %% %s = 0',
        (frozen_op, '{"freeze_id": "job", "machine_class": null}', project, FROZEN_EVERY),
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, withdraws_claim_id) '
        "SELECT project_id, 'human', 'api', 'withdraw', 'claim', claim_id FROM claims "
        "WHERE project_id = %s AND kind = 'holdout_frozen' AND (photo_key / 2) %% 10 = 0",
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
        'origin_image_id) SELECT photo_key, project_id, %s, %s, gen_random_uuid() FROM photos '
        'WHERE project_id = %s AND (photo_key / 2) %% 10 < 4',
        ('combine', 'other', project),
    )
    _seed_results(conn, project, det)
    return frozen_op


def _seed_results(conn: Any, project: uuid.UUID, det: int) -> None:
    """One row of each result table on the items whose key ends in 0, and of each photo table on the
    photos whose key ends in 0; the folded state of every photo."""
    where = 'FROM items WHERE project_id = %s AND item_key %% 10 = 0'
    conn.execute(
        'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name, '
        f"confidence) SELECT project_id, photo_key, item_key, %s, '{{0.1,0.1,0.5,0.5}}'::real[], 'car', 0.9 {where} "
        # in key order, as the pipeline writes them: the heap's item_key correlation is then 1.0 in
        # every run, not what the photo rewrite above left of the items' physical order
        'ORDER BY item_key',
        (det, project),
    )
    for statement in (
        "INSERT INTO class_opinions (item_key, project_id, source, analyser_id, class_name, outcome) SELECT item_key, project_id, 'vlm', %s, 'car', 'matched' ",
        "INSERT INTO item_region_results (item_key, project_id, analyser_id, status) SELECT item_key, project_id, %s, 'detected' ",
        'INSERT INTO probe_predictions (item_key, project_id, analyser_id) SELECT item_key, project_id, %s ',
        "INSERT INTO item_scores (item_key, project_id, kind, analyser_id, score) SELECT item_key, project_id, 'uniqueness', %s, 0.5 ",
        'INSERT INTO item_projections (item_key, project_id, analyser_id, x, y) SELECT item_key, project_id, %s, 0.1, 0.2 ',
        'INSERT INTO assist_answers (item_key, project_id, analyser_id, run_id, run_created_at) SELECT item_key, project_id, %s, gen_random_uuid(), now() ',
        "INSERT INTO item_notes (project_id, item_key, kind, analyser_id, body) SELECT project_id, item_key, 'proposal', %s, '{}' ",
        "INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, state) SELECT project_id, item_key, 'b1', %s, 1, '{0,0,1,1}'::real[], 'proposed' ",
    ):
        conn.execute(statement + where, (det, project))
    conn.execute(
        'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text) '
        "SELECT box_key, project_id, 'ocr', %s, 'abc' FROM region_boxes WHERE project_id = %s",
        (det, project),
    )
    # keys alternate between the two projects: halve them first, or one project gets every row
    photos = 'FROM photos WHERE project_id = %s AND (photo_key / 2) %% 10 = 0'
    for statement in (
        "INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status) SELECT photo_key, project_id, %s, 'ok' ",
        'INSERT INTO photo_derivatives (photo_key, project_id, analyser_id, aspect) SELECT photo_key, project_id, %s, 1.3 ',
        "INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) SELECT photo_key, project_id, 'detector', %s, 'done' ",
    ):
        conn.execute(statement + photos, (det, project))
    conn.execute(  # a library folds one for each of its photos
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'SELECT photo_key, project_id, 1, now() FROM photos WHERE project_id = %s',
        (project,),
    )


def _leading(conn: Any, table: str, column: str) -> list[str]:
    """The indexes of ``table`` led by ``column``, or by ``project_id`` then ``column`` (the project
    predicate every statement also names): the keys a keyed read can use; the plan must name one."""
    rows = conn.execute('SELECT indexname, indexdef FROM pg_indexes WHERE tablename = %s', (table,))
    found = [n for n, d in rows.fetchall() if re.search(rf'\((project_id, )?{column}\b', d)]
    assert found, f'{table} has no index led by {column}'
    return found


def _page(big: Any, project: uuid.UUID) -> tuple[list[int], list[int]]:
    """A page of PAGE contiguous photos in the middle of the key order and their items."""
    photos = [
        r[0]
        for r in big.conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key '
            'OFFSET 5000 LIMIT %s',
            (project, PAGE),
        )
    ]
    items = [
        r[0]
        for r in big.conn.execute(
            'SELECT item_key FROM items WHERE photo_key = ANY(%s) ORDER BY item_key', (photos,)
        )
    ]
    return photos, items


def test_r1_a_source_page_walks_the_photo_key_index(big: Any) -> None:
    plan = plan_of(big.conn, reads.source_photos_statement(big.a, big.photo_floor + 5000, PAGE))
    # The two projects' keys alternate, so only ``ix_photos_project_photo`` serves the page.
    assert_plan(plan, ('ix_photos_project_photo',), never_scanned=('photos',))


def test_r2_the_pages_items_use_the_photo_key_index(big: Any) -> None:
    photos, _items = _page(big, big.a)
    plan = plan_of(big.conn, reads.items_of_photos_statement(big.a, photos))
    assert_plan(plan, ('ix_items_photo_key',), never_scanned=('items',))


def test_r2s_the_pages_item_states_use_the_photo_rank_index(big: Any) -> None:
    photos, _items = _page(big, big.a)
    plan = plan_of(big.conn, reads.item_states_of_photos_statement(big.a, photos))
    assert_plan(plan, ('ix_item_state_photo_rank',), never_scanned=('item_state',))


def test_r3_the_pages_claims_use_the_photo_index(big: Any) -> None:
    photos, _items = _page(big, big.a)
    plan = plan_of(big.conn, _OF_PHOTOS.bindparams(photos=photos))
    assert_plan(plan, ('ix_claims_photo',), never_scanned=('claims',))


def test_r3p_and_r5_the_provenance_of_a_set_uses_the_source_key(big: Any) -> None:
    photos, _items = _page(big, big.a)
    statement = provenance_of_photos_statement(big.a, photos, kinds=('import', 'combine'))
    assert_plan(
        plan_of(big.conn, statement),
        ('uq_photo_provenance_source',),
        never_scanned=('photo_provenance',),
    )


@pytest.mark.parametrize('table', list(reads.ITEM_RESULT_MODELS))
def test_r6_each_result_table_is_read_by_a_key_led_by_item_key(big: Any, table: str) -> None:
    _photos, items = _page(big, big.a)
    plan = plan_of(big.conn, reads.item_result_statement(table, big.a, items))
    assert_plan(plan, ('|'.join(_leading(big.conn, table, 'item_key')),), never_scanned=(table,))


def test_r6_box_texts_are_read_by_a_key_led_by_box_key(big: Any) -> None:
    boxes = [
        r[0]
        for r in big.conn.execute(
            'SELECT box_key FROM region_boxes WHERE project_id = %s ORDER BY box_key LIMIT 500',
            (big.a,),
        )
    ]
    plan = plan_of(big.conn, reads.box_text_statement(big.a, boxes))
    assert_plan(
        plan, ('|'.join(_leading(big.conn, 'box_texts', 'box_key')),), never_scanned=('box_texts',)
    )


@pytest.mark.parametrize(
    ('table', 'statement'),
    [
        ('photo_capture', reads.capture_statement),
        ('photo_derivatives', reads.derivative_statement),
        ('analysis_ledger', reads.ledger_statement),
        ('photo_state', reads.effective_statement),
    ],
)
def test_r7_and_r8_a_photos_rows_are_read_by_the_primary_key(
    big: Any, table: str, statement: Any
) -> None:
    photos, _items = _page(big, big.a)
    plan = plan_of(big.conn, statement(big.a, photos))
    assert_plan(plan, ('|'.join(_leading(big.conn, table, 'photo_key')),), never_scanned=(table,))


def test_r9_the_recompute_cohort_walks_the_item_state_key(big: Any) -> None:
    statement = _COHORT_SQL.bindparams(
        project=big.a, after=big.item_floor + ROWS // 2, limit=1000, no_class=NO_CLASS_STRATUM
    )
    assert_plan(plan_of(big.conn, statement), ('pk_item_state',), never_scanned=('item_state',))


def test_r10_the_frozen_crop_ids_of_a_job_use_the_operation_key(big: Any) -> None:
    plan = plan_of(big.conn, reads.frozen_crop_ids_statement([big.frozen_op[big.a]]))
    assert_plan(plan, ('uq_claims_op_subject',), never_scanned=('claims',))


def test_r12_the_item_wires_combine_claims_use_the_photo_and_withdraw_indexes(big: Any) -> None:
    photos, _items = _page(big, big.a)
    plan = plan_of(big.conn, combine_origin_claims_statement(photos))
    assert_plan(plan, ('ix_claims_photo',), never_scanned=('claims',))
    assert 'uq_claims_withdraws' in plan, plan


def test_r11_the_targets_revisions_are_read_by_the_item_state_key(big: Any) -> None:
    _photos, items = _page(big, big.a)
    plan = plan_of(big.conn, reads.target_revisions_statement(items))
    assert_plan(plan, ('pk_item_state',), never_scanned=('item_state',))


def test_p1_the_probe_of_an_earlier_source_reads_the_sha256_index(big: Any) -> None:
    shas = [bytes.fromhex(uuid.uuid4().hex * 2) for _ in range(PAGE)]
    plan = plan_of(big.conn, photos_by_sha256_statement(big.a, shas))
    assert_plan(plan, ('uq_photos_sha256',), never_scanned=('photos',))


@pytest.mark.parametrize(
    ('statement', 'indexes'),
    [
        (reads.PIN_UPDATED_SQL, ['ix_item_state_updated']),
        (reads.PIN_PHOTO_SQL, ['ix_photos_project_photo']),
        (reads.PIN_TOTAL_SQL, ['sum_items']),
    ],
)
def test_p3_each_read_of_the_source_pin_is_an_index_read(
    big: Any, statement: Any, indexes: list[str]
) -> None:
    plan = plan_of(big.conn, statement.bindparams(project=big.a))
    assert_plan(
        plan,
        ('|'.join(indexes),),
        never_scanned=(
            'item_state',
            'photos',
            'claims',
        ),
    )


def test_r4_a_vector_rows_read_uses_the_vector_tables_primary_key(pg: Any) -> None:
    from _vector_world import _space, new_project as new_vector_project, service_env

    from src.domain.embedding_spaces import Target

    # service_env syncs the encoder catalog, so the project's spaces resolve on any worker, first or alone
    with service_env(pg):
        project = new_vector_project()
        space = _space(project, Target.ITEM)
    table, dim = space.vector_table, space.dim
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute(
            f'INSERT INTO {table} (subject_key, project_id, input_rev, embedding) '
            f'SELECT g, %s, 0, CAST(CAST(array_fill(0.5::real, ARRAY[{dim}]) AS vector({dim})) '
            f'AS halfvec({dim})) FROM generate_series(1, 30000) g',
            (project,),
        )
        conn.execute(f'ANALYZE {table}')
        statement = text(vector_rows_select_sql(table)).bindparams(
            stream_project=project, stream_keys=list(range(5000, 5200))
        )
        plan = plan_of(conn, statement)
    assert re.search(r'Index (Only )?Scan using \w+', plan), plan
    assert 'Seq Scan' not in plan, plan
