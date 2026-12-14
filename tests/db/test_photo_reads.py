"""The photo page, the card counts, the map grid and the analyser names read by their index and
never scan the large photo tables (15b P6 and P15, indexes X9, X12, X13, X14, X24).

The gate runs it on the 10-million seed. Here one project of ROWS photos sits among a filler
project FILLER_FACTOR times larger (100,000 photo rows), the planner keeps its defaults, and each
statement must name its index and hold no sequential scan of a photo table.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain, app_plan_with_bodies
from _item_read_support import seed_item_rows, sorted_rows
from _site_plan import bulk_projects, capturing, check_captured, undone_session

from src.db.queries.item_filter.photos import PhotoBinder, in_box
from src.db.queries.keyset import SortKey, SortSpec
from src.db.repos import photo_reads
from src.db.repos.photo_reads import (
    PageFilter,
    PageSegment,
    PhotoFilterSql,
    map_grid_statement,
    page_statement,
)
from src.domain.geo_box import GeoBox
from src.domain.tallies import KIND_PHOTOS
from src.domain.wire_ids import to_wire


pytestmark = pytest.mark.db

ROWS = 2000
FIRST_ROW = '0001'
FILLER_FACTOR = 50
INTERLEAVE_ROUNDS = 8


def _pg(sql: str) -> str:
    return re.sub(r'(?<!:):([a-z_]\w*)', r'%(\1)s', sql)


def _seed(conn: Any) -> uuid.UUID:
    """Seed the project under test (ROWS photos), by default among a filler project FILLER_FACTOR
    times larger with interleaved photo keys, so a project filter is selective and the planner
    prefers the project indexes over the primary key."""
    project, filler_project = _new_project(conn), _new_project(conn)
    projects = [project, filler_project]
    conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES '
        "('capture_parser', 'plan-test', '1', %s) ON CONFLICT DO NOTHING",
        ('d' * 64,),
    )
    analyser = conn.execute(
        "SELECT analyser_id FROM analysers WHERE name = 'plan-test'"
    ).fetchone()[0]
    step = ROWS // INTERLEAVE_ROUNDS
    writers = [(project, step), (filler_project, step * FILLER_FACTOR)]
    for start in range(1, ROWS + 1, step):
        for who, count in writers:
            conn.execute(
                'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, '
                'height, frame, decode_route, source) SELECT %s, gen_random_uuid(), '
                "decode(md5(g::text), 'hex'), 'store/' || lpad(g::text, 6, '0') || '.jpg', 10, 640, "
                "480, 1, 'gpu', 'test' FROM generate_series(CAST(%s AS int), CAST(%s AS int)) g",
                (who, (start - 1) // step * count + 1, (start - 1) // step * count + count),
            )
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, taken_local, exif_status, '
        'lat, lon) SELECT photo_key, project_id, %s, now()::timestamp - photo_key * interval '
        "'1 minute', 'ok', 10 + (photo_key %% 50) * 0.1, 20 + (photo_key %% 70) * 0.1 FROM photos "
        'WHERE project_id = ANY(%s)',
        (analyser, projects),
    )
    conn.execute(
        'INSERT INTO photo_counts (photo_key, project_id, items, labeled, validated, unlabeled, '
        'in_holdout) SELECT photo_key, project_id, 2, 1, 0, photo_key %% 3, 0 FROM photos '
        'WHERE project_id = ANY(%s)',
        (projects,),
    )
    _seed_items_boxes_and_summaries(conn, project, projects)
    for table in (
        'photos',
        'photo_capture',
        'photo_counts',
        'items',
        'item_state',
        'box_state',
        'sum_photos',
        'sum_deltas',
    ):
        conn.execute(f'ANALYZE {table}')
    return project


def _seed_items_boxes_and_summaries(
    conn: Any, project: uuid.UUID, projects: list[uuid.UUID]
) -> None:
    """An item and a box for each photo of both projects, the photo summary of the library beside a
    deployment of 300 more (a row per source and position state each), and the deltas the compactor has
    not folded yet (50 for each project; it folds at 10,000 in all): what the crop, box and total reads
    find in a library."""
    for owned in projects:
        seed_item_rows(conn, owned)
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
        "SELECT project_id, item_key, 'b1', '{0,0,1,1}', 'detected', 0 FROM item_state "
        'WHERE project_id = ANY(%s)',
        (projects,),
    )
    summarised = [*projects, *bulk_projects(conn, 300, 'ph-bulk')]
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) SELECT p, s, l, 10 '
        "FROM unnest(%s::uuid[]) p, (VALUES ('camera'), ('upload'), ('import')) a(s), "
        '(VALUES (true), (false)) b(l)',
        (summarised,),
    )
    conn.execute(
        'INSERT INTO sum_deltas (project_id, kind, source, located, n) SELECT p, %s, '
        "'camera', true, 1 FROM unnest(%s::uuid[]) p, generate_series(1, 50)",
        (KIND_PHOTOS, summarised),
    )


def _new_project(conn: Any) -> uuid.UUID:
    project, slug = uuid.uuid4(), f'ph-{uuid.uuid4().hex[:8]}'
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
        "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def _segment(
    kind: str, seg: str, select: str, keyset: str, order: str, outer: str, after: Any = 10**9
) -> PageSegment:
    return PageSegment(kind, seg, select, 'pg.k0', keyset, {'ks0': after}, order, outer)


SEGMENTS = {
    'indexed_at': (
        _segment(
            'photos',
            'v',
            'p.photo_key AS k0',
            'p.photo_key < CAST(:ks0 AS bigint)',
            'p.photo_key DESC',
            'pg.k0 DESC',
        ),
        'ix_photos_project_photo',
    ),
    'file_name': (
        _segment(
            'photos',
            'v',
            'p.storage_key AS k0',
            'p.storage_key > CAST(:ks0 AS text)',
            'p.storage_key ASC, p.photo_key ASC',
            'pg.k0 ASC',
        ),
        'ix_photos_storage_key',
    ),
    'taken_at': (
        _segment(
            'taken',
            'v',
            'c.taken_local AS k0',
            'c.taken_local IS NOT NULL AND c.taken_local < CAST(:ks0 AS timestamp)',
            'c.taken_local DESC, p.photo_key DESC',
            'pg.k0 DESC NULLS LAST',
            '2999-01-01 00:00:00',
        ),
        # With both project predicates PostgreSQL cannot see that the two project filters pick
        # the same keys, expects fewer rows than the page and sorts a hash join of the two
        # project indexes. Open for the gate's 10-million-row check: does it use
        # ix_photo_capture_taken there?
        ('ix_photo_capture_taken', 'ix_photo_capture_project_key'),
    ),
    'unlabeled_count': (
        _segment(
            'counts',
            'v',
            'pc.unlabeled AS k0',
            'pc.unlabeled < CAST(:ks0 AS bigint)',
            'pc.unlabeled DESC, p.photo_key DESC',
            'pg.k0 DESC',
        ),
        'ix_photo_counts_unlabeled',
    ),
}


@pytest.fixture(scope='module')
def world(pg):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, _seed(conn)


def _plan(conn, sql: str, params) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + _pg(sql), params))


@pytest.mark.parametrize('name', sorted(SEGMENTS))
def test_a_photo_page_reads_its_sort_index(world, name: str) -> None:
    conn, project = world
    segment, index = SEGMENTS[name]
    sql, params = page_statement(
        segment, PageFilter(), project_id=project, limit=61, include_test=False
    )
    plan = _plan(conn, sql, params)
    indexes = (index,) if isinstance(index, str) else index
    assert any(i in plan for i in indexes), plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on photo_capture' not in plan, plan
    assert sorted_rows(plan) <= 61, plan


def test_the_card_counts_and_the_boxes_read_by_photo_key(world) -> None:
    conn, project = world
    segment, _ = SEGMENTS['indexed_at']
    sql, params = page_statement(
        segment, PageFilter(), project_id=project, limit=61, include_test=False
    )
    plan = _plan(conn, sql, params)
    assert 'Index Scan using' in plan, plan
    assert 'on photo_counts' in plan, plan
    assert 'Seq Scan on photo_counts' not in plan, plan


def test_the_map_grid_uses_the_position_index(world) -> None:
    """The viewport is the one ``map_grid`` sends: its keys come from the definer function that reads
    the position index for the bound project, so the body's plan is read with the statement's."""
    conn, project = world
    binder = PhotoBinder()
    box = in_box(GeoBox(west=20.0, south=10.0, east=22.0, north=12.0), binder, 'c', 'photo_capture')
    sql = map_grid_statement(box_sql='TRUE', where=[box], coarse=False, with_pin=False)
    params = {**binder.params, 'project': project, 'z': 8, 'cells': 5001}
    plan = app_plan_with_bodies(conn, _pg(sql), params, project=project)
    assert 'ix_photo_capture_location' in plan, plan
    assert 'Seq Scan on photo_capture' not in plan, plan


def test_the_oldest_capture_of_a_project_reads_the_first_row_of_the_taken_index(world) -> None:
    from sqlalchemy.dialects import postgresql

    from src.db.repos import library_calendar

    conn, project = world
    statement = library_calendar.earliest_capture_statement(project).compile(
        dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True}
    )
    plan = _plan(conn, str(statement), {})
    assert 'ix_photo_capture_taken' in plan, plan
    assert 'Seq Scan on photo_capture' not in plan, plan
    assert sorted_rows(plan) <= 1, plan


def test_the_analyser_names_read_the_primary_key(world) -> None:
    conn, _ = world
    plan = '\n'.join(
        r[0]
        for r in app_explain(
            conn,
            'EXPLAIN SELECT analyser_id, name, version FROM analysers '
            'WHERE analyser_id = ANY(%(ids)s)',
            {'ids': [1, 2, 3]},
        )
    )
    assert 'Seq Scan' not in plan, plan
    assert 'analysers' in plan, plan


def test_the_cover_pictures_read_the_primary_key(world) -> None:
    conn, project = world
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s LIMIT 3', (project,)
        )
    ]
    plan = _plan(conn, str(photo_reads.PIN_PICTURES_SQL), {'keys': keys})
    assert 'pk_photos' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_pictures_of_wire_ids_read_the_unique_image_index(world) -> None:
    conn, project = world
    ids = [
        r[0]
        for r in conn.execute(
            'SELECT image_id FROM photos WHERE project_id = %s LIMIT 3', (project,)
        )
    ]
    plan = _plan(conn, str(photo_reads.PICTURES_BY_ID_SQL), {'project': project, 'ids': ids})
    assert 'uq_photos_image_id' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_the_cache_keys_of_crops_read_the_unique_crop_index(world) -> None:
    conn, project = world
    plan = _plan(
        conn, str(photo_reads.CROP_PICTURES_SQL), {'project': project, 'ids': [uuid.uuid4()]}
    )
    assert 'uq_items_crop_id' in plan, plan
    assert 'Seq Scan on items' not in plan, plan


def test_a_filtered_total_counts_photos_by_the_project_walk(world) -> None:
    conn, project = world
    flt = PageFilter(photo=['p.source = :view_source'], params={'view_source': 'disk'})
    inner = (
        f'SELECT 1 FROM photos p WHERE {" AND ".join(photo_reads._conditions(flt))} LIMIT :cap_plus'
    )
    plan = _plan(
        conn,
        f'SELECT count(*) FROM ({inner}) t',
        {**flt.params, 'project': project, 'cap_plus': 10_001},
    )
    assert 'Seq Scan on photos' not in plan, plan


@pytest.mark.parametrize(
    ('sql', 'index'),
    [
        (
            'SELECT p.photo_key FROM photos p WHERE p.project_id = :project AND p.image_id = :id',
            'uq_photos_image_id',
        ),
        (
            'SELECT i.item_key FROM items i WHERE i.project_id = :project AND i.crop_id = :id',
            'uq_items_crop_id',
        ),
        (
            'SELECT bbox FROM box_state WHERE item_key = :item AND box_id = :box',
            'uq_box_state_item_box',
        ),
    ],
)
def test_the_file_routes_look_up_by_a_unique_index(world, sql: str, index: str) -> None:
    conn, project = world
    plan = _plan(conn, sql, {'project': project, 'id': project, 'item': 1, 'box': 'b1'})
    assert index in plan, plan


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_every_read_function_of_the_module_reads_its_index_as_the_application(world) -> None:
    """Each function runs in a rolled-back transaction and its statements are explained as the
    application role. The seed holds photos, captures, card counts, items, boxes and the photo
    summary (the project among a filler fifty times larger), so every read names its index."""
    conn, project = world
    rows = conn.execute(
        'SELECT photo_key, image_id, storage_key FROM photos WHERE project_id = %s '
        'ORDER BY photo_key LIMIT 3',
        (project,),
    ).fetchall()
    keys = [r[0] for r in rows]
    images = [r[1] for r in rows]
    items = conn.execute(
        'SELECT item_key, crop_id FROM items WHERE project_id = %s ORDER BY item_key LIMIT 20',
        (project,),
    ).fetchall()
    item_keys = [r[0] for r in items]
    crop_ids = [to_wire(r[1]) for r in items]
    segment, _ = SEGMENTS['indexed_at']
    sort = SortSpec('indexed_at', (SortKey('p.photo_key', 'bigint', 'desc'),))
    large = {'photos', 'photo_capture', 'photo_counts', 'items', 'item_state', 'box_state'}
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('page rows', ('ix_photos_project_photo', 'pk_photos'))
            await photo_reads.page_rows(
                session, segment, PageFilter(), project_id=project, limit=61, include_test=False
            )
            recorder.step(
                'count photos',
                ('ix_photos_project_photo', 'ix_photos_storage_key', 'uq_photos_image_id'),
            )
            await photo_reads.count_photos(session, project, PageFilter(), cap=1000)
            recorder.step('locate a photo', 'uq_photos_image_id')
            await photo_reads.locate_photo(
                session, project, images[1], sort, PageFilter(), cap=1000
            )
            recorder.step('analyser names', 'pk_analysers')
            await photo_reads.analyser_names(session, [1, 2])
            recorder.step('map grid', 'ix_photo_capture_location')
            await photo_reads.map_grid(
                session,
                project,
                zoom=8,
                flt=PhotoFilterSql([], '', {}),
                box=GeoBox(west=20.0, south=10.0, east=22.0, north=12.0),
                coarse=False,
                with_pin=False,
                cells=5000,
            )
            recorder.step('media kinds of pins', 'pk_photos')
            await photo_reads.pin_media_kinds(session, keys)
            recorder.step('image ids of pins', 'pk_photos')
            await photo_reads.pin_image_ids(session, keys)
            recorder.step('photo totals', ['pk_sum_photos', 'pk_sum_deltas'])
            await photo_reads.photo_totals(session, project)
            recorder.step('map extent', 'ix_photo_capture_project_key')
            await photo_reads.map_extent(session, project)
            recorder.step('photo source', 'uq_photos_image_id')
            await photo_reads.photo_source(session, project, uuid.uuid4())
            recorder.step('storage keys of photos', 'uq_photos_image_id')
            await photo_reads.photo_storage_keys(session, project, [uuid.uuid4().hex])
            recorder.step('crops of photos', 'uq_items_crop_id')
            found_crops = await photo_reads.crops_of_photos(session, project, crop_ids)
            assert len(found_crops) == len(crop_ids)
            recorder.step('boxes of items', 'uq_box_state_item_box')
            found_boxes = await photo_reads.box_bboxes(session, item_keys)
            assert set(found_boxes) == set(item_keys)
            recorder.step('one box', 'uq_box_state_item_box')
            assert await photo_reads.region_bbox(session, item_keys[0], 'b1') == (0, 0, 1, 1)
    check_captured(conn, recorder, project=project, large=large)
