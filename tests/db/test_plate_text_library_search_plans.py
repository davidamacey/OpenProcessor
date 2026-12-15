"""The plate reads, the plate filter and the typed plate of lane L18-L2a, against PostgreSQL 18 as the
application role (pending the wave run: needs the database harness).

Two kinds of test share one seed (a library of 20,000 photos with an item each, a plate on every 50th, and
another project's rows beside them):

* plans: every statement is the one the code sends, never a copy. A reading is found by the photo's items
  (``ix_items_photo_key``) and their boxes (``uq_box_state_item_box``); the plate filter and the typed plate
  are semi-joins read through ``ix_box_state_text``; the two-edit probe reads ``ix_item_box_text_del_keys``.
* behaviour: ``txt.near_folds`` finds a variant with two wrong characters or a swap and not one with three,
  and the filter keeps a photo whose plate is live and leaves one whose box was rejected.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import as_app
from _library_seed import library_state
from _plan_seed import analyse, library, neighbour
from _research_seed import make_project
from _site_plan import assert_plan, explain, plan_of_call
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import plate_text
from src.db.repos import (
    library_plate_estimate as estimate,
    library_plate_reads as reads,
    library_search_reads,
    library_vehicle_reads,
    text_search,
)
from src.domain.region_text import BoxTextQuery


pytestmark = pytest.mark.db

ROWS = 20_000
EVERY = 50
PLATE = 'AB12CD34'
ONE_OFF = 'AB12CX34'
TWO_OFF = 'AB12XY34'
SWAPPED = 'AB12DC34'
THREE_OFF = 'AB12XYZ4'
LARGE = ('photo_state', 'items', 'box_state', 'item_box_text')


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'platesrch-{uuid.uuid4().hex[:8]}')
    library(conn, project, ROWS)
    library_state(conn, project, ROWS)
    neighbour(conn, ROWS)
    folds = [PLATE, ONE_OFF, TWO_OFF, SWAPPED, THREE_OFF]
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, text, '
        "text_fold, ordinal) SELECT i.project_id, i.item_key, 'b1', '{0.1,0.1,0.2,0.2}'::real[], "
        "CASE WHEN n.rn = %s THEN 'rejected' ELSE 'accepted' END, 'det', n.fold, n.fold, 0 "
        'FROM (SELECT item_key, project_id, row_number() OVER (ORDER BY item_key) AS rn, '
        '(%s::text[])[1 + (row_number() OVER (ORDER BY item_key) / %s) %% 6] AS fold '
        'FROM items WHERE project_id = %s) n JOIN items i ON i.item_key = n.item_key '
        'WHERE n.rn %% %s = 0 AND n.fold IS NOT NULL',
        (6 * EVERY, folds, EVERY, project, EVERY),
    )
    conn.execute(
        'INSERT INTO txt.item_box_text (item_key, project_id, folds, del_keys) '
        'SELECT item_key, project_id, text_fold, txt.deletion_keys(text_fold, 2) '
        'FROM box_state WHERE project_id = %s',
        (project,),
    )
    # the rest of the library: a box without text and a copy row of another text for every other item, so the
    # tables are the size a library's are and the plates are the few the probes must find among them
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, ordinal) '
        "SELECT i.project_id, i.item_key, 'b1', '{0.1,0.1,0.2,0.2}'::real[], 'accepted', 'det', 0 "
        'FROM items i WHERE i.project_id = %s AND NOT EXISTS '
        '(SELECT 1 FROM box_state b WHERE b.item_key = i.item_key)',
        (project,),
    )
    conn.execute(
        'INSERT INTO txt.item_box_text (item_key, project_id, folds, del_keys) '
        'SELECT item_key, project_id, upper(substr(md5(item_key::text), 1, 8)), '
        'txt.deletion_keys(upper(substr(md5(item_key::text), 1, 8)), 2) '
        'FROM items i WHERE i.project_id = %s AND NOT EXISTS '
        '(SELECT 1 FROM txt.item_box_text t WHERE t.item_key = i.item_key)',
        (project,),
    )
    analyse(conn, 'photos', 'items', 'box_state', 'photo_state')
    conn.execute('ANALYZE txt.item_box_text')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed, defer_foreign_keys=('photos', 'items', 'item_state', 'photo_state', 'box_state')
)


@pytest.fixture(scope='module')
def seeded(pg: Any) -> Any:
    """``(connection, project)``: every EVERY-th item holds a box, of the folds below in turn, and the copy of
    its folds with its deletion keys; one more item holds PLATE in a rejected box."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('SET jit = off')
        yield conn, uuid.UUID(handle['project'])


def _any_photo(seeded: Any) -> int:
    conn, project = seeded
    return int(
        conn.execute(
            'SELECT i.photo_key FROM items i JOIN box_state b ON b.item_key = i.item_key '
            'WHERE i.project_id = %s LIMIT 1',
            (project,),
        ).fetchone()[0]
    )


def _no_scan(plan: str, tables: tuple[str, ...] = LARGE) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, plan


def test_a_photos_readings_are_read_by_its_items_and_their_boxes(seeded: Any) -> None:
    conn, project = seeded
    plan = explain(
        conn,
        _psycopg(str(reads.READINGS_SQL)),
        {'key': _any_photo(seeded), 'project': project, 'cap': reads.READINGS_CAP},
        project=project,
    )
    assert 'ix_items_photo_key' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
    _no_scan(plan)


def test_the_summary_of_a_photo_is_read_the_same_way(seeded: Any) -> None:
    conn, project = seeded
    plan = explain(
        conn,
        _psycopg(str(reads.SUMMARY_SQL)),
        {'key': _any_photo(seeded), 'project': project},
        project=project,
    )
    assert 'ix_items_photo_key' in plan, plan
    _no_scan(plan)


def test_the_ledger_rows_of_a_photo_are_read_by_the_photo(seeded: Any) -> None:
    conn, project = seeded
    plan = explain(
        conn, _psycopg(str(reads.LEDGER_SQL)), {'key': _any_photo(seeded)}, project=project
    )
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def _by_crop_or_photo(plan: str) -> bool:
    """The one item is a one-row probe by its crop id or by its photo (one item a photo here): the planner
    takes the cheaper, and either is a key probe."""
    return 'uq_items_crop_id' in plan or 'ix_items_photo_key' in plan


def test_the_vehicles_and_a_box_of_a_photo_are_read_by_the_photo_and_the_crop(seeded: Any) -> None:
    conn, project = seeded
    crop = conn.execute(
        'SELECT crop_id FROM items WHERE project_id = %s LIMIT 1', (project,)
    ).fetchone()[0]
    photo = conn.execute('SELECT photo_key FROM items WHERE crop_id = %s', (crop,)).fetchone()[0]
    base = {'crop': crop, 'key': photo, 'project': project}
    vehicles = explain(
        conn,
        _psycopg(str(reads.VEHICLES_OF_PHOTO_SQL)),
        {'key': photo, 'project': project, 'classes': ['car', 'bus'], 'cap': reads.VEHICLES_CAP},
        project=project,
    )
    assert 'ix_items_photo_key' in vehicles, vehicles
    _no_scan(vehicles)
    held = explain(conn, _psycopg(str(reads.HOLDS_BOX_SQL)), {**base, 'box': 'b1'}, project=project)
    assert _by_crop_or_photo(held), held
    _no_scan(held)


def _filtered(
    project: Any, q: BoxTextQuery, keys: tuple[int, ...] | None = None
) -> tuple[str, dict]:
    binder = Binder()
    holds = plate_text.holding(q, keys, project, binder)
    return library_search_reads.ranked_plates_sql(
        [f's.project_id = {binder.bind(project, cast="uuid")}', holds]
    ), {**binder.params, 'search_limit': 500}


def test_a_typed_plate_is_a_semi_join_read_through_the_text_index(seeded: Any) -> None:
    conn, project = seeded
    sql, params = _filtered(project, BoxTextQuery(folds=(PLATE,)))
    plan = explain(conn, _psycopg(str(sql)), params, project=project)
    assert 'ix_box_state_text' in plan, plan
    _no_scan(plan, ('box_state', 'items'))


def test_the_plates_to_check_are_read_through_the_detector_index_never_per_photo(
    seeded: Any,
) -> None:
    conn, project = seeded
    binder = Binder()
    clause = plate_text.to_check(project, binder)
    sql = library_search_reads.ranked_plates_sql(
        [f's.project_id = {binder.bind(project, cast="uuid")}', clause]
    )
    plan = explain(
        conn, _psycopg(str(sql)), {**binder.params, 'search_limit': 500}, project=project
    )
    assert 'ix_box_state_detector' in plan, plan
    _no_scan(plan, ('box_state',))


def test_the_estimate_counts_the_vehicle_photos_of_the_project_by_its_index(seeded: Any) -> None:
    conn, project = seeded
    plan = explain(
        conn,
        _psycopg(str(estimate.PHOTOS_WITH_VEHICLES_SQL)),
        {'project': project, 'classes': ['car', 'bus'], 'floor': 534},
        project=project,
    )
    # the project's items are walked through an index on project_id (the planner takes the partial class index
    # at this size: its predicate holds for every item with a detected class); never a scan of the table
    assert 'ix_item_state_project_key' in plan or 'ix_item_state_detector_class' in plan, plan
    assert 'pk_photos' in plan, plan
    _no_scan(plan, ('item_state', 'photos'))


def test_a_plate_fragment_is_bounded_by_the_items_its_copy_named(seeded: Any) -> None:
    conn, project = seeded
    keys = tuple(
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM txt.item_box_text WHERE project_id = %s LIMIT 200', (project,)
        )
    )
    sql, params = _filtered(project, BoxTextQuery(fragment='B12C'), keys)
    plan = explain(conn, _psycopg(str(sql)), params, project=project)
    assert 'items_pkey' in plan or 'pk_items' in plan or 'ix_items' in plan, plan
    _no_scan(plan, ('box_state',))


def test_the_two_edit_probe_reads_the_deletion_key_index_through_the_repository(
    seeded: Any,
) -> None:
    conn, project = seeded
    statement = str(text_search._NEAR_FOLDS.compile(compile_kwargs={'literal_binds': False}))
    plan = explain(
        conn,
        _psycopg(statement),
        {'key': PLATE, 'edits': 2, 'cap': 10001},
        project=project,
        bodies=True,
    )
    assert 'ix_item_box_text_del_keys' in plan, plan
    assert 'Seq Scan on item_box_text' not in plan, plan


def _near(conn: Any, project: Any, edits: int) -> set[str]:
    with as_app(conn, project) as app:
        return {
            r[0]
            for r in app.execute(
                'SELECT n.tok FROM txt.near_folds(%s, %s, 10001) n(tok)', (PLATE, edits)
            )
        }


def test_two_wrong_characters_or_a_swap_are_found_and_three_are_not(seeded: Any) -> None:
    conn, project = seeded
    assert _near(conn, project, 2) == {PLATE, ONE_OFF, TWO_OFF, SWAPPED}
    assert THREE_OFF not in _near(conn, project, 2)


def test_one_wrong_character_finds_one_and_not_a_swap(seeded: Any) -> None:
    conn, project = seeded
    assert _near(conn, project, 1) == {PLATE, ONE_OFF}


def test_the_filter_keeps_the_photos_of_live_boxes_and_leaves_a_rejected_one(seeded: Any) -> None:
    conn, project = seeded
    sql, params = _filtered(project, BoxTextQuery(folds=(PLATE,)))
    with as_app(conn, project) as app:
        found = {r[0] for r in app.execute(_psycopg(sql), params)}
    expected = {
        r[0]
        for r in conn.execute(
            'SELECT i.photo_key FROM items i JOIN box_state b ON b.item_key = i.item_key '
            "WHERE b.project_id = %s AND b.text_fold = %s AND b.state <> 'rejected'",
            (project, PLATE),
        )
    }
    rejected = {
        r[0]
        for r in conn.execute(
            'SELECT i.photo_key FROM items i JOIN box_state b ON b.item_key = i.item_key '
            "WHERE b.project_id = %s AND b.text_fold = %s AND b.state = 'rejected'",
            (project, PLATE),
        )
    }
    assert expected
    assert found == expected
    assert not found & rejected


def _where(project: Any) -> tuple[list[str], dict[str, Any]]:
    binder = Binder()
    return [f's.project_id = {binder.bind(project, cast="uuid")}'], dict(binder.params)


FOLDS = [PLATE, ONE_OFF, TWO_OFF, SWAPPED, THREE_OFF]


def test_the_fold_page_walks_the_text_index_and_probes_the_photos_and_items_by_key(
    seeded: Any,
) -> None:
    conn, project = seeded
    where, params = _where(project)
    sql = library_vehicle_reads.fold_page_sql('photo', where, after=True)
    plan = explain(
        conn,
        _psycopg(str(sql)),
        {**params, 'project': project, 'after': 'A', 'lim': 51},
        project=project,
    )
    assert 'ix_box_state_text' in plan, plan
    _no_scan(plan, ('photo_state', 'items', 'photos', 'box_state'))


def test_the_statistics_of_a_page_probe_the_photos_and_items_by_key(seeded: Any) -> None:
    conn, project = seeded
    where, params = _where(project)
    sql = library_vehicle_reads.stats_sql('photo', where, 'bx.text_fold = ANY(%(folds)s)')
    plan = explain(conn, _psycopg(str(sql)), {**params, 'folds': FOLDS, 'lim': 51}, project=project)
    _no_scan(plan, ('photo_state', 'items', 'photos'))
    assert 'box_state' in plan, plan


def test_a_vehicle_counts_each_photo_once_and_leaves_out_a_rejected_box(seeded: Any) -> None:
    conn, project = seeded
    where, params = _where(project)
    sql = library_vehicle_reads.stats_sql('photo', where, 'bx.text_fold = ANY(%(folds)s)')
    with as_app(conn, project) as app:
        previous = app.row_factory
        app.row_factory = psycopg.rows.dict_row
        try:
            found = list(
                app.execute(_psycopg(sql), {**params, 'folds': FOLDS, 'lim': 51}).fetchall()
            )
        finally:
            app.row_factory = previous  # the connection is the module's: later tests read tuples
    rows = {r['vehicle']: r for r in found}
    expected = conn.execute(
        'SELECT count(DISTINCT i.photo_key) FROM items i JOIN box_state b ON b.item_key = i.item_key '
        "WHERE b.project_id = %s AND b.text_fold = %s AND b.state <> 'rejected'",
        (project, PLATE),
    ).fetchone()[0]
    assert set(rows) == set(FOLDS)
    assert rows[PLATE]['n'] == expected


def test_the_pages_of_the_fold_walk_do_not_overlap_and_end(seeded: Any) -> None:
    conn, project = seeded
    where, params = _where(project)
    seen: list[str] = []
    after = None
    for _ in range(5):
        sql = library_vehicle_reads.fold_page_sql('photo', where, after=after is not None)
        values = {
            **params,
            'project': project,
            'lim': 2,
            **({} if after is None else {'after': after}),
        }
        with as_app(conn, project) as app:
            page = [r[0] for r in app.execute(_psycopg(sql), values).fetchall()]
        seen += page
        if len(page) < 2:
            break
        after = page[-1]
    assert seen == sorted(FOLDS)


def test_the_ranked_plates_function_sends_the_typed_plate_through_the_text_index(
    seeded: Any,
) -> None:
    conn, project = seeded
    binder = Binder()
    holds = plate_text.holding(BoxTextQuery(folds=(PLATE,)), None, project, binder)
    where = [f's.project_id = {binder.bind(project, cast="uuid")}', holds]
    plan = plan_of_call(
        conn,
        lambda s: library_search_reads.ranked_plates(s, where, binder.params, limit=500),
        project=project,
    )
    assert_plan(plan, ('ix_box_state_text',), never_scanned=('box_state', 'items'))
