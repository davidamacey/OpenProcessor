"""Plans of the analyst's reads of one vehicle and of the searches by look-alike key, as the application role under
row-level security (``_app_plan``; needs PostgreSQL 18): queries Q1 (the fold page and the statistics of a page), Q1n and
Q10 (the definer readers of the keys), Q2 and Q3 (the sightings of one vehicle), Q4 (together), Q5 (nearby) and the
plates and still of one video (plan 15 section 4.5). Every statement is named here, so ``check_plan_coverage`` sees it.

The seed is two libraries of the same shape beside each other: photos with one plate box each, a word-search copy that
holds look-alike keys, and videos with three vehicle tracks that each read a plate. The plates of photos and videos draw
on one set of folds, so one plate is seen in both, and one in seventeen has a look-alike twin. A plan is the proof that no
read scans a table; the size of the plan-15 budget (1,000,000 plate boxes and 50,000 folds, 20,000 sightings of one plate,
1,000,000 positions) is the wave run's, with the same statements. Pending the wave run.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import rows_read
from _site_plan import explain, plan_tree
from _vehicle_world import LOOK, PG_SEED, SMALL, WHERE
from fixtures.seed_cache import seed_handle

from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import plate_text
from src.db.repos import library_vehicle_reads, sighting_reads, text_search, video_plate_view_reads
from src.domain.region_text import BoxTextQuery, lookalike_key


if TYPE_CHECKING:
    from src.db.repos.library_vehicle_reads import Kind


pytestmark = pytest.mark.db

PUBLIC_SITES = (
    text_search.video_near_keys,
    text_search.video_fragment_keys,
    video_plate_view_reads.plates_of_video,
    video_plate_view_reads.still_key_at,
    library_vehicle_reads.fold_page,
    library_vehicle_reads.stats,
    library_vehicle_reads.together,
    library_vehicle_reads.nearby,
    sighting_reads.sightings,
    sighting_reads.count_sightings,
)
"""The public readers whose statements the tests below explain through the constants and builders they use."""


@pytest.fixture(scope='module')
def world(pg: Any) -> Any:
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute('SET jit = off')
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['other']), int(handle['video'])


def _psycopg(sql: str) -> str:
    import re

    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _statement_text(sql: Any) -> str:
    return _psycopg(str(sql.text if hasattr(sql, 'text') else sql))


def _where(project: Any) -> tuple[list[str], dict[str, Any]]:
    return WHERE, {'flt0': project}


def _no_scan(plan: dict[str, Any], *tables: str) -> None:
    text = json.dumps(plan)
    for table in tables:
        assert (
            f'"Node Type": "Seq Scan", "Parallel Aware": false, "Async Capable": false, "Relation Name": "{table}"'
            not in text
        )
        assert rows_read(plan, table) <= 20_000 or 'Seq Scan' not in text, (table, text[:400])


def _folds(conn: Any, project: Any, n: int = 50) -> list[str]:
    return [
        r[0]
        for r in conn.execute(
            'SELECT DISTINCT text_fold FROM box_state WHERE project_id = %s AND text_fold IS NOT NULL '
            'ORDER BY 1 LIMIT %s',
            (project, n),
        )
    ]


# --- Q1: the fold page and the statistics of a page -------------------------------------------------------------


@pytest.mark.parametrize(
    ('kind', 'index'), [('photo', 'ix_box_state_text'), ('video', 'ix_video_still_boxes_text')]
)
def test_a_fold_page_walks_the_fold_index_in_order_and_stops_by_its_limit(
    world: Any, kind: Kind, index: str
) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = library_vehicle_reads.fold_page_sql(kind, where, after=True)
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'project': project, 'after': 'AB0100', 'lim': 51},
        project=project,
        buffers=True,
    )
    assert index in json.dumps(plan)
    assert rows_read(plan, 'box_state' if kind == 'photo' else 'video_still_boxes') <= SMALL * 5


@pytest.mark.parametrize('kind', ['photo', 'video'])
def test_the_statistics_of_a_page_read_the_rows_of_its_folds_only(world: Any, kind: Kind) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    folds = _folds(conn, project)
    selector = 'bx.text_fold = ANY(:folds)' if kind == 'photo' else 'r.text_fold = ANY(:folds)'
    sql = library_vehicle_reads.stats_sql(kind, where, selector)
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'folds': folds, 'lim': 51},
        project=project,
        buffers=True,
    )
    table = 'box_state' if kind == 'photo' else 'video_still_boxes'
    assert rows_read(plan, table) <= len(folds) * SMALL
    assert rows_read(plan, 'photo_state') <= len(folds) * SMALL


def test_the_statistics_of_a_search_by_key_read_the_video_key_index(world: Any) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = library_vehicle_reads.stats_sql('video', where, 'r.text_key = ANY(:keys)')
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'keys': [lookalike_key(LOOK)], 'lim': 201},
        project=project,
        buffers=True,
    )
    assert 'ix_video_still_boxes_key' in json.dumps(plan)
    assert rows_read(plan, 'video_still_boxes') <= SMALL


# --- Q1n, Q10: the definer readers of the keys ------------------------------------------------------------------


def test_the_photos_of_a_key_are_an_index_condition_of_the_stored_key(world: Any) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = library_vehicle_reads.stats_sql('photo', where, 'bx.text_key = ANY(:keys)')
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'keys': [lookalike_key(LOOK)], 'lim': 201},
        project=project,
        buffers=True,
    )
    assert 'ix_box_state_text_key' in json.dumps(plan)
    assert rows_read(plan, 'box_state') <= SMALL


def test_the_deletion_keys_of_the_readings_of_videos_are_probed_one_key_at_a_time(
    world: Any,
) -> None:
    conn, project, _other, _video = world
    plan = explain(
        conn,
        'SELECT * FROM public.op_video_plate_near_keys(%(key)s, 2, 10001)',
        {'key': lookalike_key(LOOK)},
        project=project,
        bodies=True,
    )
    assert 'ix_video_still_boxes_del_keys' in plan, plan
    assert 'Seq Scan on video_still_boxes' not in plan, plan


def test_a_fragment_of_the_readings_of_videos_reads_the_trigram_index(world: Any) -> None:
    conn, project, _other, _video = world
    plan = explain(
        conn,
        'SELECT * FROM public.op_video_plate_fragment_keys(%(frag)s, 10001)',
        {'frag': 'B000'},
        project=project,
        bodies=True,
    )
    assert 'ix_video_still_boxes_key_trgm' in plan, plan


def test_the_repository_probes_of_the_video_keys_go_through_their_functions(world: Any) -> None:
    conn, project, _other, _video = world
    near = plan_tree(
        conn,
        _statement_text(text_search._VIDEO_NEAR_KEYS),
        {'key': 'AB0007', 'edits': 2, 'cap': 10001},
        project=project,
        buffers=True,
    )
    fragment = plan_tree(
        conn,
        _statement_text(text_search._VIDEO_FRAGMENT_KEYS),
        {'frag': 'B000', 'cap': 10001},
        project=project,
        buffers=True,
    )
    assert 'op_video_plate_near_keys' in json.dumps(near)
    assert 'op_video_plate_fragment_keys' in json.dumps(fragment)


def test_the_plate_filter_holds_a_video_by_the_key_index_beside_the_photo_test(world: Any) -> None:
    conn, project, _other, _video = world
    binder = Binder(prefix='t')
    holds = plate_text.holding(
        BoxTextQuery(folds=(LOOK,)), None, project, binder, (lookalike_key(LOOK),)
    )
    sql = f's.project_id = CAST(:p AS uuid) AND {holds}'
    plan = plan_tree(
        conn,
        _statement_text(f'SELECT s.photo_key FROM photo_state s WHERE {sql.replace(":p", ":pp")}'),
        {**binder.params, 'pp': project},
        project=project,
        buffers=True,
    )
    text = json.dumps(plan)
    assert 'ix_video_still_boxes_key' in text
    assert 'ix_box_state_text' in text
    assert rows_read(plan, 'video_still_boxes') <= SMALL


# --- Q2, Q3: the sightings of one vehicle ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('kind', 'index'), [('p', 'ix_box_state_text'), ('v', 'ix_video_still_boxes_text')]
)
@pytest.mark.parametrize('newest', [True, False])
def test_the_sightings_of_one_vehicle_are_the_rows_of_its_fold(
    world: Any, kind: str, index: str, newest: bool
) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = sighting_reads.sightings_sql(
        kind, where, newest=newest, after=True, seen_from=True, seen_to=True
    )
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {
            **params,
            'project': project,
            'vehicle': LOOK,
            'lim': 51,
            'kind': kind,
            'after_seen': datetime.fromisoformat('2030-01-01'),
            'after_kind': 'v',
            'after_ref': 1 << 40,
            'seen_from': datetime.fromisoformat('2000-01-01'),
            'seen_to': datetime.fromisoformat('2040-01-01'),
        },
        project=project,
        buffers=True,
    )
    assert index in json.dumps(plan)
    assert rows_read(plan, 'box_state' if kind == 'p' else 'video_still_boxes') <= SMALL


@pytest.mark.parametrize('kind', ['p', 'v'])
def test_the_positioned_sightings_for_the_map_skip_the_readers_texts(world: Any, kind: str) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = sighting_reads.sightings_sql(
        kind,
        where,
        newest=False,
        after=False,
        seen_from=False,
        seen_to=False,
        positioned=True,
        texts=False,
    )
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'project': project, 'vehicle': LOOK, 'lim': 20_001, 'kind': kind},
        project=project,
        buffers=True,
    )
    assert 'box_texts' not in json.dumps(plan)
    assert 'still_box_texts' not in json.dumps(plan)
    assert rows_read(plan, 'box_state' if kind == 'p' else 'video_still_boxes') <= SMALL


@pytest.mark.parametrize('kind', ['p', 'v'])
def test_the_count_of_the_bound_stops_at_its_limit(world: Any, kind: str) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    sql = sighting_reads.count_sql(kind, where, seen_from=False, seen_to=False)
    plan = plan_tree(
        conn,
        _statement_text(sql),
        {**params, 'project': project, 'vehicle': LOOK, 'lim': 20_001, 'kind': kind},
        project=project,
        buffers=True,
    )
    assert rows_read(plan, 'box_state' if kind == 'p' else 'video_still_boxes') <= SMALL


def test_a_vehicle_known_only_from_a_typed_plate_counts_its_sightings(world: Any) -> None:
    """A plate a person typed on a box no region stage produced has a ``box_state`` row with no ``box_key``: it is a
    sighting all the same, in the list's count and in the vehicle's own sightings."""
    conn, project, _other, _video = world
    where, params = _where(project)
    base = {**params, 'project': project, 'vehicle': 'TYPED', 'kind': 'p', 'lim': 51}
    stats = library_vehicle_reads.stats_sql('photo', where, 'bx.text_fold = ANY(:folds)')
    page = sighting_reads.sightings_sql(
        'p', where, newest=True, after=False, seen_from=False, seen_to=False
    )
    count = sighting_reads.count_sql('p', where, seen_from=False, seen_to=False)
    with conn.transaction(force_rollback=True):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_key, box_id, bbox, state, text, text_fold, ordinal) '
            "SELECT project_id, item_key, NULL, 'typed', '{0.3,0.3,0.4,0.4}'::real[], 'accepted', 'TY-PED', "
            "'TYPED', 1 FROM items WHERE project_id = %s ORDER BY item_key LIMIT 1",
            (project,),
        )
        entry = conn.execute(_statement_text(stats), {**base, 'folds': ['TYPED']}).fetchone()
        seen = conn.execute(_statement_text(page), base).fetchall()
        total = conn.execute(_statement_text(count), base).fetchone()
    assert entry[:2] == ('TYPED', 1)
    assert len(seen) == 1
    assert total == (1,)


# --- Q4, Q5: together and nearby ---------------------------------------------------------------------------------


def _sightings(conn: Any, project: Any) -> list[tuple[int, int]]:
    return [
        (r[0], r[1])
        for r in conn.execute(
            'SELECT i.photo_key, b.box_key FROM box_state b JOIN items i ON i.item_key = b.item_key '
            'WHERE b.project_id = %s AND b.text_fold = %s LIMIT 500',
            (project, LOOK),
        )
    ]


def test_the_plates_in_the_photos_of_the_latest_sightings_are_read_by_the_item_indexes(
    world: Any,
) -> None:
    conn, project, _other, _video = world
    pairs = _sightings(conn, project)
    plan = plan_tree(
        conn,
        _statement_text(library_vehicle_reads.TOGETHER_PHOTOS),
        {
            'project': project,
            'vehicle': LOOK,
            'photos': [p for p, _ in pairs],
            'refs': [r for _, r in pairs],
            'seens': [datetime.fromisoformat('2024-01-01')] * len(pairs),
        },
        project=project,
        buffers=True,
    )
    text = json.dumps(plan)
    assert 'ix_items_photo_key' in text
    assert 'uq_box_state_item_box' in text
    assert rows_read(plan, 'items') <= len(pairs) * 3


def test_the_plates_of_the_same_video_at_the_same_time_are_read_by_the_track_and_parent_indexes(
    world: Any,
) -> None:
    conn, project, _other, video = world
    plan = plan_tree(
        conn,
        _statement_text(library_vehicle_reads.TOGETHER_VIDEOS),
        {
            'project': project,
            'vehicle': LOOK,
            'photos': [video],
            'refs': [1],
            'starts': [1.0],
            'ends': [3.0],
            'seens': [datetime.fromisoformat('2024-01-01')],
            'window': 60.0,
        },
        project=project,
        buffers=True,
    )
    text = json.dumps(plan)
    assert 'ix_video_still_boxes_parent' in text
    assert rows_read(plan, 'video_object_tracks') <= 20
    assert rows_read(plan, 'video_still_boxes') <= 20


def test_the_places_near_a_vehicle_are_read_through_the_definer_probes_of_the_two_gist_indexes(
    world: Any,
) -> None:
    conn, project, _other, _video = world
    where, params = _where(project)
    boxes = [(-9.09, 38.71, -9.11, 38.69)] * 20
    arrays = {name: [b[i] for b in boxes] for i, name in enumerate(('x1', 'y1', 'x2', 'y2'))}
    for sql in (
        library_vehicle_reads.nearby_photos_sql(where),
        library_vehicle_reads.nearby_videos_sql(where),
    ):
        plan = explain(
            conn,
            sql.replace(':x1', '%(x1)s')
            .replace(':y1', '%(y1)s')
            .replace(':x2', '%(x2)s')
            .replace(':y2', '%(y2)s')
            .replace(':vehicle', '%(vehicle)s')
            .replace(':per', '50')
            .replace(':flt0', '%(flt0)s'),
            {**params, **arrays, 'vehicle': LOOK},
            project=project,
            bodies=True,
        )
        assert 'Seq Scan on photo_state' not in plan, plan
        assert 'Seq Scan on video_object_tracks' not in plan, plan
    state = explain(
        conn,
        'SELECT * FROM public.op_state_photos_in_box(%(b)s::box)',
        {'b': '((-9.09,38.71),(-9.11,38.69))'},
        project=project,
        bodies=True,
    )
    tracks = explain(
        conn,
        'SELECT * FROM public.op_tracks_in_box(%(b)s::box)',
        {'b': '((-9.09,38.71),(-9.11,38.69))'},
        project=project,
        bodies=True,
    )
    assert 'ix_photo_state_location' in state, state
    assert 'ix_video_object_tracks_place' in tracks, tracks


# --- the plates and the still of one video ----------------------------------------------------------------------


def test_the_plates_of_a_video_are_read_by_its_tracks_and_their_best_stills(world: Any) -> None:
    conn, project, _other, video = world
    plan = plan_tree(
        conn,
        _statement_text(video_plate_view_reads._PLATES),
        {'project': project, 'photo': video, 'cap': video_plate_view_reads.PLATES_MAX},
        project=project,
        buffers=True,
    )
    assert 'ix_video_still_boxes_parent' in json.dumps(plan)
    assert rows_read(plan, 'video_object_tracks') <= 10
    assert rows_read(plan, 'video_still_boxes') <= 30


def test_the_kept_still_of_a_frame_is_read_by_the_time_index(world: Any) -> None:
    conn, project, _other, video = world
    plan = plan_tree(
        conn,
        _statement_text(video_plate_view_reads._STILL_KEY),
        {'project': project, 'photo': video, 'low': 1.9995, 'high': 2.0005},
        project=project,
        buffers=True,
    )
    assert 'uq_video_frames_time' in json.dumps(plan)
    assert rows_read(plan, 'video_frames') <= 5
