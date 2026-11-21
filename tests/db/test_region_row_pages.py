"""``GET /regions`` rows read from the record, and the plans of their statements (15b section 9;
pending the wave run: needs PostgreSQL 18).

The behaviour tests run ``region_row_page`` as the application role over a small seeded project; the
route's own work is ``tests/curation/test_regions_route.py`` and the statement text is
``tests/storage/test_box_row_statements.py``. The plan tests read the planner's own choice over a
project of :data:`PLAN_ITEMS` items (``ANALYZE`` run, no planner setting changed) and name X6, X26,
X27 for the three ways a page is ordered, the key-bounded index read for the second statement, and X7
for the fragment probe. ``OP_CH2_SEED_PROJECT`` runs the plans over the gate's big project instead.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items, seeded_project

from src.config import DetectionProfile
from src.db.queries.item_filter.boxes import BoxPageFilter, box_items_statement, box_rows_statement
from src.db.queries.item_filter.scope import Binder
from src.db.repos.text_search import put_box_text
from src.db.session import async_session_factory, project_tx
from src.domain.item_filter import ItemFilter
from src.domain.region_text import TextTooShortError, fold
from src.services.curation.list_cursor import CursorError, encode_cursor
from src.services.curation.region_box_page import REGION_SORT, BoxQuery, region_row_page


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PROFILE = DetectionProfile(
    name='primary',
    detector_model='det',
    detector_version='1',
    assigns_class=True,
    input_size=640,
    confidence_floor=0.25,
)
PLATE = 'ABC-1234'

# (box_id, state, detector, score, text) per item, in item order k1..k6.
BOXES: list[list[tuple[str, str, str, float, str | None]]] = [
    [('b1', 'accepted', 'det_a', 0.5, None), ('b2', 'accepted', 'det_b', 0.9, None)],
    [('b1', 'accepted', 'det_b', 0.2, None), ('b2', 'accepted', 'det_a', 0.9, PLATE)],
    [('b1', 'rejected', 'det_a', 0.4, None), ('b2', 'rejected', 'det_b', 0.4, None)],
    [('b1', 'false_positive', 'det_a', 0.3, None), ('b2', 'accepted', 'det_a', 0.6, 'XYZ-9876')],
    [('b1', 'accepted', 'det_a', 0.7, None), ('b2', 'rejected', 'det_a', 0.1, PLATE)],
    [('b1', 'accepted', 'det_a', 0.9, None)],
]


@pytest.fixture
def world(pg_env: Any) -> tuple[Any, uuid.UUID, list[int]]:
    """``(server, project, item keys ascending)``: six items with the boxes of :data:`BOXES`; the
    third item's status is ``verify_rejected`` and its box texts are copied for the fragment search."""
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, rows=len(BOXES))
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        for key, boxes in zip(keys, BOXES, strict=True):
            for ordinal, (box_id, state, detector, score, text) in enumerate(boxes):
                conn.execute(
                    'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, '
                    'detector, text, text_fold, ordinal) VALUES (%s, %s, %s, %s::real[], %s, %s, '
                    '%s, %s, %s, %s)',
                    (
                        project, key, box_id, [0.1, 0.1, 0.2, 0.3], state, score, detector, text,
                        fold(text, PROFILE.text_confusables) if text else None, ordinal,
                    ),
                )  # fmt: skip
        conn.execute(
            "UPDATE item_state SET region_status = 'verify_rejected' WHERE item_key = %s",
            (keys[2],),
        )
        conn.execute(
            "UPDATE item_state SET region_status = 'detected' WHERE item_key = %s", (keys[5],)
        )
        conn.execute('ANALYZE box_state')
    return pg_env, project, keys


async def _copy_texts(project: uuid.UUID, keys: list[int]) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await put_box_text(session, keys)


async def _page(
    project: uuid.UUID, box: BoxQuery | None = None, **over: Any
) -> tuple[list[tuple[int, str | None]], Any]:
    args: dict[str, Any] = {
        'status': None, 'verified': None, 'include_test': False, 'cursor': None, 'limit': 50,
    }  # fmt: skip
    async with async_session_factory()() as session:
        page = await region_row_page(
            session, project, ItemFilter(), box or BoxQuery(), PROFILE, **(args | over)
        )
    return page.rows, page


@pytest.mark.asyncio
async def test_each_matching_box_is_its_own_row_and_the_totals_count_items_and_rows(
    world: Any,
) -> None:
    _pg, project, k = world

    rows, page = await _page(project)

    # accepted or false_positive boxes, newest item first, a box per row; the item with only rejected
    # boxes is not listed
    assert rows == [
        (k[5], 'b1'), (k[4], 'b1'), (k[3], 'b1'), (k[3], 'b2'), (k[1], 'b1'), (k[1], 'b2'),
        (k[0], 'b1'), (k[0], 'b2'),
    ]  # fmt: skip
    assert (page.total.n, page.total_rows.n) == (5, 8)
    assert page.next_cursor is None
    assert set(page.records) == {k[5], k[4], k[3], k[1], k[0]}


@pytest.mark.asyncio
async def test_box_filters_select_the_same_box_not_any_box(world: Any) -> None:
    _pg, project, k = world

    # k1 has a det_a box scored 0.5 and a det_b box scored 0.9: no single box is det_a and >= 0.8
    rows, page = await _page(project, BoxQuery(detector='det_a', min_score=0.8))

    assert rows == [(k[5], 'b1'), (k[1], 'b2')]
    assert (page.total.n, page.total_rows.n) == (2, 2)
    rows, _ = await _page(project, BoxQuery(detector='det_a', max_score=0.35))
    assert rows == [(k[3], 'b1')]


def _serve_box_cluster(pg: Any, project: uuid.UUID, item: int, box_id: str) -> uuid.UUID:
    """A ready region-box partition, served, with one cluster holding the one box ``box_id`` of
    ``item``; the item's other boxes are in no cluster. Returns the cluster's uid."""
    from _research_seed import add_cluster, make_identity, make_partition, primary_field
    from _storage_seed import analyser

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        detector = analyser(conn)
        box_keys: dict[str, int] = {}
        for box_id_ in ('b1', 'b2'):
            inserted = conn.execute(
                'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, '
                "bbox, state) VALUES (%s, %s, %s, %s, 1, '{0.1,0.1,0.2,0.3}', 'accepted') "
                'RETURNING box_key',
                (project, item, box_id_, detector),
            ).fetchone()
            assert inserted is not None
            box_keys[box_id_] = inserted[0]
        conn.execute(
            'UPDATE box_state SET box_key = CASE box_id WHEN %s THEN %s ELSE %s END '
            'WHERE item_key = %s AND box_id IN (%s, %s)',
            ('b1', box_keys['b1'], box_keys['b2'], item, 'b1', 'b2'),
        )
        uid = make_identity(conn, project, 'region_box')
        partition = make_partition(conn, project, target='region_box')
        add_cluster(conn, partition, uid)
        conn.execute(
            'INSERT INTO cluster_memberships (partition_id, project_id, subject_key, cluster_uid, '
            "state, score) VALUES (%s, %s, %s, %s, 'assigned', 0.9)",
            (partition, project, box_keys[box_id], uid),
        )
        conn.execute(
            "UPDATE cluster_partitions SET status = 'ready', finished_at = now() WHERE id = %s",
            (partition,),
        )
        conn.execute(
            'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
            "serving_partition_id, updated_by) VALUES (%s, 'region_box', 'class', %s, %s, 'test')",
            (project, primary_field(conn, project, 'box'), partition),
        )
    return uid


@pytest.mark.asyncio
async def test_a_cluster_filter_lists_the_boxes_of_that_cluster_of_the_serving_partition(
    world: Any,
) -> None:
    pg, project, k = world
    uid = _serve_box_cluster(pg, project, k[0], 'b2')

    rows, page = await _page(project, BoxQuery(cluster_uid=str(uid)))

    assert rows == [(k[0], 'b2')]
    assert (page.total.n, page.total_rows.n) == (1, 1)
    rows, _ = await _page(project, BoxQuery(cluster_uid=str(uuid.uuid4())))
    assert rows == []


@pytest.mark.asyncio
async def test_a_box_state_selects_that_state_only(world: Any) -> None:
    _pg, project, k = world

    rejected, page = await _page(project, BoxQuery(box_state='rejected'))
    fp, _ = await _page(project, BoxQuery(box_state='false_positive'))

    assert rejected == [(k[4], 'b2'), (k[2], 'b1'), (k[2], 'b2')]
    assert (page.total.n, page.total_rows.n) == (2, 3)
    assert fp == [(k[3], 'b1')]


@pytest.mark.asyncio
async def test_a_status_alone_lists_item_rows_with_a_null_box_id(world: Any) -> None:
    _pg, project, k = world

    rows, page = await _page(project, status='verify_rejected')

    assert rows == [(k[2], None)]
    assert page.total.n == page.total_rows.n == 1
    detected, _ = await _page(project, status='detected')
    assert detected == [(k[5], None)]


@pytest.mark.asyncio
async def test_a_status_with_a_box_filter_lists_the_matching_boxes_of_those_items(
    world: Any,
) -> None:
    _pg, project, k = world

    rows, _ = await _page(project, BoxQuery(detector='det_b'), status='verify_rejected')

    assert rows == [(k[2], 'b2')]


@pytest.mark.asyncio
async def test_pages_follow_the_cursor_newest_item_first_without_overlap(world: Any) -> None:
    _pg, project, k = world

    first, p1 = await _page(project, limit=2)
    second, p2 = await _page(project, limit=2, cursor=p1.next_cursor)
    third, p3 = await _page(project, limit=2, cursor=p2.next_cursor)

    assert [key for key, _ in first] == [k[5], k[4]]
    assert [key for key, _ in second] == [k[3], k[3], k[1], k[1]]
    assert [key for key, _ in third] == [k[0], k[0]]
    assert p1.next_cursor
    assert p2.next_cursor
    assert p3.next_cursor is None
    assert (p1.total.n, p1.total_rows.n) == (5, 8)


@pytest.mark.asyncio
async def test_a_cursor_of_another_sort_is_refused(world: Any) -> None:
    _pg, project, _k = world

    with pytest.raises(CursorError):
        await _page(project, cursor=encode_cursor('updated_at:desc', [1]))
    assert REGION_SORT != 'updated_at:desc'


@pytest.mark.asyncio
async def test_text_matches_regardless_of_stored_or_query_case_on_the_same_box(world: Any) -> None:
    _pg, project, k = world

    exact, _ = await _page(project, BoxQuery(text='abc-1234', text_match='exact'))
    upper, _ = await _page(project, BoxQuery(text='ABC1234', text_match='exact'))
    in_rejected, _ = await _page(
        project, BoxQuery(box_state='rejected', text='abc1234', text_match='exact')
    )

    # k5's matching box is rejected, so the default accepted/false_positive browse does not list it
    assert exact == upper == [(k[1], 'b2')]
    assert in_rejected == [(k[4], 'b2')]


@pytest.mark.asyncio
async def test_a_fragment_finds_the_box_through_the_text_copy_and_a_bare_text_is_a_fragment(
    world: Any,
) -> None:
    _pg, project, k = world
    await _copy_texts(project, k)

    fragment, _ = await _page(project, BoxQuery(text='bc-12', text_match='fragment'))
    bare, _ = await _page(project, BoxQuery(text='bc-12'))
    wildcards, _ = await _page(project, BoxQuery(text='A%C-12', text_match='fragment'))

    assert fragment == bare == [(k[1], 'b2')]
    # '%' is folded away, never a pattern: as a wildcard it would match 'ABC12'
    assert wildcards == []


@pytest.mark.asyncio
@pytest.mark.parametrize('query', ['ab', 'a-b', ' x '])
async def test_a_fragment_under_three_characters_is_refused(world: Any, query: str) -> None:
    _pg, project, _k = world

    with pytest.raises(TextTooShortError):
        await _page(project, BoxQuery(text=query, text_match='fragment'))


# --- plans -----------------------------------------------------------------------------------


PLAN_ITEMS = 100_000
"""Items of the plan project: two boxes each, so ``box_state`` holds many pages of every state and
detector and the planner has a real choice (a smaller project makes the by-state index as cheap as
the by-key one for the second statement)."""


@pytest.fixture(scope='module')
def plan_project(pg: Any) -> Any:
    """``(project, item keys newest first)`` of a project built once for the module, ``ANALYZE``
    run, no planner setting changed. With ``OP_CH2_SEED_PROJECT`` the gate's project is read as it is."""
    seeded = seeded_project()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = seeded
        if project is None:
            project = new_project(conn)
            seed_items(conn, project, rows=PLAN_ITEMS)
            conn.execute(
                'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, '
                "detector, ordinal) SELECT s.project_id, s.item_key, 'b' || o, "
                "'{0.1,0.1,0.2,0.3}'::real[], (ARRAY['accepted','accepted','accepted','accepted',"
                "'accepted','accepted','rejected','rejected','rejected','false_positive'])"
                '[(s.item_key + o) %% 10 + 1], random(), '
                "'det_' || (ARRAY['a','b','c'])[(s.item_key + o) %% 3 + 1], o "
                'FROM item_state s CROSS JOIN generate_series(0, 1) o WHERE s.project_id = %s',
                (project,),
            )
            conn.execute(
                'INSERT INTO txt.item_box_text (item_key, project_id, folds) SELECT item_key, '
                'project_id, upper(substr(md5(item_key::text), 1, 8)) FROM item_state '
                'WHERE project_id = %s',
                (project,),
            )
            for table in ('box_state', 'item_state', 'txt.item_box_text'):
                conn.execute(f'ANALYZE {table}')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s '
                'ORDER BY item_key DESC LIMIT 51',
                (project,),
            )
        ]
    return project, keys


@pytest.fixture
def plans(pg: Any, plan_project: Any) -> Any:
    project, keys = plan_project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn, project, keys


def _explain(conn: Any, sql: str, binder: Binder, project: uuid.UUID) -> str:
    sql = re.sub(r':([A-Za-z_]\w*)', r'%(\1)s', sql)
    rows = conn.execute('EXPLAIN ' + sql, {**binder.params, 'flt_project': project}).fetchall()
    return '\n'.join(r[0] for r in rows)


@pytest.mark.parametrize(
    ('bf', 'index'),
    [
        (BoxPageFilter(states=('accepted',)), 'ix_box_state_state'),
        (BoxPageFilter(detector='det_a'), 'ix_box_state_detector'),
        (BoxPageFilter(states=('accepted',), detector='det_a'), 'ix_box_state_detector_state'),
    ],
    ids=['x6_state', 'x26_detector', 'x27_state_and_detector'],
)
def test_a_page_of_items_is_an_ordered_range_of_its_box_index(
    plans: Any, bf: BoxPageFilter, index: str
) -> None:
    conn, project, _keys = plans
    binder = Binder(prefix='bx')

    plan = _explain(
        conn, box_items_statement(bf, '', binder, after=None, limit=51), binder, project
    )

    assert index in plan, plan
    assert 'Seq Scan on box_state' not in plan, plan


def test_the_second_statement_reads_the_boxes_of_the_page_items_by_key(plans: Any) -> None:
    conn, project, keys = plans
    binder = Binder(prefix='bx')
    sql = box_rows_statement(BoxPageFilter(states=('accepted',)), binder, keys=keys)

    plan = _explain(conn, sql, binder, project)

    # Either index reads exactly the page's keys: ``uq_box_state_item_box`` leads with ``item_key``;
    # ``ix_box_state_state`` (project, state, item_key) has equalities on its first two columns, so
    # ``item_key = ANY`` is an index search, not a filter. At 100k items the planner prices them
    # alike (335 vs 337) and takes the by-state one, so the plan is read for the bound, not the name.
    assert 'uq_box_state_item_box' in plan or 'ix_box_state_state' in plan, plan
    assert re.search(r'Index Cond: .*\(item_key = ANY', plan), plan
    assert 'Seq Scan on box_state' not in plan, plan


def test_the_fragment_probe_uses_the_trigram_index_x7(plans: Any) -> None:
    conn, project, _keys = plans
    plan = '\n'.join(
        r[0]
        for r in conn.execute(
            'EXPLAIN SELECT t.item_key FROM txt.item_box_text AS t '
            "WHERE t.project_id = %s AND t.folds LIKE '%%' || %s || '%%' LIMIT 10001",
            (project, 'BC12'),
        )
    )

    assert 'ix_item_box_text_trgm' in plan, plan
    assert 'Seq Scan' not in plan, plan
