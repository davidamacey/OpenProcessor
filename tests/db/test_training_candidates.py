"""``GET /regions/training_candidates`` rows read from the record, and the plans of their statements
(pending the wave run: needs PostgreSQL 18).

Each mode runs ``candidate_page`` as the application role over a small seeded project; the route's
own work is ``tests/curation/test_regions_route.py``, the mode table is
``tests/curation/test_training_candidates.py``. The plan tests (the planner at its defaults, on a
project of 100,000 items) name X6, X26, X27 for the box modes and read the item-level modes without
a sequential scan.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _candidate_world import PROFILE, build_world
from _item_read_support import PLAN_ROWS, new_project, seed_items, seeded_project
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.item_filter import FilterScope
from src.db.queries.item_filter.boxes import box_items_statement, items_only_statement
from src.db.queries.item_filter.scope import Binder
from src.db.session import async_session_factory
from src.domain.item_filter import ItemFilter
from src.services.curation.list_cursor import CursorError
from src.services.curation.training_candidates import (
    candidate_mode,
    candidate_page,
    candidate_where,
)


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def world(pg_env: Any) -> tuple[Any, uuid.UUID, list[int]]:
    """``(server, project, item keys ascending)``: the eight items of ``_candidate_world``."""
    return build_world(pg_env)


async def _rows(
    project: uuid.UUID, mode: str, *, class_id: int | None = None, **over: Any
) -> tuple[list[tuple[int, str | None]], Any]:
    async with async_session_factory()() as session:
        _spec, page = await candidate_page(
            session,
            project,
            mode,
            PROFILE,
            f=ItemFilter(class_id=class_id),
            **({'cursor': None, 'limit': 50} | over),
        )
    return page.rows, page


@pytest.mark.asyncio
async def test_a_blind_spot_is_the_segmenters_accepted_box_of_a_verified_item_the_detector_missed(
    world: Any,
) -> None:
    _pg, project, k = world

    rows, page = await _rows(project, 'detector_blind_spots')

    # k1 is verified with an accepted segmenter box but its detector hit; k7 is the holdout
    assert rows == [(k[0], 'b1')]
    assert (page.total.n, page.total_rows.n) == (1, 1)


@pytest.mark.asyncio
async def test_low_conf_correct_needs_the_same_box_accepted_low_and_the_detectors(
    world: Any,
) -> None:
    _pg, project, k = world

    rows, page = await _rows(project, 'low_conf_correct')

    # k1's low box is rejected (and the item has another accepted box): not a candidate
    assert rows == [(k[2], 'b1')]
    assert (page.total.n, page.total_rows.n) == (1, 1)


@pytest.mark.asyncio
async def test_a_false_positive_is_the_kept_box_whatever_the_items_status(world: Any) -> None:
    _pg, project, k = world

    rows, _ = await _rows(project, 'false_positives')

    assert rows == [(k[6], 'b1')]


@pytest.mark.asyncio
async def test_disagreement_and_human_corrected_are_one_item_row_each(world: Any) -> None:
    _pg, project, k = world

    both, both_page = await _rows(project, 'disagreement')
    human, human_page = await _rows(project, 'human_corrected')

    # k0 ran both too but has no `det:hit`; k7 is the holdout
    assert both == [(k[4], None)]
    assert human == [(k[5], None)]
    assert (both_page.total.n, both_page.total_rows.n) == (1, 1)
    assert (human_page.total.n, human_page.total_rows.n) == (1, 1)


@pytest.mark.asyncio
async def test_a_class_narrows_every_mode(world: Any) -> None:
    _pg, project, k = world

    in_class, _ = await _rows(project, 'low_conf_correct', class_id=2)
    other_class, _ = await _rows(project, 'low_conf_correct', class_id=1)

    assert in_class == [(k[2], 'b1')]
    assert other_class == []


@pytest.mark.asyncio
async def test_the_frozen_holdout_is_never_a_candidate_in_any_mode(world: Any) -> None:
    _pg, project, k = world

    for mode in (
        'detector_blind_spots',
        'low_conf_correct',
        'disagreement',
        'human_corrected',
        'false_positives',
    ):
        rows, _ = await _rows(project, mode)
        assert k[7] not in {key for key, _box in rows}, mode


@pytest.mark.asyncio
async def test_a_cursor_another_route_minted_is_refused(world: Any) -> None:
    _pg, project, _k = world

    with pytest.raises(CursorError):
        await _rows(project, 'false_positives', cursor='not-a-cursor')


# --- plans -----------------------------------------------------------------------------------


@pytest.fixture(scope='module')
def plans(pg: Any) -> Any:
    """``(connection, project)``: the gate's harness project, or a project of ``PLAN_ROWS`` items
    built here beside another's, so the planner reads statistics of a table of a size it has to
    choose indexes for."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = seeded_project(conn)
        if project is None:
            project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
        yield conn, project


def _big_project(conn: Any) -> uuid.UUID:
    """``PLAN_ROWS`` items with a region result, three boxes of mixed state and detector, and a
    human-labelled tenth: with a handful of rows every index costs the same and the planner may take
    any of them."""
    project = new_project(conn)
    seed_items(conn, project, PLAN_ROWS)
    det = analyser(conn)
    conn.execute(
        'INSERT INTO item_region_results (item_key, project_id, analyser_id, status, verified, '
        "detector_chain) SELECT item_key, project_id, %s, 'detected', item_key %% 2 = 0, "
        "string_to_array((ARRAY['det:hit', 'det:miss,sam3:hit', 'det:hit,sam3:hit', ''])"
        "[1 + item_key %% 4], ',') FROM item_state WHERE project_id = %s",
        (det, project),
    )
    conn.execute(
        "UPDATE item_state SET region_label_source = 'human' WHERE project_id = %s "
        'AND item_key %% 10 = 0',
        (project,),
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, '
        "ordinal) SELECT project_id, item_key, 'b' || n, '{0.1,0.1,0.2,0.3}'::real[], "
        "(ARRAY['accepted', 'rejected', 'proposed', 'false_positive'])[1 + (item_key + n) %% 4], "
        "random(), (ARRAY['det', 'other', 'sam3'])[1 + (item_key * (n + 1)) %% 3], n "
        'FROM item_state, generate_series(0, 2) AS n WHERE project_id = %s',
        (project,),
    )
    for table in ('item_state', 'item_region_results', 'box_state'):
        conn.execute(f'ANALYZE {table}')
    return project


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    _big_project(conn)
    return {'project': str(_big_project(conn))}


PG_SEED = Seed(
    _seed, defer_foreign_keys=('photos', 'items', 'item_state', 'item_region_results', 'box_state')
)


def _explain(conn: Any, sql: str, params: dict[str, Any], project: uuid.UUID) -> str:
    sql = re.sub(r'(?<!:):([A-Za-z_]\w*)', r'%(\1)s', sql)
    rows = app_explain(conn, 'EXPLAIN ' + sql, {**params, 'flt_project': project}).fetchall()
    return '\n'.join(r[0] for r in rows)


@pytest.mark.parametrize(
    ('mode', 'index'),
    [
        ('detector_blind_spots', 'ix_box_state_detector_state'),
        ('low_conf_correct', 'ix_box_state_detector_state'),
        ('false_positives', 'ix_box_state_state'),
    ],
)
def test_a_box_mode_page_is_an_ordered_range_of_its_box_index(
    plans: Any, mode: str, index: str
) -> None:
    conn, project = plans
    spec = candidate_mode(mode, PROFILE)
    where = candidate_where(spec, FilterScope(), ItemFilter(), with_boxes=False)
    binder = Binder(prefix='bx')
    sql = box_items_statement(spec.boxes, where.where, binder, after=None, limit=51)

    plan = _explain(conn, sql, {**where.params, **binder.params}, project)

    assert index in plan, plan
    assert 'Seq Scan on box_state' not in plan, plan


@pytest.mark.parametrize('mode', ['disagreement', 'human_corrected'])
def test_an_item_mode_page_reads_the_items_by_their_key_and_the_chain_by_item_key(
    plans: Any, mode: str
) -> None:
    conn, project = plans
    spec = candidate_mode(mode, PROFILE)
    where = candidate_where(spec, FilterScope(), ItemFilter(), with_boxes=False)
    binder = Binder(prefix='bx')
    sql = items_only_statement(where.where, binder, after=None, limit=51)

    plan = _explain(conn, sql, {**where.params, **binder.params}, project)

    # the page is newest first by item_key: the project's items (``ix_item_state_project_key``, revision
    # 0055: its own key range, not every project's) and their region results are read in key order and
    # merged, so the first 51 matches end the read
    assert 'Index Scan Backward using ix_item_state_project_key' in plan, plan
    assert re.search(r'Index (Only )?Scan (Backward )?using pk_item_region_results', plan), plan
    assert 'Seq Scan' not in plan, plan
    assert 'Sort' not in plan, plan
