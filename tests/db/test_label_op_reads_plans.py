"""Plans of the label-operation reads (lane S9e-ii; pending the wave run: needs PostgreSQL 18).

At library size (``_vector_world``'s project of 100,000 items beside another project's, analysed, no planner
option set):

* the census of detector names is a loose index scan of ``ix_detections_class_name`` (one probe per name);
* the adoptable counts and ids read ``ix_item_state_class_updated`` (the range ``class_id IS NULL``);
* the accept's writable counts and ids read ``ix_item_state_review_confidence`` (its partial predicate is the
  protections' conjunction);
* the held-back counts (items the bar matches that a protection holds back) hold no sequential scan of
  ``item_state``. Those items sit outside every partial index, so this test is the report of question 3 of
  the card: if it fails, the plan text in its message is what the owner decides on.

With ``OP_CH2_SEED_PROJECT`` the gate's project is read as it is.
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import PlanSession
from _storage_seed import analyser
from _vector_world import _More

from src.db.queries.label_op_where import accept_bar, accept_where, adoptable_where
from src.db.repos.label_op_reads import accept_held_back, adoptable_by_name, detector_names
from src.db.repos.selection_reads import selection_class_counts, selection_crop_ids


if TYPE_CHECKING:
    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
NAMES = 40
BAR = 0.95
SOURCES = ['detector']


class _Result(_More):
    def scalar(self) -> Any:
        return self._rows.scalar_one()


class _Session(PlanSession):
    async def execute(self, statement: Any, params: Any = None) -> Any:
        return _Result(await super().execute(statement, params))


@pytest.fixture(scope='module')
def planner(pg: PgDatabase, request: pytest.FixtureRequest) -> Any:
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
            return
        world: World = request.getfixturevalue('search_world')
        det = analyser(conn, 'detector', 'plan-labelops')
        projects = [world.project]
        projects += [
            r[0]
            for r in conn.execute(
                'SELECT DISTINCT project_id FROM item_state WHERE project_id <> %s',
                (world.project,),
            )
        ]
        # the neighbour looks the same, so each project's statistics describe it
        for project in projects:
            conn.execute(
                'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name) '
                "SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}', 'n' || (item_key %% %s) "
                'FROM items WHERE project_id = %s ORDER BY item_key',
                (det, NAMES, project),
            )
            conn.execute(
                "UPDATE item_state SET detector_class_name = 'n' || (item_key %% %s), "
                "class_source = 'detector', class_id = CASE WHEN item_key %% 23 = 0 THEN NULL ELSE class_id END, class_validated = (item_key %% 2 = 0 AND item_key %% 23 <> 0), "
                'excluded = item_key %% 71 = 0, holdout = item_key %% 61 = 0, audit_sample = item_key %% 53 = 0 '
                'WHERE project_id = %s',
                (NAMES, project),
            )
            conn.execute(
                'INSERT INTO class_registries (project_id, next_class_id) VALUES (%s, 5) '
                'ON CONFLICT DO NOTHING',
                (project,),
            )
            conn.execute(
                'INSERT INTO project_classes (project_id, class_id, name, name_key) '
                "SELECT %s, g, 'class ' || g, 'class_' || g FROM generate_series(0, 4) g "
                'ON CONFLICT DO NOTHING',
                (project,),
            )
        conn.execute('VACUUM ANALYZE item_state')
        conn.execute('VACUUM ANALYZE detections')
        yield conn, world.project


def _run(conn: psycopg.Connection[Any], read: Any) -> tuple[Any, list[str]]:
    session = _Session(conn)
    try:
        found = asyncio.run(read(session))
    finally:
        conn.execute('ROLLBACK')
    return found, session.plans


def test_the_census_is_a_loose_index_scan_of_the_class_name_index(planner: Any) -> None:
    conn, project = planner
    found, plans = _run(conn, lambda s: detector_names(s, project, limit=5000))
    if not SEED_PROJECT:
        assert found == sorted(f'n{i}' for i in range(NAMES))
    plan = plans[0]
    assert 'Seq Scan on detections' not in plan, plan
    assert 'ix_detections_class_name' in plan, plan


def test_the_adoptable_counts_and_ids_read_the_class_index(planner: Any) -> None:
    conn, project = planner
    found, plans = _run(conn, lambda s: adoptable_by_name(s, project, limit=5000))
    if not SEED_PROJECT:
        assert len(found) == NAMES
    _ids, id_plans = _run(
        conn,
        lambda s: selection_crop_ids(s, project, adoptable_where(['n1', 'n2', 'n3']), limit=20_000),
    )
    for plan in (plans[0], id_plans[0]):
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'ix_item_state_class_updated' in plan, plan


def test_the_accept_counts_and_ids_read_the_review_confidence_index(planner: Any) -> None:
    conn, project = planner
    where = accept_where(BAR, SOURCES)
    counts, count_plans = _run(conn, lambda s: selection_class_counts(s, project, where, top=5000))
    ids, id_plans = _run(conn, lambda s: selection_crop_ids(s, project, where, limit=20_000))
    if not SEED_PROJECT:
        assert counts
        assert ids
    for plan in (count_plans[0], id_plans[0]):
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'ix_item_state_review_confidence' in plan, plan


@pytest.mark.xfail(
    strict=True,
    reason='FX-IX (gate item, card question 3 of S9e-ii): the items a bar matches that a protection holds '
    'back are outside every partial index of item_state, so the exact held-back counts read the '
    "project's classed items by a parallel sequential scan (about 9,000 cost units at 100,000 items). "
    'The owner decides: cap the counts at TOTAL_CAP, or a seventh index; the lane changes neither.',
)
def test_the_held_back_counts_hold_no_sequential_scan_of_the_project(planner: Any) -> None:
    conn, project = planner
    held, plans = _run(conn, lambda s: accept_held_back(s, project, accept_bar(BAR, SOURCES)))
    if not SEED_PROJECT:
        assert held.excluded > 0
        assert held.holdout > 0
        assert held.audit_sample > 0
    assert 'Seq Scan on item_state' not in plans[0], plans[0]


def test_a_project_the_world_does_not_hold_answers_empty(planner: Any) -> None:
    if SEED_PROJECT:
        pytest.skip('the gate reads one project as it is')
    conn, _project = planner
    nobody = uuid.uuid4()
    names, _ = _run(conn, lambda s: detector_names(s, nobody, limit=10))
    assert names == []
