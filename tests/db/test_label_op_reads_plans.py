"""Plans of the label-operation reads (lane S9e-ii; pending the wave run: needs PostgreSQL 18).

At library size (``_vector_world``'s project of 100,000 items beside another project's, analysed, no planner
option set):

* the census of detector names is a loose index scan of ``ix_detections_class_name`` (one probe per name);
* the adoptable counts read ``ix_item_state_adoptable`` (0018b: the unclassed items keyed by the detector's
  label, an index-only range read), the ids ``ix_item_state_adoptable`` or ``ix_item_state_class_updated``;
* the accept's writable counts and ids read ``ix_item_state_review_confidence`` (its partial predicate is the
  protections' conjunction), or the bar's range of ``ix_item_state_class_confidence`` where that index is the
  smaller (a validated class carries no confidence, so it holds no validated item);
* the held-back counts (items the bar matches that a protection holds back) read
  ``ix_item_state_held_back`` (0017f: the protected rows, the complement of the review-confidence index) and
  hold no sequential scan of ``item_state``.

With ``OP_CH2_SEED_PROJECT`` the gate's project is read as it is.
"""

from __future__ import annotations

import os
import re
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _site_plan import run
from _storage_seed import analyser
from _vector_world import SEARCH_WORLD_SEED
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.label_op_where import accept_bar, accept_where, adoptable_where
from src.db.repos.label_op_reads import accept_held_back, adoptable_by_name, detector_names
from src.db.repos.selection_reads import selection_class_counts, selection_crop_ids


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
NAMES = 40
BAR = 0.95
SOURCES = ['detector']


def _extras(conn: psycopg.Connection[Any], handle: dict[str, Any]) -> dict[str, Any]:
    project = uuid.UUID(handle['project'])
    det = analyser(conn, 'detector', 'plan-labelops')
    projects = [project]
    projects += [
        r[0]
        for r in conn.execute(
            'SELECT DISTINCT project_id FROM item_state WHERE project_id <> %s',
            (project,),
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
    return handle


PG_SEED = Seed(
    _extras,
    on=SEARCH_WORLD_SEED,
    defer_foreign_keys=('detections', 'class_registries', 'project_classes'),
)


@pytest.fixture(scope='module')
def planner(pg: PgDatabase) -> Any:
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
        yield conn, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def test_the_census_is_a_loose_index_scan_of_the_class_name_index(planner: Any) -> None:
    conn, project = planner
    found, plans = run(
        conn, project, lambda s: detector_names(s, project, limit=5000), entities=True
    )
    if not SEED_PROJECT:
        assert found == sorted(f'n{i}' for i in range(NAMES))
    plan = plans[0]
    assert 'Seq Scan on detections' not in plan, plan
    assert 'ix_detections_class_name' in plan, plan


def test_the_adoptable_counts_and_ids_read_the_class_index(planner: Any) -> None:
    conn, project = planner
    found, plans = run(
        conn, project, lambda s: adoptable_by_name(s, project, limit=5000), entities=True
    )
    if not SEED_PROJECT:
        assert len(found) == NAMES
    _ids, id_plans = run(
        conn,
        project,
        lambda s: selection_crop_ids(s, project, adoptable_where(['n1', 'n2', 'n3']), limit=20_000),
        entities=True,
    )
    for plan in (plans[0], id_plans[0]):
        assert 'Seq Scan on item_state' not in plan, plan
    assert 'ix_item_state_adoptable' in plans[0], plans[0]
    assert 'ix_item_state_adoptable' in id_plans[0] or 'ix_item_state_class_updated' in id_plans[0]


_CLASS_INDEX_BAR_RANGE = re.compile(
    r'(?:using|on) ix_item_state_class_confidence\b[^\n]*\n\s*Index Cond: [^\n]*class_confidence >= '
)


def _bar_range_on_the_class_index(plan: str) -> bool:
    """Whether the plan reads the bar as a range of ``ix_item_state_class_confidence``, the index of the
    same order as the review one. A validated class carries no confidence (the fold's class decision),
    so that index holds no validated item and only the excluded or dismissed ones are filtered out; the
    planner takes it when it is the smaller of the two, as in the gate's product-folded world. Our seed
    gives validated items a confidence, so the review index is the smaller there."""
    return bool(_CLASS_INDEX_BAR_RANGE.search(plan))


def test_the_accept_counts_and_ids_read_the_review_confidence_index(planner: Any) -> None:
    conn, project = planner
    where = accept_where(BAR, SOURCES)
    counts, count_plans = run(
        conn, project, lambda s: selection_class_counts(s, project, where, top=5000), entities=True
    )
    ids, id_plans = run(
        conn, project, lambda s: selection_crop_ids(s, project, where, limit=20_000), entities=True
    )
    if not SEED_PROJECT:
        assert counts
        assert ids
    for plan in (count_plans[0], id_plans[0]):
        assert 'Seq Scan on item_state' not in plan, plan
        assert 'ix_item_state_review_confidence' in plan or _bar_range_on_the_class_index(plan), (
            plan
        )


def test_the_held_back_counts_hold_no_sequential_scan_of_the_project(planner: Any) -> None:
    conn, project = planner
    held, plans = run(
        conn,
        project,
        lambda s: accept_held_back(s, project, accept_bar(BAR, SOURCES)),
        entities=True,
    )
    if not SEED_PROJECT:
        assert held.excluded > 0
        assert held.holdout > 0
        assert held.audit_sample > 0
    assert 'Seq Scan on item_state' not in plans[0], plans[0]
    assert 'ix_item_state_held_back' in plans[0], plans[0]


def test_a_project_the_world_does_not_hold_answers_empty(planner: Any) -> None:
    if SEED_PROJECT:
        pytest.skip('the gate reads one project as it is')
    conn, _project = planner
    nobody = uuid.uuid4()
    names, _ = run(conn, nobody, lambda s: detector_names(s, nobody, limit=10), entities=True)
    assert names == []
