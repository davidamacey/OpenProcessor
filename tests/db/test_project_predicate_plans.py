"""A joined project-owned table names the project, so the planner reads only the project's rows.

Pending the wave run: needs PostgreSQL 18. The statements run as the application role under row-level
security (``_app_plan``). A table that carries no ``project_id`` predicate of its own while another
table of the same statement does is read through the policy alone: the policy is an ``OR`` of two
``InitPlan`` values, which is neither an index condition nor a selective estimate, so a set-wise read
of that table (an aggregate, a sweep, a sort over every match) scans it whole, every other project's
rows included (https://www.postgresql.org/docs/18/ddl-rowsecurity.html). Each test reads the plan of
one statement at the size a library holds (``_plan_seed``: a project of 100,000 photos beside another
of the same size) and checks that every project-owned table of the statement is read under the
project's own id.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import PlanSession
from _plan_seed import ROWS, analyse, boxes, captures, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from src.db.queries.item_filter.photos import PhotoBinder, photo_clauses
from src.db.queries.item_filter.registry import FilterSql
from src.db.repos import (
    export_reads,
    library_events,
    photo_reads,
    raw_labels,
    reclassify_reads,
    rerun_reads,
    stats_reads,
    sum_compact,
)
from src.domain import tallies
from src.domain.item_filter import ItemFilter


pytestmark = pytest.mark.db

_SCAN = re.compile(r'(?:Seq Scan|Index Scan|Index Only Scan|Bitmap Heap Scan)\b.*? on (\w+)')


def scans(plan: str) -> dict[str, list[str]]:
    """The text of every scan node of ``plan`` by table (the node's own line up to the next node)."""
    found: dict[str, list[str]] = {}
    nodes = re.split(r'\n(?=\s*->)', plan)
    for node in nodes:
        head = node.lstrip(' -\n>').splitlines()
        match = _SCAN.match(head[0]) if head else None
        if match:
            found.setdefault(match.group(1), []).append(node)
    return found


def assert_names_the_project(plan: str, project: uuid.UUID, *tables: str) -> None:
    """Every scan of each of ``tables`` carries the project's id in its own conditions."""
    by_table = scans(plan)
    for table in tables:
        assert table in by_table, f'{table} is not scanned:\n{plan}'
        for node in by_table[table]:
            assert str(project) in node, f'{table} is read without the project:\n{plan}'


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'pp-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn, ROWS)
    det = seed.analyser(conn)
    for owned in (project, other):
        boxes(conn, owned, det)
        captures(conn, owned, det)
        conn.execute(
            'INSERT INTO class_opinions (item_key, project_id, source, analyser_id, class_name, '
            'outcome, confidence_cat, raw_label, proposed_class) SELECT item_key, project_id, '
            "'vlm', %s, 'car', CASE item_key %% 3 WHEN 0 THEN 'unmatched' WHEN 1 "
            "THEN 'new_class_pending' ELSE 'matched' END, 'high', 'lab' || item_key %% 50, "
            "CASE WHEN item_key %% 3 = 1 THEN 'name' || item_key %% 40 END FROM items "
            'WHERE project_id = %s',
            (det, owned),
        )
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, taken_local, lat, lon, revision, '
            "updated_at) SELECT photo_key, project_id, timestamp '2026-01-01' + "
            "photo_key * interval '1 minute', 48.1, 11.5, 0, now() FROM photos WHERE project_id = %s",
            (owned,),
        )
        conn.execute(
            'INSERT INTO photo_places (photo_key, project_id, analyser_id, country_code, admin1) '
            "SELECT photo_key, project_id, %s, 'DE', 'BY' FROM photos WHERE project_id = %s",
            (det, owned),
        )
        row = conn.execute(
            'INSERT INTO dataset_imports (project_id, source_key, format, mapping, options) '
            "VALUES (%s, 'src', 'yolo', '[]', '{}') RETURNING id",
            (owned,),
        ).fetchone()
        assert row
        imported = row[0]
        conn.execute(
            'INSERT INTO photo_provenance (photo_key, project_id, kind, import_id, label_state) '
            "SELECT photo_key, project_id, 'import', %s, 'negative' FROM photos "
            'WHERE project_id = %s ORDER BY photo_key',
            (imported, owned),
        )
    analyse(
        conn,
        'region_boxes',
        'box_state',
        'photo_capture',
        'class_opinions',
        'photo_state',
        'photo_places',
        'photo_provenance',
    )
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'region_boxes',
        'box_state',
        'photo_capture',
        'class_opinions',
        'photo_state',
        'photo_places',
        'photo_provenance',
        'dataset_imports',
    ),
)


@pytest.fixture(scope='module')
def world(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


def explain(conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any]) -> str:
    """The plan of a statement written with ``:name`` parameters, as the application role."""
    compiled = (statement if hasattr(statement, 'compile') else text(statement)).compile(
        dialect=postgresql.psycopg.dialect()
    )
    rows = app_explain(
        conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **params}, project=project
    )
    return '\n'.join(r[0] for r in rows)


def _plans(conn: Any, project: uuid.UUID, call: Any) -> list[str]:
    session = PlanSession(conn)
    asyncio.run(call(session, project))
    return session.plans


def test_the_filtered_summary_joins_read_the_project_alone(world) -> None:
    conn, project = world
    params = {'flt_project': project}
    items = explain(
        conn, project, stats_reads._FILTERED_ITEMS.format(no_class=-1, where=''), params
    )
    box_plan = explain(conn, project, stats_reads._FILTERED_BOX.format(where=''), params)
    assert_names_the_project(items, project, 'item_state', 'photos')
    assert_names_the_project(box_plan, project, 'item_state', 'box_state')


def test_the_proposed_names_read_the_project_alone(world) -> None:
    conn, project = world
    plans = _plans(
        conn,
        project,
        lambda s, p: raw_labels.proposal_groups(s, p, FilterSql('', {}), size=10, samples=3),
    )
    assert_names_the_project(plans[0], project, 'class_opinions', 'item_state')
    plans = _plans(
        conn, project, lambda s, p: raw_labels.proposal_named_count(s, p, FilterSql('', {}))
    )
    assert_names_the_project(plans[0], project, 'class_opinions', 'item_state')


def test_the_unmatched_answers_read_the_project_alone(world) -> None:
    conn, project = world
    session = PlanSession(conn)
    labels = asyncio.run(reclassify_reads.unmatched_labels(session, project))
    assert labels
    assert_names_the_project(session.plans[0], project, 'class_opinions', 'item_state')
    session = PlanSession(conn)
    asyncio.run(reclassify_reads.unmatched_chunk(session, project, labels[0], limit=50))
    assert_names_the_project(session.plans[0], project, 'class_opinions', 'item_state')


def test_the_rerun_cohort_counts_read_the_project_alone(world) -> None:
    conn, project = world
    where = FilterSql('', {})
    count = _plans(conn, project, lambda s, p: rerun_reads.count_cohort(s, p, where))
    assert_names_the_project(count[0], project, 'item_state', 'box_state')
    split = _plans(conn, project, lambda s, p: rerun_reads.cohort_breakdown(s, p, where))
    assert_names_the_project(split[0], project, 'item_state', 'box_state')


def test_the_unlocated_photo_count_reads_the_project_alone(world) -> None:
    conn, project = world
    session = PlanSession(conn)
    asyncio.run(
        photo_reads.count_matching_photos(
            session, project, photo_reads.PhotoFilterSql([], '', {}), located=False
        )
    )
    assert_names_the_project(session.plans[0], project, 'photos', 'photo_capture')


def test_the_place_sweeps_read_the_project_alone(world) -> None:
    conn, project = world
    session = PlanSession(conn)
    asyncio.run(library_events.area_centre(session, project, 'DE', 'BY'))
    [area] = session.plans
    assert_names_the_project(area, project, 'photo_state', 'photo_places')


def test_the_negative_frames_read_the_project_alone(world) -> None:
    conn, project = world
    plan = explain(conn, project, export_reads._NEGATIVE_FRAMES, {'project': project})
    assert_names_the_project(plan, project, 'photo_provenance', 'photos')


@pytest.mark.parametrize(
    ('kind', 'tables'),
    [
        (tallies.KIND_ITEMS, ('item_state', 'photos')),
        (tallies.KIND_PHOTOS, ('photos', 'photo_capture')),
        (tallies.KIND_PHOTO_COUNTS, ('photos', 'item_state')),
    ],
)
def test_the_compactor_truth_reads_the_project_alone(
    world, kind: int, tables: tuple[str, ...]
) -> None:
    conn, project = world
    spec = next(s for s in sum_compact.SPECS if s.kind == kind)
    plan = explain(conn, project, spec.truth, {'p': project})
    assert_names_the_project(plan, project, *tables)


def test_the_public_id_filter_reads_the_photos_through_the_project_index(world) -> None:
    """``uq_photos_image_id`` leads with ``project_id``: the key list names the project, so the lookup is
    an index condition and not a filter over the whole table beside the policy."""
    conn, project = world
    ids = [
        r[0]
        for r in conn.execute(
            'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 50',
            (project,),
        )
    ]
    binder = PhotoBinder()
    [clause] = photo_clauses(
        ItemFilter(image_ids=[i.hex for i in ids]), binder, key='s.photo_key', project=project
    )
    plan = explain(
        conn,
        project,
        f'SELECT s.item_key FROM item_state s WHERE s.project_id = :p AND {clause}',
        {**binder.params, 'p': project},
    )
    assert_names_the_project(plan, project, 'photos')
    assert 'uq_photos_image_id' in plan, plan
