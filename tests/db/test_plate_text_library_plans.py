"""Plans of the statements revision 0058 adds (pending the wave run: needs PostgreSQL 18).

Every statement is explained as the application role under row-level security (``_app_plan``), or, for the body of
a ``txt`` definer function, as the owner of the copies, on a project of 100,000 photos beside a neighbour project
(``_plan_seed``): the two-edit key probe of ``txt.near_folds`` reads ``ix_item_box_text_del_keys`` and nothing by a
sequential scan; a chunk of the key backfill walks the copy's primary key in order; the plate text of a shared
photo is read by the item and box indexes. The plan tests of the library job's other statements (the work list of
the two analysers, the parent boxes and readings of a page, the filter and the typed search) are those of lanes
L18-L1 and L18-L2a, which add their statements to this module's seed.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import TEXT_OWNER, app_explain, app_plan_with_bodies
from _plan_seed import analyse, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.migrations.schema_0058 import changes
from src.db.repos.share_reads import _PLATE_TEXTS


pytestmark = pytest.mark.db

LARGE = ('photos', 'items', 'box_state', 'item_box_text')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'nearplan-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    other = neighbour(conn)
    for owner in (project, other):
        conn.execute(
            'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, detector, text, '
            "text_fold, ordinal) SELECT i.project_id, i.item_key, 'b' || o, '{0.1,0.1,0.2,0.2}'::real[], "
            "'accepted', 'det', upper(substr(md5(i.item_key::text || o), 1, 8)), "
            'upper(substr(md5(i.item_key::text || o), 1, 8)), o FROM items i '
            'CROSS JOIN generate_series(0, 1) o WHERE i.project_id = %s',
            (owner,),
        )
        conn.execute(
            'INSERT INTO txt.item_box_text (item_key, project_id, folds, del_keys) '
            'SELECT f.item_key, f.project_id, f.folds, txt.deletion_keys(f.folds, 2) FROM ('
            "SELECT item_key, project_id, string_agg(text_fold, ' ' ORDER BY ordinal) AS folds "
            'FROM box_state WHERE project_id = %s GROUP BY item_key, project_id) f',
            (owner,),
        )
    analyse(conn, 'photos', 'items', 'box_state')
    conn.execute('ANALYZE txt.item_box_text')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=('photos', 'items', 'item_state', 'box_state', 'txt.item_box_text'),
)


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """``(connection, project id)``: a library, one item holding two boxes of text per photo, the copy of each
    item's folds with its keys, and another project's rows beside them."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        conn.execute(
            'SET jit = off'
        )  # the application role runs with it off (roles.APP_ROLE_SETTINGS)
        yield conn, uuid.UUID(handle['project'])


def _compiled(statement: Any) -> tuple[str, dict[str, Any]]:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    return str(compiled), dict(compiled.params)


PLANNER_COSTS = pytest.mark.parametrize(
    'costs',
    [{}, {'random_page_cost': '4'}, {'random_page_cost': '8'}],
    ids=['as the product runs', 'random_page_cost 4 (the default)', 'random_page_cost 8'],
)
"""The probe reads the key index on the product's server (``random_page_cost = 1.1``) and on one left at the
default of 4 or tuned for slower disks: a probe the planner may join the other way round, with the table as
the outer relation, costs within a few percent of a sequential scan of the table at 4 (the plan CI chose once)
and more than one at 8."""


@PLANNER_COSTS
def test_the_two_edit_probe_of_near_folds_reads_the_key_index(
    planner: Any, costs: dict[str, str]
) -> None:
    conn, project = planner
    plan = app_plan_with_bodies(
        conn,
        'SELECT * FROM txt.near_folds(%(key)s, 2, 10001)',
        {'key': 'AB12CD34'},
        project=project,
        settings=costs,
    )
    assert 'ix_item_box_text_del_keys' in plan, plan
    assert 'Seq Scan on item_box_text' not in plan, plan


@PLANNER_COSTS
def test_the_cap_of_near_folds_is_a_limit_on_the_probe(planner: Any, costs: dict[str, str]) -> None:
    conn, project = planner
    plan = app_plan_with_bodies(
        conn,
        'SELECT * FROM txt.near_folds(%(key)s, 2, 25)',
        {'key': 'AB12CD34'},
        project=project,
        settings=costs,
    )
    assert 'ix_item_box_text_del_keys' in plan, plan
    assert 'Limit' in plan, plan


def test_a_backfill_chunk_walks_the_copys_primary_key_in_order(planner: Any) -> None:
    conn, _ = planner
    statement = changes.backfill_chunk_sql(last='%(last)s', into='', chunk=changes.BACKFILL_CHUNK)
    rows = app_explain(
        conn, 'EXPLAIN ' + statement, {'last': 0}, role=TEXT_OWNER
    ).fetchall()  # the DO block runs as the owner of the copies
    plan = '\n'.join(r[0] for r in rows)
    assert 'item_box_text_pkey' in plan, plan
    assert 'Seq Scan on item_box_text' not in plan, plan


def test_the_plate_text_of_a_shared_photo_is_read_by_the_item_and_box_indexes(planner: Any) -> None:
    conn, project = planner
    statement, params = _compiled(_PLATE_TEXTS)
    photo = conn.execute(
        'SELECT min(photo_key) FROM items WHERE project_id = %s', (project,)
    ).fetchone()[0]
    rows = app_explain(
        conn, 'EXPLAIN ' + statement, {**params, 'photo': photo, 'cap': 64}, project=project
    ).fetchall()
    plan = '\n'.join(r[0] for r in rows)
    assert 'ix_items_photo_key' in plan, plan
    assert 'uq_box_state_item_box' in plan, plan
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan
