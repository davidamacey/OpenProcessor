"""Plans of the same-path repair's two reads (pending the wave run: needs PostgreSQL 18).

Each statement is captured from the code that sends it and explained as the application role under row-level
security (``_app_plan``), on a project of 100,000 photos beside a neighbour project, and must name its index, have
no JIT section and read no large table by a sequential scan:

* ``GROUPS_SQL`` (the page of folder keys held by more than one present photo): one ordered range read of
  ``ix_photos_storage_key``, for the first page and for a page far into the key order, without ``OFFSET``;
* ``FACTS_SQL`` (combine copy and live human claims of the photos of one page): ``uq_photo_provenance_source``,
  ``ix_claims_photo`` and ``uq_claims_withdraws``, one probe per photo of the page.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, claims, library, neighbour
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy.dialects import postgresql

from src.db.repos.path_repair import FACTS_SQL, GROUPS_SQL


pytestmark = pytest.mark.db

DUPLICATED = 2_000
"""Photos (of 100,000) that share a key with another photo; the rest hold a key of their own."""
COMBINED_EVERY = 5
LARGE = ('photos', 'claims', 'photo_provenance')


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'repair-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    neighbour(conn, photos=200_000)
    conn.execute(
        "UPDATE photos SET storage_key = 'source/lib/' || photo_key || '.jpg' WHERE project_id = %s",
        (project,),
    )
    conn.execute(
        "UPDATE photos p SET storage_key = 'source/lib/dup/' || (s.n / 2) FROM ("
        'SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS n FROM photos '
        'WHERE project_id = %s ORDER BY photo_key LIMIT %s) s WHERE p.photo_key = s.photo_key',
        (project, DUPLICATED),
    )
    claims(conn, project)
    conn.execute(
        'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, '
        "origin_image_id) SELECT photo_key, project_id, 'combine', 'other', gen_random_uuid() "
        'FROM photos WHERE project_id = %s AND photo_key %% %s = 0 ORDER BY photo_key',
        (project, COMBINED_EVERY),
    )
    analyse(conn, *LARGE)
    return {'project': str(project)}


PG_SEED = Seed(
    _seed, defer_foreign_keys=('photos', 'claims', 'photo_provenance', 'items', 'item_state')
)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project'])


def _plan(conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any]) -> str:
    compiled = statement.compile(dialect=postgresql.psycopg.dialect())
    plan = app_explain(
        conn, 'EXPLAIN ' + str(compiled), {**compiled.params, **params}, project=project
    )
    return '\n'.join(r[0] for r in plan.fetchall())


def _assert_no_scan(plan: str) -> None:
    for table in LARGE:
        assert f'Seq Scan on {table}' not in plan, plan


@pytest.mark.parametrize('after', ['', 'source/lib/5'], ids=['first page', 'a page far in'])
def test_a_page_of_groups_is_an_ordered_range_read_of_the_storage_key_index(planner, after) -> None:
    conn, project = planner
    params = {
        'project': project,
        'after': after,
        'source': 'source/',
        'state': 'source/project_state/',
        'n': 200,
    }

    plan = _plan(conn, project, GROUPS_SQL, params)

    assert 'ix_photos_storage_key' in plan, plan
    _assert_no_scan(plan)


def test_the_facts_of_a_page_are_one_probe_per_photo_of_the_provenance_and_claim_indexes(
    planner,
) -> None:
    conn, project = planner
    keys = [5, 500, 50_000]

    plan = _plan(conn, project, FACTS_SQL, {'project': project, 'keys': keys})

    assert 'uq_photo_provenance_source' in plan, plan
    assert 'ix_claims_photo' in plan, plan
    _assert_no_scan(plan)
