"""Plan of the projects list page as the application role (needs PostgreSQL 18).

``list_page_stmt`` is a keyset page: by slug, or by ``(updated_at, slug)`` served by
``ix_projects_updated_at_slug``. Over a deployment of 20,000 projects the page reads a bounded part of the
table, with no sort node and no OFFSET.
"""

from __future__ import annotations

import datetime as dt

import pytest
from _site_plan import connect, plan_of
from sqlalchemy.dialects import postgresql

from src.db.repos.projects import list_page_stmt


pytestmark = pytest.mark.db

PROJECTS = 20_000
LIMIT = 51


@pytest.fixture(scope='module')
def deployment(pg):
    with connect(pg) as conn:
        conn.execute(
            "INSERT INTO project_slugs (slug) SELECT 'p' || lpad(g::text, 6, '0') "
            'FROM generate_series(1, %s) g',
            (PROJECTS,),
        )
        conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
            "mlflow_experiment, created_by, updated_at) SELECT gen_random_uuid(), s.slug, s.slug, 'active', "
            "'projects/' || s.slug, s.slug || '__', s.slug, 'test', now() - s.n * interval '1 minute' "
            "FROM (SELECT slug, row_number() OVER () AS n FROM project_slugs WHERE slug LIKE 'p%%') s"
        )
        conn.execute('ANALYZE projects')
        yield conn


def _plan(conn, **kwargs) -> str:
    stmt = list_page_stmt(statuses=['active'], q=None, limit=LIMIT, **kwargs)
    compiled = stmt.compile(
        dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
    )
    return plan_of(conn, str(compiled), compiled.params, project=None)


@pytest.mark.parametrize('after', [None, 'cursor'])
def test_a_page_by_recency_reads_the_recency_index(deployment, after) -> None:
    cursor = (dt.datetime.now(dt.UTC) - dt.timedelta(minutes=5000), 'p005000') if after else None
    plan = _plan(deployment, sort='updated_at:desc', after=cursor)
    assert 'ix_projects_updated_at_slug' in plan, plan
    assert 'Seq Scan on projects' not in plan, plan
    assert 'Sort' not in plan, plan


@pytest.mark.parametrize('after', [None, 'cursor'])
def test_a_page_by_name_reads_the_slug_key(deployment, after) -> None:
    plan = _plan(deployment, sort='name:asc', after=(None, 'p005000') if after else None)
    assert 'Seq Scan on projects' not in plan, plan
    assert 'Sort' not in plan, plan
