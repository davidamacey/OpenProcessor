"""Revision 0020_library_advanced on a real PostgreSQL: row-level security of every new table.

The catalogue comparisons (tables, keys, indexes, policies, foreign keys) are in
``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``; the round trip of the
revision is in ``test_migrations.py``. This file proves the policy refuses another project's rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import _library_advanced_plan as plan
import psycopg
import pytest
from _research_seed import make_project
from psycopg import errors


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture(scope='module')
def world(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {'a': make_project(conn, 'adv-a'), 'b': make_project(conn, 'adv-b')}


@pytest.mark.parametrize('table', sorted(plan.TABLES))
def test_another_projects_rows_are_refused_and_never_seen(
    pg: PgDatabase, world, table: str
) -> None:
    with psycopg.connect(pg.conninfo('app')) as app:
        app.execute("SELECT set_config('op.scope', 'project', true)")
        app.execute("SELECT set_config('op.project_id', %s, true)", (str(world['b']),))
        assert app.execute(f'SELECT count(*) FROM {table}').fetchone() == (0,)  # nosec B608
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute(f'INSERT INTO {table} (project_id) VALUES (%s)', (world['a'],))  # nosec B608
