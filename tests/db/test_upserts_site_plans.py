"""Plan of the keyed upsert as the application role (needs PostgreSQL 18).

``upsert_distinct`` keeps the last row of a repeated key (``dedupe``: ``ON CONFLICT DO UPDATE`` cannot touch one
row twice in a statement) and sends one ``INSERT ... ON CONFLICT (key) DO UPDATE ... WHERE row IS DISTINCT FROM``
whose arbiter is the primary key, never a read of the table.
"""

from __future__ import annotations

import pytest
from _research_seed import make_project
from _site_plan import connect, run_real

from src.db.models.config import ProjectKeymap
from src.db.repos import upserts


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def test_the_last_row_of_a_repeated_key_is_kept() -> None:
    rows = [{'k': 1, 'v': 'a'}, {'k': 2, 'v': 'b'}, {'k': 1, 'v': 'c'}]
    assert upserts.dedupe(rows, ['k']) == [{'k': 1, 'v': 'c'}, {'k': 2, 'v': 'b'}]


def test_a_repeated_key_is_one_upsert_on_the_primary_key(pg) -> None:
    with connect(pg) as conn:
        project = make_project(conn, 'upsert-a')
        rows = [
            {'project_id': project, 'overrides': {'a': ['x']}, 'updated_by': 'one'},
            {'project_id': project, 'overrides': {'a': ['y']}, 'updated_by': 'two'},
        ]
        written, plans = run_real(
            conn,
            project,
            lambda s: upserts.upsert_distinct(s, ProjectKeymap, rows, key=['project_id']),
        )
        assert written == 1
        assert 'Conflict Arbiter Indexes: pk_project_keymaps' in plans[0], plans[0]
        assert 'Seq Scan' not in plans[0], plans[0]
        stored = conn.execute(
            'SELECT updated_by FROM project_keymaps WHERE project_id = %s', (project,)
        ).fetchone()
        assert stored == ('two',)
