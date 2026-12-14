"""Plan of the OCR line insert of ``text_search`` as the application role (needs PostgreSQL 18).

``insert_text_lines`` sends one multi-row ``INSERT ... VALUES`` per chunk of ``LINE_INSERT_CHUNK`` rows (not one
statement per row); each insert is planned as the application role under row-level security, and no statement
reads ``text_lines`` or the photos in full.
"""

from __future__ import annotations

import pytest
from _site_plan import assert_plan, connect, run_real
from _site_world import ITEM_WORLD_TABLES, item_world_seed, world_of
from fixtures.seed_cache import Seed

from src.db.repos import text_search


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PG_SEED = Seed(item_world_seed, defer_foreign_keys=ITEM_WORLD_TABLES)


def test_the_lines_are_inserted_in_chunks_of_multi_row_statements(pg) -> None:
    project = world_of(pg, PG_SEED)
    with connect(pg) as conn:
        photo = conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (project,),
        ).fetchone()[0]
        det = conn.execute('SELECT analyser_id FROM analysers LIMIT 1').fetchone()[0]
        n = text_search.LINE_INSERT_CHUNK * 2 + 5
        rows = [
            {
                'project_id': project,
                'photo_key': photo,
                'item_key': None,
                'analyser_id': det,
                'seq': seq % 30000,
                'text': f'line {seq}',
                'text_raw': None,
                'box_norm': [0.1, 0.1, 0.2, 0.2],
            }
            for seq in range(n)
        ]
        _, plans = run_real(conn, project, lambda s: text_search.insert_text_lines(s, rows))
    assert len(plans) == 3
    for plan in plans:
        assert 'Insert on text_lines' in plan, plan
        assert_plan(
            plan,
            never_scanned=(
                'text_lines',
                'photos',
            ),
        )
