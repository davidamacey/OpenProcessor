"""The card counts of a photo page when the request shows the test set.

The stored per-photo counts leave the held-out items out of ``items`` (they have their own
column); a page asked with ``include_test`` must count them in, as ``ImageCounts`` says: held-out
items count when the request asked for them. The page reads the same photos both ways and the
two answers must differ exactly by the held-out items.
"""

from __future__ import annotations

import re
from typing import Any

import psycopg
import pytest
from _item_read_support import new_project, seed_items

from src.db.repos.photo_reads import PageFilter, PageSegment, page_statement


pytestmark = pytest.mark.db

ROWS = 6
SEGMENT = PageSegment(
    kind='photos',
    seg='v',
    select_list='p.photo_key AS k0',
    key_labels='pg.k0',
    keyset_sql='p.photo_key < CAST(:ks0 AS bigint)',
    keyset_params={'ks0': 10**9},
    order_sql='p.photo_key DESC',
    outer_order_sql='pg.k0 DESC',
)


def _pg(sql: str) -> str:
    return re.sub(r'(?<!:):([a-z_]\w*)', r'%(\1)s', sql)


@pytest.fixture
def world(pg: Any) -> Any:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project(conn)
        seed_items(conn, project, ROWS)
        # one photo's item is held out, another's is set aside, a third is unlabelled
        conn.execute(
            'UPDATE item_state SET holdout = true WHERE item_key = '
            '(SELECT max(item_key) FROM item_state WHERE project_id = %s)',
            (project,),
        )
        conn.execute(
            'UPDATE item_state SET excluded = true WHERE item_key = '
            '(SELECT min(item_key) FROM item_state WHERE project_id = %s)',
            (project,),
        )
        conn.execute(
            'INSERT INTO photo_counts (photo_key, project_id, items, labeled, validated, '
            'unlabeled, in_holdout) SELECT photo_key, project_id, '
            'count(*) FILTER (WHERE NOT excluded AND NOT holdout), '
            'count(*) FILTER (WHERE NOT excluded AND NOT holdout AND class_id IS NOT NULL), '
            'count(*) FILTER (WHERE NOT excluded AND NOT holdout AND class_validated), '
            'count(*) FILTER (WHERE NOT excluded AND NOT holdout AND class_id IS NULL), '
            'count(*) FILTER (WHERE NOT excluded AND holdout) '
            'FROM item_state WHERE project_id = %s GROUP BY photo_key, project_id',
            (project,),
        )
        yield conn, project


def _cards(conn: Any, project: Any, *, include_test: bool) -> list[dict[str, Any]]:
    sql, params = page_statement(
        SEGMENT, PageFilter(), project_id=project, limit=ROWS + 1, include_test=include_test
    )
    cursor = conn.execute(_pg(sql), params)
    names = [c.name for c in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def test_a_request_that_shows_the_test_set_counts_the_held_out_items(world: Any) -> None:
    conn, project = world
    hidden = _cards(conn, project, include_test=False)
    shown = _cards(conn, project, include_test=True)

    assert (
        sum(c['items'] for c in hidden) == ROWS - 2
    )  # the held-out and the set-aside item are out
    assert sum(c['items'] for c in shown) == ROWS - 1  # the set-aside one never counts
    for card in shown:
        assert card['labeled'] + card['unlabeled'] == card['items'], card['photo_key']
    assert sum(c['in_holdout'] for c in shown) == sum(c['in_holdout'] for c in hidden) == 1
    assert {c['photo_key']: c['items'] for c in shown} != {
        c['photo_key']: c['items'] for c in hidden
    }
