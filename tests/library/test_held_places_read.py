"""The towns and regions of the sentence are read by one bounded walk of the held places (audit F4, N8).

Offline: the shape of the statement (no per-photo group, a cap on the walk and on each count) and the
budget row that must time that very statement. The plan tests as the application role are
``tests/db/test_understand_plans.py`` (pending the wave run).
"""

from __future__ import annotations

import re

from scripts.bench import library_bench_budgets as budgets
from src.db.repos import library_search_reads as search_reads, library_vocabulary_reads as reads


def test_the_statement_walks_the_held_places_and_counts_no_photo_group() -> None:
    sql = reads.places_sql(())
    assert 'WITH RECURSIVE' in sql
    assert 'GROUP BY' not in sql
    assert 'LIMIT :cap' in sql
    assert sql.count('LIMIT :count_cap') == 3  # two town counts and the region count
    assert '{kept}' not in sql
    assert 'EXISTS (SELECT 1 FROM photo_state' not in sql


def test_under_a_view_each_capped_count_probes_the_photo_state_of_its_own_rows() -> None:
    sql = reads.places_sql(('s.trashed_at IS NULL',))
    assert sql.count(search_reads.PLACE_IN_VIEW.format(tests='s.trashed_at IS NULL')) == 3


def test_every_count_is_under_a_limit_so_no_group_is_read_whole() -> None:
    sql = reads.places_sql(('s.trashed_at IS NULL',))
    counts = re.findall(
        r'SELECT count\(\*\) FROM \(SELECT 1 FROM photo_places(.*?)\) counted\b', sql
    )
    assert len(counts) == 3
    for count in counts:
        assert 'LIMIT :count_cap' in count, count


def test_the_budget_row_times_the_statement_the_service_runs() -> None:
    row = next(b for b in budgets.BUDGETS if b.name == 'understand')
    assert row.statement == reads.places_sql(())
    binds = row.binds({'p': 'project-uuid', 'word': 'rome'})
    assert set(binds) >= {'project', 'names', 'n', 'cap', 'count_cap'}
    assert binds['names'] == ['rome']
    assert binds['cap'] == reads.HELD_TOWN_CAP
