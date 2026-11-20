"""The SQL and the Python reading of a review tab select the same rows (15b section 6.2).

The SQL runs on SQLite over random state rows: ``strpos`` is mapped to ``instr`` and the review
literal is the same boolean text, so the check is of the predicate's logic, not the planner.
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any

import pytest

from src.db.models.item_state import ItemStateRow
from src.db.queries.item_filter import FilterNotMovedError
from src.db.queries.item_filter.review import tab_sql
from src.db.queries.item_filter.scope import Binder
from src.domain import review_tabs
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE


COLUMNS = [c.name for c in ItemStateRow.__table__.columns]
SOURCES = [
    'human',
    'human_move',
    'vlm',
    'vlm_unmatched',
    'vlm_new_class_pending',
    LABEL_IMPORT_CLASS_SOURCE,
    None,
]
STATUSES = ['detected', 'verify_rejected', 'false_positive', 'no_region_visible', None]


def random_row(rng: random.Random) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(COLUMNS)
    row.update(
        class_validated=rng.random() < 0.3,
        excluded=rng.random() < 0.2,
        needs_new_class=rng.random() < 0.3,
        audit_sample=rng.random() < 0.3,
        vlm_class_empty=rng.random() < 0.3,
        combine_conflict=rng.random() < 0.3,
        region_validated=rng.random() < 0.3,
        review_dismissed_at=rng.choice([None, '2026-01-01']),
        class_id=rng.choice([None, 1, 2]),
        class_source=rng.choice(SOURCES),
        vlm_confidence=rng.choice(['high', 'medium', 'low', None]),
        region_status=rng.choice(STATUSES),
        region_count=rng.randint(0, 2),
        region_rejected_count=rng.randint(0, 2),
        class_confidence=rng.choice([None, 0.1, 0.8]),
    )
    return row


@pytest.mark.parametrize('tab', review_tabs.TALLIED_TABS)
def test_the_sql_and_the_python_reading_of_a_tab_select_the_same_rows(tab: str) -> None:
    rng = random.Random(7)
    rows = [random_row(rng) for _ in range(400)]
    db = sqlite3.connect(':memory:')
    db.execute(f'CREATE TABLE s ({", ".join(COLUMNS)})')
    db.executemany(
        f'INSERT INTO s VALUES ({", ".join("?" * len(COLUMNS))})',
        [[r[c] for c in COLUMNS] for r in rows],
    )
    sql = tab_sql(tab, Binder()).replace('strpos(', 'instr(')
    chosen = {r[0] for r in db.execute(f'SELECT rowid FROM s WHERE {sql}')}
    expected = {i + 1 for i, r in enumerate(rows) if review_tabs.matches(tab, r)}
    assert chosen == expected
    assert expected, 'the sample holds at least one row of the tab'


@pytest.mark.parametrize('tab', review_tabs.TALLIED_TABS)
def test_a_tab_the_state_row_answers_is_the_domains_own_sql(tab: str) -> None:
    sql = tab_sql(tab, Binder())
    assert review_tabs.sql_predicate(tab) in sql


@pytest.mark.parametrize(('tab', 'family'), [('outliers', 'cluster fit'), ('uncertainty', 'probe')])
def test_a_tab_of_a_family_not_moved_names_the_family(tab: str, family: str) -> None:
    with pytest.raises(FilterNotMovedError) as err:
        tab_sql(tab, Binder())
    assert err.value.family == family


def test_an_open_tab_leads_with_the_literal_the_partial_index_proves() -> None:
    sql = tab_sql('to_label', Binder())
    assert sql.startswith(
        'NOT s.class_validated AND NOT s.excluded AND s.review_dismissed_at IS NULL'
    )
