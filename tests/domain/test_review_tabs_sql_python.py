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
from src.db.queries.item_filter import review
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


PROBE_TABS = [t for t in review_tabs.TABS if 'result' in review_tabs.reads_of(t)]
# ``all`` also reads the membership score, which the SQLite world has no table for; its probe leaf
# is the one ``uncertainty`` reads
SQLITE_TABS = [t for t in PROBE_TABS if 'membership' not in review_tabs.reads_of(t)]
PROBE_CLASSES = ['car', 'truck', 'bus', None]
# ``project_classes`` of the registry: class id -> name_key (the item's class is read through it)
REGISTRY = {1: 'car', 2: 'truck'}


def test_the_four_probe_tabs_are_the_tabs_that_read_a_result_table() -> None:
    assert sorted(PROBE_TABS) == ['all', 'disagreements', 'model_disagreements', 'uncertainty']


@pytest.mark.parametrize('tab', SQLITE_TABS)
def test_the_sql_and_the_python_reading_of_a_probe_tab_select_the_same_rows(tab: str) -> None:
    rng = random.Random(11)
    rows = [random_row(rng) for _ in range(600)]
    db = _world(REGISTRY)
    expected: set[int] = set()
    for n, row in enumerate(rows, start=1):
        row['item_key'] = n
        row['project_id'] = 'p'
        row['detector_class_name'] = rng.choice(['car', 'truck', 'bus', None])
        row['probe_dismissed_class'] = rng.choice([None, 'car', 'truck'])
        probe = rng.choice(PROBE_CLASSES)
        entropy = rng.choice([None, 0.4])
        has_row = rng.random() < 0.8
        db.execute(
            f'INSERT INTO s VALUES ({", ".join("?" * len(COLUMNS))})', [row[c] for c in COLUMNS]
        )
        if has_row:
            db.execute('INSERT INTO probe_predictions VALUES (?, ?, ?, NULL)', (n, entropy, probe))
        python_row = {
            **row,
            'probe_pred_entropy': entropy if has_row else None,
            'probe_class': probe if has_row else None,
            'class_name': REGISTRY.get(row['class_id']),
        }
        if review_tabs.reads_of(tab) <= {'item', 'result', 'registry'} and _eval_tab(
            tab, python_row
        ):
            expected.add(n)
    chosen = {r[0] for r in db.execute(f'SELECT item_key FROM s WHERE {_sqlite(tab)}')}
    assert chosen == expected
    assert expected, 'the sample holds at least one row of the tab'


def _world(registry: dict[int, str]) -> sqlite3.Connection:
    """``s`` with the tables a registry or probe condition reads, for one project ``p``."""
    db = sqlite3.connect(':memory:')
    db.execute(f'CREATE TABLE s ({", ".join(COLUMNS)})')
    db.execute(
        'CREATE TABLE probe_predictions '
        '(item_key INTEGER PRIMARY KEY, entropy, class_name, class_id_hint)'
    )
    db.execute('CREATE TABLE project_classes (project_id, class_id, name_key, deprecated)')
    db.execute('CREATE TABLE project_class_former_names (project_id, class_id, name_key)')
    db.executemany('INSERT INTO project_classes VALUES ("p", ?, ?, 0)', registry.items())
    return db


def _sqlite(tab: str) -> str:
    """The tab's SQL in SQLite's dialect."""
    sql = tab_sql(tab, Binder()).replace('strpos(', 'instr(')
    sql = sql.replace(
        "regexp_replace(lower(s.detector_class_name), '[ -]', '_', 'g')",
        'lower(s.detector_class_name)',
    )
    sql = sql.replace(
        "regexp_replace(lower((SELECT pp.class_name FROM probe_predictions pp WHERE pp.item_key = s.item_key)), '[ -]', '_', 'g')",
        '(SELECT pp.class_name FROM probe_predictions pp WHERE pp.item_key = s.item_key)',
    )
    return sql.replace('IS DISTINCT FROM', 'IS NOT').replace(' IS NOT DISTINCT FROM ', ' IS ')


# The item is in class 1, ``automobile``, which was ``car``. ``said`` is the model's word for it.
@pytest.mark.parametrize(
    ('said', 'hint', 'new_car_class', 'listed'),
    [
        ('car', None, False, False),  # the old name of the item's own class
        ('car', None, True, True),  # the name is held again: the model means that class
        ('truck', None, False, True),
        ('car', 1, True, False),  # a probe row carries the id: the same class
        ('automobile', 2, False, True),
    ],
)
def test_a_renamed_class_is_not_listed_as_disagreeing_with_its_old_name(
    said: str, hint: int | None, new_car_class: bool, listed: bool
) -> None:
    registry = {1: 'automobile', 2: 'truck'} | ({9: 'car'} if new_car_class else {})
    db = _world(registry)
    db.execute('INSERT INTO project_class_former_names VALUES ("p", 1, "car")')
    row = {**dict.fromkeys(COLUMNS), 'item_key': 1, 'project_id': 'p', 'class_id': 1}
    row.update(class_validated=True, excluded=False, detector_class_name=said)
    db.execute(f'INSERT INTO s VALUES ({", ".join("?" * len(COLUMNS))})', [row[c] for c in COLUMNS])
    db.execute('INSERT INTO probe_predictions VALUES (1, NULL, ?, ?)', (said, hint))
    probe = db.execute(f'SELECT count(*) FROM s WHERE {_sqlite("model_disagreements")}')
    assert probe.fetchone() == (int(listed),)
    if hint is None:  # the detector's label carries no id: the same name rule
        detector = db.execute(f'SELECT count(*) FROM s WHERE {_detector_leaf()}')
        assert detector.fetchone() == (int(listed),)


def _detector_leaf() -> str:
    tab = review_tabs.TABS['detector_disagreements']
    assert isinstance(tab, review_tabs.All)
    [leaf] = [c for c in tab.parts if isinstance(c, review_tabs.Cond) and c.reads == 'registry']
    return review._leaf(leaf, Binder()).replace(
        "regexp_replace(lower(s.detector_class_name), '[ -]', '_', 'g')",
        'lower(s.detector_class_name)',
    )


def _eval_tab(tab: str, row: dict[str, Any]) -> bool:
    return review_tabs._eval(review_tabs.TABS[tab], row)


def test_a_dismissal_of_the_probes_old_class_reopens_the_item_and_one_of_its_class_keeps_it_out() -> (
    None
):
    base = {
        'class_validated': True,
        'excluded': False,
        'class_name': 'car',
        'probe_class': 'truck',
    }
    assert _eval_tab('model_disagreements', {**base, 'probe_dismissed_class': None})
    assert _eval_tab('model_disagreements', {**base, 'probe_dismissed_class': 'bus'})
    assert not _eval_tab('model_disagreements', {**base, 'probe_dismissed_class': 'truck'})


def test_an_open_tab_leads_with_the_literal_the_partial_index_proves() -> None:
    sql = tab_sql('to_label', Binder())
    assert sql.startswith(
        'NOT s.class_validated AND NOT s.excluded AND s.review_dismissed_at IS NULL'
    )
