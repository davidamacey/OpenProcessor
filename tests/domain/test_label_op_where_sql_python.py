"""The SQL selections of the label operations equal the rules of their builders (lane S9e-ii).

The predicates of :mod:`src.db.queries.label_op_where` run on SQLite over every combination of the
columns a builder reads; the Python side is the builder itself (``accept_machine_eligible``,
``adoption_builder``). The lock rule is the point: a validated, a person's, an import's, an excluded or a
held-out item is never selected, and dropping one clause from either side fails a test here.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from curation.seen_fakes import BOX, T0, seen
from curation.sqlite_record import make_db, to_sqlite

from src.db.queries.label_op_where import accept_bar, accept_where, adoptable_where, all_of
from src.domain.claim_builders import accept_machine_eligible
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE
from src.domain.results import DetectionResult
from src.services.curation.class_sources import VLM_SUGGESTION_CLASS_SOURCES
from src.services.curation.label_ops.accept_merge import detector_sources
from src.services.curation.label_ops.adopt_merge import adoption_builder
from src.utils.class_names import normalize_class_name


SOURCES = [
    *sorted(detector_sources()),
    *sorted(VLM_SUGGESTION_CLASS_SOURCES),
    'human',
    'human_move',
    LABEL_IMPORT_CLASS_SOURCE,
    'assist_propagated',
    None,
]
BARS = (0.5, 0.9, 0.95)
CONFIDENCES = [None, 0.1, 0.5, 0.9, 0.95, 0.97]


def _run(db: Any, where: Any) -> set[int]:
    sql, params = to_sqlite(where.where, where.params)
    return {r[0] for r in db.execute(f'SELECT item_key FROM item_state s WHERE {sql}', params)}


def _accept_rows() -> list[dict[str, Any]]:
    """Every protection alone and in pairs, at the bar's edges, for every source."""
    rows: list[dict[str, Any]] = []
    flags = ('class_validated', 'excluded', 'holdout', 'audit_sample', 'dismissed')
    for source, confidence, has_class in itertools.product(SOURCES, CONFIDENCES, (True, False)):
        for on in [(), *itertools.combinations(flags, 1), ('class_validated', 'holdout')]:
            row: dict[str, Any] = {
                'class_id': 4 if has_class else None,
                'class_source': source,
                'class_confidence': confidence,
                **{f: True for f in on if f != 'dismissed'},
            }
            if 'dismissed' in on:
                row['review_dismissed_at'] = '2026-11-01'
            rows.append(row)
    return rows


def _eligible(row: dict[str, Any], min_confidence: float, sources: set[str]) -> bool:
    state = seen(
        class_id=row['class_id'],
        class_name='car' if row['class_id'] else None,
        class_source=row['class_source'],
        class_confidence=row['class_confidence'],
        class_validated=row.get('class_validated', False),
        excluded=row.get('excluded', False),
        holdout=row.get('holdout', False),
        audit_sample=row.get('audit_sample', False),
        review_dismissed_at=row.get('review_dismissed_at'),
    ).state
    return accept_machine_eligible(
        state,
        min_confidence=min_confidence,
        detector_sources=detector_sources() if 'detector' in sources else frozenset(),
        vlm_sources=VLM_SUGGESTION_CLASS_SOURCES if 'vlm' in sources else frozenset(),
    )


def _wire_sources(sources: set[str]) -> list[str]:
    """The ``class_source`` values the chosen source names stand for."""
    return sorted(
        (detector_sources() if 'detector' in sources else frozenset())
        | (VLM_SUGGESTION_CLASS_SOURCES if 'vlm' in sources else frozenset())
    )


@pytest.mark.parametrize('sources', [{'detector'}, {'vlm'}, {'detector', 'vlm'}])
@pytest.mark.parametrize('bar', BARS)
def test_the_accept_selection_is_the_rule_of_the_builder(bar: float, sources: set[str]) -> None:
    rows = _accept_rows()
    db = make_db(rows)
    chosen = _run(db, accept_where(bar, _wire_sources(sources)))
    expected = {n for n, r in enumerate(rows, start=1) if _eligible(r, bar, sources)}
    assert chosen == expected
    assert expected, 'the sample holds eligible rows'
    assert len(expected) < len(rows)


def test_the_accept_selection_never_selects_an_item_the_lock_rule_protects() -> None:
    rows = _accept_rows()
    db = make_db(rows)
    chosen = _run(db, accept_where(0.5, _wire_sources({'detector', 'vlm'})))
    for n in chosen:
        row = rows[n - 1]
        assert not row.get('class_validated')
        assert not row.get('holdout')
        assert not (row['class_source'] or '').startswith('human')
        assert row['class_source'] != LABEL_IMPORT_CLASS_SOURCE
        assert row['class_id'] is not None


@pytest.mark.parametrize(
    'clause',
    [
        'NOT s.excluded AND s.review_dismissed_at IS NULL',
        'NOT s.holdout',
        'NOT s.audit_sample',
        'NOT s.class_validated',
    ],
)
def test_dropping_one_protection_selects_a_protected_item(clause: str) -> None:
    """The mutation proof: the same rows with one clause removed from the predicate no longer equal the
    builder's rule."""
    rows = _accept_rows()
    db = make_db(rows)
    where = accept_where(0.9, _wire_sources({'detector', 'vlm'}))
    assert clause in where.where
    mutated = where.where.replace(clause, 'true')
    assert mutated != where.where
    sql, params = to_sqlite(mutated, where.params)
    chosen = {r[0] for r in db.execute(f'SELECT item_key FROM item_state s WHERE {sql}', params)}
    expected = {n for n, r in enumerate(rows, start=1) if _eligible(r, 0.9, {'detector', 'vlm'})}
    assert chosen > expected


@pytest.mark.parametrize('clause', ['s.class_id IS NOT NULL', 's.class_confidence >= :lop_min'])
def test_dropping_a_bar_clause_selects_an_item_below_the_bar(clause: str) -> None:
    rows = _accept_rows()
    db = make_db(rows)
    where = accept_where(0.9, _wire_sources({'detector', 'vlm'}))
    sql, params = to_sqlite(where.where.replace(clause, 'true'), where.params)
    if clause not in where.where:
        pytest.fail(clause)
    params = {k: v for k, v in params.items() if k in sql}
    chosen = {r[0] for r in db.execute(f'SELECT item_key FROM item_state s WHERE {sql}', params)}
    expected = {n for n, r in enumerate(rows, start=1) if _eligible(r, 0.9, {'detector', 'vlm'})}
    assert chosen > expected


def test_the_bar_alone_counts_the_protected_items_too() -> None:
    rows = _accept_rows()
    db = make_db(rows)
    bar = _run(db, accept_bar(0.9, _wire_sources({'detector'})))
    writable = _run(db, accept_where(0.9, _wire_sources({'detector'})))
    assert writable < bar


# --- adopt ---------------------------------------------------------------------------------------

NAMES = ['car', 'traffic light', None]


def _adopt_rows() -> list[dict[str, Any]]:
    return [
        {
            'detector_class_name': name,
            'class_id': class_id,
            'class_validated': validated,
            'excluded': excluded,
            'holdout': holdout,
        }
        for name, class_id, validated, excluded, holdout in itertools.product(
            NAMES, (None, 4), (False, True), (False, True), (False, True)
        )
    ]


def _adopts(row: dict[str, Any], classes: dict[str, tuple[int, str]]) -> bool:
    if row['detector_class_name'] is None:
        return False  # no detection: the builder has nothing to adopt
    detection = DetectionResult(
        'detector',
        'primary',
        '1',
        BOX,
        T0,
        class_name=row['detector_class_name'],
        confidence=0.9,
        analyser_id=1,
    )
    state = {k: row[k] for k in ('class_id', 'class_validated', 'excluded', 'holdout')}
    state['class_name'] = 'car' if row['class_id'] else None
    act = adoption_builder(classes, '00000000-0000-4000-8000-000000000000', 1)(
        seen(detection=detection, **state)
    )
    return not act.empty


@pytest.mark.parametrize('names', [None, ['car'], ['car', 'traffic light'], ['bus']])
def test_the_adoptable_selection_is_the_rule_of_the_builder(names: list[str] | None) -> None:
    rows = _adopt_rows()
    db = make_db(rows)
    classes = {
        normalize_class_name(n): (4, n) for n in (names if names is not None else NAMES) if n
    }
    chosen = _run(db, adoptable_where(names))
    expected = {n for n, r in enumerate(rows, start=1) if _adopts(r, classes)}
    assert chosen == expected
    assert expected or names == ['bus']


@pytest.mark.parametrize(
    'clause',
    ['s.class_id IS NULL', 'NOT s.class_validated', 'NOT s.excluded', 'NOT s.holdout'],
)
def test_dropping_an_adoption_refusal_selects_a_protected_item(clause: str) -> None:
    rows = _adopt_rows()
    db = make_db(rows)
    where = adoptable_where(None)
    assert clause in where.where
    sql, params = to_sqlite(where.where.replace(clause, 'true'), where.params)
    chosen = {r[0] for r in db.execute(f'SELECT item_key FROM item_state s WHERE {sql}', params)}
    classes = {normalize_class_name(n): (4, n) for n in NAMES if n}
    expected = {n for n, r in enumerate(rows, start=1) if _adopts(r, classes)}
    assert chosen > expected


def test_all_of_joins_parts_and_leaves_out_one_that_constrains_nothing() -> None:
    from src.db.queries.item_filter import FilterSql

    joined = all_of(FilterSql('a', {'x': 1}), FilterSql('', {}), FilterSql('b OR c', {'y': 2}))
    assert joined.where == '(a) AND (b OR c)'
    assert joined.params == {'x': 1, 'y': 2}
