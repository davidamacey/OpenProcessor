"""The box-row page statements and the ``boxes`` filter family (15b section 9, section 8).

Offline: the builders make text and bound values; the plans run in ``tests/db/test_box_row_plans.py``.
"""

from __future__ import annotations

import re
import uuid

import pytest

from src.db.queries.item_filter import FilterScope, item_filter_sql
from src.db.queries.item_filter.boxes import (
    BoxPageFilter,
    box_conjuncts,
    box_count_where,
    box_items_statement,
    box_rows_count_statement,
    box_rows_statement,
    items_only_statement,
)
from src.db.queries.item_filter.scope import Binder
from src.domain.item_filter import ItemFilter
from src.domain.region_text import BoxTextQuery


def _items(bf: BoxPageFilter, item_where: str = '', **kw: object) -> tuple[str, Binder]:
    b = Binder(prefix='bx')
    return box_items_statement(bf, item_where, b, after=kw.get('after'), limit=51), b  # type: ignore[arg-type]


def _rows(bf: BoxPageFilter) -> tuple[str, Binder]:
    b = Binder(prefix='bx')
    return box_rows_statement(bf, b, keys=[1, 2]), b


def test_each_state_is_its_own_ordered_branch_cut_to_the_limit() -> None:
    sql, b = _items(BoxPageFilter(states=('accepted', 'false_positive')), after=90)
    assert sql.count('SELECT DISTINCT b.item_key FROM box_state b') == 2
    assert sql.count('ORDER BY b.item_key DESC LIMIT') == 2
    assert sql.endswith('ORDER BY u.item_key DESC LIMIT :bx1')
    assert ' UNION ' in sql
    assert sql.count('b.item_key < ') == 2
    assert {'accepted', 'false_positive', 90, 51} <= set(b.params.values())
    assert not re.search(r"'accepted'|'false_positive'", sql)


def test_one_state_is_one_branch_without_a_merge() -> None:
    sql, _ = _items(BoxPageFilter(states=('rejected',), detector='sam3'))
    assert ' UNION ' not in sql
    assert 'b.state = :bx1' in sql  # :bx0 is the page limit
    assert 'b.detector = :bx2' in sql


def test_every_box_filter_holds_on_the_same_box_and_the_item_filter_is_an_exists() -> None:
    bf = BoxPageFilter(
        states=('accepted',), detector='d', min_score=0.2, max_score=0.9, below_score=0.6
    )
    sql, _ = _items(bf, 's.class_id = ANY(:flt0)')
    [where] = re.findall(r'FROM box_state b WHERE (.*?) ORDER BY', sql)
    for part in (
        'b.project_id = :flt_project',
        'b.state =',
        'b.detector =',
        'b.score >=',
        'b.score <=',
        'b.score <',
    ):
        assert part in where
    assert 'EXISTS (SELECT 1 FROM item_state s WHERE s.item_key = b.item_key' in where
    assert 's.project_id = :flt_project AND s.class_id = ANY(:flt0)' in where


def test_a_cluster_filter_is_the_membership_of_the_serving_region_box_partition() -> None:
    uid = uuid.UUID(int=7)
    bf = BoxPageFilter(states=('accepted',), cluster_uid=uid)
    assert bf.has_box_filter()
    assert BoxPageFilter(cluster_uid=uid).has_box_filter()
    for sql, b in (_items(bf), _rows(bf)):
        assert 'FROM cluster_memberships m WHERE m.subject_key = b.box_key' in sql
        assert 'm.partition_id IN (SELECT a.serving_partition_id FROM cluster_activations a' in sql
        assert "a.project_id = :flt_project AND a.target = 'region_box'" in sql
        assert str(uid) not in sql
        assert uid in b.params.values()


def test_the_second_statement_returns_only_matching_boxes_of_the_page_items() -> None:
    b = Binder(prefix='bx')
    bf = BoxPageFilter(states=('accepted',), text=BoxTextQuery(fragment='C12'), text_keys=(5, 3))
    sql = box_rows_statement(bf, b, keys=[7, 6])
    assert 'b.item_key = ANY(CAST(:bx0 AS bigint[]))' in sql
    assert 'b.text_fold LIKE' in sql
    assert 'txt.' not in sql  # rows already bounded by the keys: only the LIKE
    assert sql.endswith('ORDER BY b.item_key DESC, b.ordinal')
    assert [7, 6] in b.params.values()


def test_a_narrow_fragment_names_its_keys_and_a_broad_one_takes_the_per_item_test() -> None:
    narrow, nb = _items(BoxPageFilter(text=BoxTextQuery(fragment='C12'), text_keys=(5, 3)))
    assert 'b.item_key = ANY(CAST(' in narrow
    assert 'LIKE' in narrow
    assert [5, 3] in nb.params.values()
    broad, bb = _items(BoxPageFilter(text=BoxTextQuery(fragment='C12'), text_keys=None))
    assert 'txt.box_text_has(b.item_key, :bx' in broad
    assert 'LIKE' not in broad
    assert 'C12' in bb.params.values()


def test_an_exact_text_is_one_equality_on_the_stored_folds() -> None:
    sql, b = _items(BoxPageFilter(text=BoxTextQuery(folds=('AB1', 'AB2'))))
    assert 'b.text_fold = ANY(CAST(' in sql
    assert ('AB1', 'AB2') not in b.params.values()
    assert ['AB1', 'AB2'] in b.params.values()


def test_the_item_level_page_and_the_counts_bind_everything() -> None:
    b = Binder(prefix='bx')
    sql = items_only_statement('s.region_status = :rg_status', b, after=4, limit=11)
    assert 's.item_key < :bx0' in sql
    assert 'ORDER BY s.item_key DESC LIMIT :bx1' in sql
    bf = BoxPageFilter(states=('accepted',), detector='d')
    count = box_rows_count_statement(bf, '', Binder(prefix='bx'), cap=10_000)
    assert 'LIMIT :bx' in count
    assert box_count_where(bf, Binder(prefix='bx')).startswith('EXISTS (SELECT 1 FROM box_state b')


def test_a_region_text_filter_is_refused_until_its_text_is_resolved() -> None:
    with pytest.raises(ValueError, match='resolve_box_text'):
        item_filter_sql(ItemFilter(region_text='abc'), FilterScope())


def test_a_resolved_region_text_is_an_exists_on_box_state_with_bound_values() -> None:
    scope = FilterScope(box_text=BoxTextQuery(folds=("AB1'; DROP TABLE x; --",)))
    sql = item_filter_sql(ItemFilter(region_text='ab1'), scope)
    assert 'EXISTS (SELECT 1 FROM box_state b WHERE b.project_id = s.project_id' in sql.where
    assert 'DROP' not in sql.where
    assert "AB1'; DROP TABLE x; --" in str(list(sql.params.values()))


def test_a_fragment_filter_takes_its_keys_or_the_per_item_test() -> None:
    q = BoxTextQuery(fragment='C12')
    narrow = item_filter_sql(
        ItemFilter(region_text='c12', region_text_match='fragment'),
        FilterScope(box_text=q, box_text_keys=(8, 2)),
    )
    assert 's.item_key = ANY(' in narrow.where
    broad = item_filter_sql(
        ItemFilter(region_text='c12', region_text_match='fragment'), FilterScope(box_text=q)
    )
    assert 'txt.box_text_has(s.item_key' in broad.where


@pytest.mark.parametrize(('wanted', 'negated'), [(True, False), (False, True)])
def test_the_gate_skipped_filter_reads_the_region_result(wanted: bool, negated: bool) -> None:
    sql = item_filter_sql(ItemFilter(region_gate_skipped=wanted), FilterScope()).where
    assert 'item_region_results r' in sql
    assert 'r.gate_skip IS NOT NULL' in sql
    assert sql.startswith('NOT ') is negated


def test_the_box_quality_conjuncts_hide_only_measured_boxes_past_the_limit() -> None:
    b = Binder(prefix='bq')
    parts = box_conjuncts(BoxPageFilter(min_sharpness=40.0, max_exposure=0.25), b, bounded=False)
    sharp, exposed = parts
    assert sharp.startswith('NOT EXISTS (SELECT 1 FROM region_boxes q WHERE q.box_key = b.box_key')
    assert 'q.sharpness < :' in sharp
    assert 'greatest(x.exposure_dark, x.exposure_bright) > :' in exposed
    assert sorted(b.params.values()) == [0.25, 40.0]
    assert BoxPageFilter(min_sharpness=1.0).has_box_filter()
    assert BoxPageFilter(max_exposure=0.5).has_box_filter()
    assert not BoxPageFilter().has_box_filter()
